import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from chameleon.preflight import PROBE_MESSAGE, build_plan, check_connection, connection_signature, save_connection_receipt


LOCAL = {"provider": "openai-compatible", "model": "loaded-model", "base_url": "http://localhost:1234/v1"}


class Adapter:
    def __init__(self, response="OK", error=None):
        self.response, self.error = response, error
        self.messages = []
        self.last_call = {"usage": {"input_tokens": 5, "output_tokens": 1, "total_tokens": 6},
                          "usage_source": "provider_response"}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def complete(self, messages):
        self.messages = messages
        if self.error:
            raise self.error
        return self.response

    def __call__(self, question, choices, assets):
        self.messages = [question, choices, assets]
        return self.response


class PreflightTests(unittest.TestCase):
    def test_launch_plan_shows_questions_and_exact_counts_without_inference(self):
        import pandas as pd
        from chameleon.kernel import BenchmarkKernel
        with tempfile.TemporaryDirectory() as directory:
            kernel = BenchmarkKernel(Path(directory))
            project = kernel.create_project(pd.DataFrame([
                {"question_text": "What is France's capital?", "question_type": "reference_answer", "correct_answer": "Paris"},
            ]), "plan", "loaded-model", [0, .5, 1], 2,
                provider=LOCAL["provider"], base_url=LOCAL["base_url"])
            with patch("chameleon.models.providers.create_target_adapter") as factory:
                plan = build_plan(project, question_limit=None)
            factory.assert_not_called()
            self.assertEqual(plan["questions"][0]["answer_options"], {})
            self.assertEqual(plan["questions"][0]["correct_answer"], "Paris")
            self.assertEqual(plan["cost_estimate"]["target"]["requests"], 5)
            self.assertEqual(plan["request_plan"]["target_requests"], 5)
            self.assertIsNone(plan["cost_estimate"]["total_estimated_cost"])
            self.assertEqual(plan["validation"]["model_connection"], "not_checked")

    def test_actual_reply_and_telemetry_are_returned_without_secret(self):
        adapter = Adapter("OK fixture-secret")
        with patch("chameleon.models.providers.create_target_adapter", return_value=adapter) as create:
            receipt = check_connection(LOCAL, api_key="fixture-secret")
        self.assertEqual(adapter.messages, [{"role": "user", "content": PROBE_MESSAGE}])
        self.assertEqual(create.call_args.kwargs["max_output_tokens"], 32)
        self.assertEqual(create.call_args.kwargs["timeout_seconds"], 30)
        self.assertEqual(receipt["response"], "OK [redacted]")
        self.assertEqual(receipt["usage"]["total_tokens"], 6)
        self.assertNotIn("fixture-secret", json.dumps(receipt))
        self.assertEqual(receipt["signature"], connection_signature(LOCAL, api_key="fixture-secret"))
        with tempfile.TemporaryDirectory() as directory:
            from types import SimpleNamespace
            project = SimpleNamespace(project_dir=Path(directory))
            path = save_connection_receipt(project, {**receipt, "api_key": "fixture-secret"})
            stored = json.loads(path.read_text())
            self.assertEqual(stored["response"], "OK [redacted]")
            self.assertNotIn("fixture-secret", path.read_text())
            self.assertEqual(stored["role"], "target")

    def test_receipt_binding_changes_for_destination_model_credential_and_transport(self):
        initial = connection_signature(LOCAL, api_key="one")
        for connection, key, transport in [
            ({**LOCAL, "model": "other"}, "one", None),
            ({**LOCAL, "base_url": "http://localhost:8000/v1"}, "one", None),
            (LOCAL, "two", None),
            (LOCAL, "one", {"max_asset_bytes": 100}),
        ]:
            self.assertNotEqual(initial, connection_signature(connection, api_key=key, transport=transport))

    def test_environment_credentials_bind_and_custom_environment_does_not_fallback(self):
        connection = {"provider": "openai", "model": "test", "api_key_env": "CHAMELEON_FIXTURE_KEY"}
        with patch.dict(os.environ, {"CHAMELEON_FIXTURE_KEY": "one", "OPENAI_API_KEY": "other"}):
            first = connection_signature(connection)
            os.environ["CHAMELEON_FIXTURE_KEY"] = "two"
            self.assertNotEqual(first, connection_signature(connection))
            os.environ["CHAMELEON_FIXTURE_KEY"] = ""
            with patch("chameleon.models.providers.create_target_adapter") as factory:
                with self.assertRaisesRegex(ValueError, "environment variable is empty"):
                    check_connection(connection)
                factory.assert_not_called()

    def test_failed_or_empty_replies_never_produce_success_receipts(self):
        error = RuntimeError("API key fixture-secret; raw request body")
        error.status_code = 429
        cases = [(Adapter(""), "no text"), (Adapter(error=error), "quota"),
                 (Adapter(error=TimeoutError("fixture-secret")), "timeout")]
        for adapter, expected in cases:
            with self.subTest(expected=expected), patch("chameleon.models.providers.create_target_adapter", return_value=adapter):
                with self.assertRaisesRegex(ValueError, expected) as caught:
                    check_connection(LOCAL, api_key="fixture-secret")
                self.assertNotIn("fixture-secret", str(caught.exception))

    def test_media_binding_uses_bytes_not_temporary_paths_and_never_gold(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "one.csv"
            second = Path(directory) / "two.csv"
            first.write_text("time,value\n0,1\n")
            second.write_bytes(first.read_bytes())
            sample = {"question": "What is the first value?", "choices": {}, "assets": [first],
                      "correct_answer": "GOLD_SENTINEL"}
            sig = connection_signature(LOCAL, modality="time_series", sample=sample)
            equal = connection_signature(LOCAL, modality="time_series", sample={**sample, "assets": [second]})
            self.assertEqual(sig, equal)
            adapter = Adapter("1")
            with patch("chameleon.models.multimodal.create_multimodal_adapter", return_value=adapter):
                receipt = check_connection(LOCAL, modality="time_series", sample=sample)
            self.assertNotIn("GOLD_SENTINEL", str(adapter.messages))
            self.assertNotIn("GOLD_SENTINEL", json.dumps(receipt))
            second.write_text("time,value\n0,2\n")
            self.assertNotEqual(sig, connection_signature(LOCAL, modality="time_series", sample={**sample, "assets": [second]}))

    def test_changed_asset_during_request_invalidates_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.csv"
            path.write_text("time,value\n0,1\n")
            sample = {"question": "Read it", "choices": {}, "assets": [path]}
            class ChangingAdapter(Adapter):
                def __call__(self, *args):
                    path.write_text("time,value\n0,2\n")
                    return "2"
            with patch("chameleon.models.multimodal.create_multimodal_adapter", return_value=ChangingAdapter()):
                with self.assertRaisesRegex(ValueError, "changed during"):
                    check_connection(LOCAL, modality="time_series", sample=sample)

    def test_unsupported_media_does_not_make_a_request(self):
        with patch("chameleon.models.multimodal.create_multimodal_adapter") as factory:
            with self.assertRaisesRegex(ValueError, "does not support"):
                check_connection({"provider": "anthropic", "model": "test"}, api_key="test", modality="video")
            factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
