"""Live checks never spend without opt-in or expose SDK diagnostics."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from tests.live import test_provider_smoke as live_smoke
from tests.live.test_provider_smoke import selected_model, skip_reason


class ProviderSmokeHarnessTests(unittest.TestCase):
    def test_enabled_live_gate_fails_on_zero_requests_or_skipped_selected_route(self):
        skipped = {"provider": "openai", "modality": "text", "status": "skipped", "requests": 0}
        passed = {"provider": "gemini", "modality": "text", "status": "passed", "requests": 1}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "matrix.json"
            env = {"CHAMELEON_LIVE_PROVIDER_TESTS": "1", "CHAMELEON_LIVE_PROVIDER_REPORT": str(path)}
            with patch.dict(os.environ, env, clear=True), patch.object(live_smoke.LiveProviderSmokeTests, "records", [skipped]):
                with self.assertRaisesRegex(AssertionError, "no routes ran"):
                    live_smoke.LiveProviderSmokeTests.tearDownClass()
                self.assertEqual(json.loads(path.read_text())["counts"]["passed"], 0)
                live_smoke.LiveProviderSmokeTests.records.append(passed)
                live_smoke.LiveProviderSmokeTests.tearDownClass()
                os.environ["CHAMELEON_LIVE_OPENAI_MODEL"] = "configured"
                with self.assertRaisesRegex(AssertionError, "openai/text"):
                    live_smoke.LiveProviderSmokeTests.tearDownClass()
                self.assertEqual(json.loads(path.read_text())["counts"]["skipped"], 1)

    def test_no_opt_in_or_selected_key_never_constructs_a_client(self):
        cases = [
            ({"OPENAI_API_KEY": "fixture-secret", "CHAMELEON_LIVE_OPENAI_MODEL": "exact-model"}, "opt_in_disabled"),
            ({"CHAMELEON_LIVE_PROVIDER_TESTS": "1", "OPENAI_API_KEY": "fixture-secret"}, "exact_model_not_configured"),
            ({"CHAMELEON_LIVE_PROVIDER_TESTS": "1", "CHAMELEON_LIVE_ANTHROPIC_MODEL": "exact-model", "OPENAI_API_KEY": "wrong-provider"}, "selected_provider_key_not_configured"),
        ]
        for environment, expected in cases:
            provider = "anthropic" if "CHAMELEON_LIVE_ANTHROPIC_MODEL" in environment else "openai"
            with self.subTest(expected=expected), patch.dict(os.environ, environment, clear=True), patch("tests.live.test_provider_smoke.create_target_adapter") as factory:
                case = live_smoke.LiveProviderSmokeTests()
                case.records = []
                with self.assertRaisesRegex(unittest.SkipTest, expected):
                    case.check_route(provider, "text")
                factory.assert_not_called()
                self.assertEqual(case.records[0]["requests"], 0)

    def test_one_bounded_request_and_public_telemetry_only(self):
        environment = {"CHAMELEON_LIVE_PROVIDER_TESTS": "1", "CHAMELEON_LIVE_OPENAI_MODEL": "exact-model", "OPENAI_API_KEY": "fixture-secret"}
        adapter = Mock(return_value="A")
        adapter.__enter__ = Mock(return_value=adapter)
        adapter.__exit__ = Mock(return_value=False)
        adapter.last_call = {"status": "completed", "request_id": "public-request-id", "usage_source": "provider",
                             "usage": {"input_tokens": 17, "output_tokens": 1, "total_tokens": 18, "api_key": "fixture-secret"},
                             "raw_headers": {"authorization": "fixture-secret"}, "diagnostics": "fixture-secret"}
        with patch.dict(os.environ, environment, clear=True), patch("tests.live.test_provider_smoke.create_target_adapter", return_value=adapter) as factory:
            case = live_smoke.LiveProviderSmokeTests()
            case.records = []
            case.check_route("openai", "text")
        factory.assert_called_once_with(model="exact-model", provider="openai", timeout_seconds=30.0, max_output_tokens=64)
        adapter.assert_called_once()
        self.assertEqual(case.records[0]["status"], "passed")
        self.assertEqual(case.records[0]["call"]["usage"]["total_tokens"], 18)
        self.assertNotIn("fixture-secret", json.dumps(case.records))

    def test_provider_exception_details_never_reach_failure_or_report(self):
        environment = {"CHAMELEON_LIVE_PROVIDER_TESTS": "1", "CHAMELEON_LIVE_OPENAI_MODEL": "exact-model", "OPENAI_API_KEY": "fixture-secret"}
        with patch.dict(os.environ, environment, clear=True), patch("tests.live.test_provider_smoke.create_target_adapter", side_effect=RuntimeError("Authorization fixture-secret")):
            case = live_smoke.LiveProviderSmokeTests()
            case.records = []
            with self.assertRaises(AssertionError) as failure:
                case.check_route("openai", "text")
        self.assertNotIn("fixture-secret", str(failure.exception))
        self.assertNotIn("fixture-secret", json.dumps(case.records))
        self.assertEqual(case.records[0]["error_type"], "RuntimeError")
        self.assertEqual(case.records[0]["requests"], 0)

    def test_explicit_media_models_are_required_and_native_support_is_checked(self):
        environment = {"CHAMELEON_LIVE_PROVIDER_TESTS": "1", "GEMINI_API_KEY": "fixture-secret",
                       "CHAMELEON_LIVE_MEDIA_MODELS_JSON": '{"gemini":{"video":"exact-video-model"}}'}
        self.assertEqual(selected_model("gemini", "video", environment), "exact-video-model")
        self.assertIsNone(skip_reason("gemini", "video", environment))
        self.assertEqual(skip_reason("gemini", "image", environment), "exact_model_not_configured")
        self.assertTrue(skip_reason("anthropic", "audio", environment).startswith("transport_not_implemented"))

    def test_mistral_uses_its_own_key_and_only_implemented_transports(self):
        environment = {"CHAMELEON_LIVE_PROVIDER_TESTS": "1", "CHAMELEON_LIVE_MISTRAL_MODEL": "exact-mistral-model",
                       "OPENAI_API_KEY": "wrong-provider-key"}
        self.assertEqual(skip_reason("mistral", "text", environment), "selected_provider_key_not_configured")
        environment["MISTRAL_API_KEY"] = "fixture-mistral-key"
        self.assertIsNone(skip_reason("mistral", "text", environment))
        for modality in ("image", "audio", "video"):
            self.assertTrue(skip_reason("mistral", modality, environment).startswith("transport_not_implemented"))
        for modality in ("time_series", "sensor"):
            environment["CHAMELEON_LIVE_MISTRAL_" + modality.upper() + "_MODEL"] = "exact-mistral-model"
            self.assertIsNone(skip_reason("mistral", modality, environment))

    def test_skipped_matrix_cannot_be_mistaken_for_live_validation(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"CHAMELEON_LIVE_PROVIDER_REPORT": str(Path(directory) / "matrix.json")}, clear=True):
            previous = live_smoke.LiveProviderSmokeTests.records
            try:
                live_smoke.LiveProviderSmokeTests.records = [{"provider": "openai", "modality": "text", "status": "skipped", "requests": 0, "reason": "opt_in_disabled"}]
                live_smoke.LiveProviderSmokeTests.tearDownClass()
                report = json.loads((Path(directory) / "matrix.json").read_text(encoding="utf-8"))
                self.assertEqual(report["counts"], {"passed": 0, "failed": 0, "skipped": 1})
                self.assertIn("skipped entries are not validation", report["kind"])
            finally:
                live_smoke.LiveProviderSmokeTests.records = previous


if __name__ == "__main__":
    unittest.main()
