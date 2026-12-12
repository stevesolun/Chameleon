"""Reported usage, quoted costs and invoices must never be conflated."""

import copy
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from chameleon.kernel import BenchmarkKernel
from chameleon.models.pricing import CATALOGS, estimate_design, estimate_measured_usage, estimate_project, load_catalog, lookup_price, validate_estimate
from chameleon.models.providers import TargetAdapter, create_target_adapter
from chameleon.models.usage import call_telemetry, response_telemetry


class UsageTests(unittest.TestCase):
    def test_finish_reasons_are_bounded_and_never_inferred_from_output_counts(self):
        response = SimpleNamespace(choices=[SimpleNamespace(finish_reason="length")])
        self.assertEqual(response_telemetry(response)["finish_reason"], "length")
        shortened = {"incomplete_details": {"reason": "max_output_tokens"}}
        self.assertEqual(response_telemetry(shortened)["finish_reason"], "max_output_tokens")
        for info in ({"usage": {"completion_tokens": 32}}, {"choices": []},
                     {"choices": [{"finish_reason": "private diagnostic"}]},
                     {"choices": [{"finish_reason": {"private": "diagnostic"}}]}):
            self.assertNotIn("finish_reason", response_telemetry(info))

    def test_usage_and_provider_cost_are_allowlisted(self):
        response = {"id": "response-1", "_request_id": "request-1", "headers": {"Authorization": "SECRET"},
                    "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28,
                              "prompt_tokens_details": {"cached_tokens": 5, "cache_write_tokens": 2},
                              "completion_tokens_details": {"reasoning_tokens": 3}, "cost": 0.0004},
                    "_hidden_params": {"response_cost": 0.0003, "api_key": "SECRET"}}
        result = response_telemetry(response, currency="USD")
        self.assertEqual(result["usage"], {"input_tokens": 20, "output_tokens": 8, "total_tokens": 28,
                                          "cache_read_tokens": 5, "cache_write_tokens": 2, "reasoning_tokens": 3})
        self.assertEqual(result["cost"], {"amount": 0.0004, "currency": "USD", "source": "provider"})
        self.assertEqual(result["cost_estimate"]["source"], "litellm_calculated")
        self.assertEqual(result["request_id"], "request-1")
        self.assertNotIn("SECRET", json.dumps(result))
        self.assertNotIn("headers", json.dumps(result))

    def test_litellm_calculated_cost_is_not_provider_reported(self):
        result = response_telemetry(SimpleNamespace(usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2),
                                                    _hidden_params={"response_cost": 0.003}), source="sdk_normalized_response")
        self.assertIsNone(result["cost"])
        self.assertEqual(result["cost_estimate"]["amount"], 0.003)
        self.assertEqual(result["usage_source"], "sdk_normalized_response")

    def test_native_sdk_upstream_request_id_is_selected_without_exporting_headers(self):
        response = SimpleNamespace(usage=None, _response_headers={"x-request-id": "native-request-42",
                                                                 "authorization": "SECRET", "set-cookie": "SECRET"})
        result = response_telemetry(response, source="sdk_normalized_response")
        self.assertEqual(result["request_id"], "native-request-42")
        self.assertNotIn("SECRET", json.dumps(result))
        response._response_headers["x-request-id"] = "invalid\nheader"
        self.assertIsNone(response_telemetry(response)["request_id"])

    def test_synthesized_sdk_zero_usage_and_cost_are_unavailable(self):
        response = {"usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    "_hidden_params": {"response_cost": 0}}
        result = response_telemetry(response, source="sdk_normalized_response")
        self.assertEqual(result["usage"], {})
        self.assertEqual(result["usage_source"], "unavailable")
        self.assertIsNone(result["cost_estimate"])
        self.assertIn("upstream provenance", result["usage_note"])
        absent = response_telemetry({"_hidden_params": {"response_cost": 0}}, source="sdk_normalized_response")
        self.assertIsNone(absent["cost_estimate"])
        # Explicit counters from an untranslated native response are retained.
        self.assertEqual(response_telemetry(response)["usage"]["input_tokens"], 0)
        response["usage"]["prompt_tokens"] = 8
        measured = response_telemetry(response, source="sdk_normalized_response")
        self.assertEqual(measured["usage"]["input_tokens"], 8)
        self.assertEqual(measured["usage"]["output_tokens"], 0)

    def test_absent_invalid_usage_and_unknown_currency_are_not_invented(self):
        empty = response_telemetry({"usage": {"prompt_tokens": -1, "completion_tokens": float("nan"), "total_tokens": True}})
        self.assertEqual(empty["usage"], {})
        self.assertEqual(empty["usage_source"], "unavailable")
        self.assertIsNone(empty["cost"])
        unknown = response_telemetry({"usage": {"cost": 1}})
        self.assertIsNone(unknown["cost"]["currency"])
        self.assertEqual(call_telemetry(Mock()), {})

    def test_success_then_error_clears_previous_usage_without_logging_diagnostics(self):
        requests = []
        responses = [SimpleNamespace(id="first", usage=SimpleNamespace(prompt_tokens=2, completion_tokens=1),
                                     choices=[SimpleNamespace(message=SimpleNamespace(content="A"))]),
                     RuntimeError("SECRET provider response headers")]
        class Client:
            def __init__(self, **kwargs):
                requests.append(kwargs)
                self.chat = SimpleNamespace(completions=self)
            def create(self, **kwargs):
                requests.append(kwargs)
                value = responses.pop(0)
                if isinstance(value, Exception):
                    raise value
                return value
            def close(self):
                pass
        with patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=Client)}):
            adapter = create_target_adapter("local", provider="openai-compatible", base_url="http://localhost:1234/v1",
                                            timeout_seconds=3, max_output_tokens=17)
            self.assertEqual(adapter("Q?", {"A": "One", "B": "Two"}), "A")
            self.assertEqual(adapter.last_call["usage"]["input_tokens"], 2)
            with self.assertRaises(RuntimeError):
                adapter("Q?", {"A": "One", "B": "Two"})
        self.assertEqual(adapter.last_call["status"], "error")
        self.assertEqual(adapter.last_call["usage"], {})
        self.assertIsNone(adapter.last_call["response_id"])
        self.assertNotIn("SECRET", json.dumps(adapter.last_call))
        self.assertEqual(requests[0]["timeout"], 3)
        self.assertEqual(requests[1]["max_tokens"], 17)

    def test_plain_callable_api_and_unknown_cost_are_preserved(self):
        adapter = TargetAdapter({"provider": "python"}, answer_fn=lambda q, o: "A")
        self.assertEqual(adapter("Q", {"A": "1", "B": "2"}), "A")
        self.assertEqual(adapter.last_call["status"], "completed")
        self.assertEqual(adapter.last_call["usage_source"], "unavailable")
        self.assertIsNone(adapter.last_call["cost"])


class PricingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.kernel = BenchmarkKernel(self.root / "projects")
        questions = pd.DataFrame([{"question_id": "q", "question": "What is 2 plus 2?",
                                   "answer_options": '{"A":"3","B":"4"}', "correct_answer": "B"}])
        self.project = self.kernel.create_project(questions, "pricing", "local", [0, .5, 1], variants=2,
                                                  provider="openai-compatible", base_url="http://localhost:1234/v1")

    def catalog(self, name, data):
        return {"catalog": name, "data": data, "source_url": CATALOGS[name], "retrieved_at": "2026-12-03T00:00:00+00:00",
                "age_seconds": 1, "stale": False, "refresh_error": None}

    def rates(self):
        return {"target": {"input_per_million": 2, "output_per_million": 6},
                "generator": {"input_per_million": 1, "output_per_million": 2}}

    def assumptions(self):
        return {"target": {"input_tokens": 100, "output_tokens": 10},
                "generator": {"input_tokens": 200, "output_tokens": 40}}

    def test_refresh_is_explicit_and_source_date_are_saved(self):
        payload = {"data": [{"id": "lab/model", "pricing": {"prompt": "0.000001", "completion": "0.000002"}}]}
        with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(payload).encode())) as request:
            absent = load_catalog("openrouter", self.root / "cache")
            request.assert_not_called()
            self.assertIsNone(absent["retrieved_at"])
            fresh = load_catalog("openrouter", self.root / "cache", refresh=True)
            self.assertEqual(request.call_args.kwargs["timeout"], 12)
            self.assertIsNotNone(fresh["retrieved_at"])
            self.assertFalse(fresh["stale"])
        with patch("urllib.request.urlopen") as request:
            cached = load_catalog("openrouter", self.root / "cache")
            request.assert_not_called()
        self.assertEqual(cached["retrieved_at"], fresh["retrieved_at"])

    def test_failed_refresh_preserves_dated_cache_and_reports_safe_error(self):
        path = self.root / "openrouter.json"
        old = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
        path.write_text(json.dumps({"source_url": CATALOGS["openrouter"], "retrieved_at": old, "currency": "USD", "data": {"data": []}}))
        with patch("urllib.request.urlopen", side_effect=OSError("SECRET URL diagnostic")):
            result = load_catalog("openrouter", self.root, refresh=True)
        self.assertEqual(result["retrieved_at"], old)
        self.assertTrue(result["stale"])
        self.assertEqual(result["refresh_error"], "OSError")
        self.assertNotIn("SECRET", json.dumps(result))

    def test_exact_provider_model_match_never_substitutes_router_prices(self):
        router = self.catalog("openrouter", {"data": [{"id": "anthropic/exact", "pricing": {"prompt": "0.000002", "completion": "0.000006"}}]})
        self.assertEqual(lookup_price("openrouter", "anthropic/exact", router)["input_per_million"], 2)
        self.assertEqual(lookup_price("anthropic", "exact", router)["status"], "unknown")
        native = self.catalog("litellm", {"anthropic/exact": {"litellm_provider": "anthropic", "input_cost_per_token": .000003, "output_cost_per_token": .000007}})
        self.assertEqual(lookup_price("anthropic", "exact", native)["input_per_million"], 3)
        self.assertEqual(lookup_price("openai", "anthropic/exact", native)["status"], "unknown")
        self.assertEqual(lookup_price("anthropic", "almost-exact", native)["status"], "unknown")

    def test_unknown_local_cost_is_not_zero_but_manual_zero_is_allowed(self):
        quote = estimate_project(self.project)
        self.assertIsNone(quote["total_estimated_cost"])
        self.assertIsNone(quote["target"]["estimated_cost"])
        zero = {role: {"input_per_million": 0, "output_per_million": 0} for role in ("target", "generator")}
        quote = estimate_project(self.project, manual_rates=zero)
        self.assertEqual(quote["total_estimated_cost"], 0)
        self.assertEqual(quote["target"]["pricing"]["status"], "manual")

    def test_target_generator_counts_retry_bound_and_costs_are_separate(self):
        quote = estimate_project(self.project, token_assumptions=self.assumptions(), manual_rates=self.rates())
        self.assertEqual(quote["target"]["requests"], 5)
        self.assertEqual(quote["generator"]["requests"], 4)
        self.assertEqual(quote["generator"]["max_attempt_requests"], 12)
        self.assertAlmostEqual(quote["target"]["estimated_cost"], .0013)
        self.assertAlmostEqual(quote["generator"]["estimated_cost"], .00112)
        self.assertAlmostEqual(quote["total_estimated_cost"], .00242)

    def test_unsaved_design_matches_project_quote_without_files_or_inference(self):
        settings = self.kernel.get_settings(self.project)
        before = set(self.root.rglob("*"))
        with patch("urllib.request.urlopen") as network:
            draft = estimate_design(1, settings, token_assumptions=self.assumptions(), manual_rates=self.rates())
            saved = estimate_project(self.project, token_assumptions=self.assumptions(), manual_rates=self.rates())
            network.assert_not_called()
        self.assertEqual(draft["request_plan"], saved["request_plan"])
        self.assertEqual(draft["total_estimated_cost"], saved["total_estimated_cost"])
        self.assertEqual(set(self.root.rglob("*")), before)
        settings["modality"], settings["axis"] = "image", "media"
        media = estimate_design(1, settings, manual_rates=self.rates())
        self.assertEqual(media["generator"]["requests"], 0)
        self.assertEqual(media["generator"]["estimated_cost"], 0)

    def test_unsaved_design_explicit_refresh_can_use_memory_only(self):
        settings = self.kernel.get_settings(self.project)
        settings["target"] = {"provider": "openrouter", "model": "lab/model", "base_url": None}
        payload = {"data": [{"id": "lab/model", "pricing": {"prompt": "0.000001", "completion": "0.000002"}}]}
        before = set(self.root.rglob("*"))
        with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(payload).encode())) as request:
            quote = estimate_design(1, settings, refresh_prices=True)
        request.assert_called_once()
        self.assertEqual(quote["target"]["pricing"]["status"], "catalog")
        self.assertIsNotNone(quote["target"]["pricing"]["retrieved_at"])
        self.assertEqual(set(self.root.rglob("*")), before)

    def test_invalid_rates_and_assumptions_are_rejected(self):
        for value in (-1, float("nan"), float("inf"), True):
            with self.subTest(value=value):
                rates = self.rates(); rates["target"]["input_per_million"] = value
                with self.assertRaises(ValueError):
                    estimate_project(self.project, manual_rates=rates)
                with self.assertRaises(ValueError):
                    estimate_project(self.project, token_assumptions={"target": {"input_tokens": value}})
        with self.assertRaises(ValueError):
            estimate_project(self.project, manual_rates={"target": {"input_per_million": 2}})

    def test_imported_quote_binds_endpoint_model_counts_and_arithmetic(self):
        quote = estimate_project(self.project, token_assumptions=self.assumptions(), manual_rates=self.rates())
        checked = validate_estimate(self.project, quote)
        self.assertEqual(checked["quote_source"], "imported_estimate")
        for role, field, value in (("target", "model", "other"), ("target", "base_url", "http://localhost:9999/v1"),
                                   ("generator", "requests", 999), ("target", "estimated_cost", 0)):
            altered = copy.deepcopy(quote); altered[role][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_estimate(self.project, altered)

    def test_measured_cost_uses_actual_usage_not_estimate_token_assumptions(self):
        quote = estimate_project(self.project, token_assumptions=self.assumptions(), manual_rates=self.rates())
        telemetry = {"usage": {"input_tokens": 10, "output_tokens": 2}, "cost": None, "cost_estimate": None}
        cost = estimate_measured_usage(quote, telemetry)
        self.assertAlmostEqual(cost["amount"], .000032)
        self.assertEqual(cost["source"], "measured_usage_times_quoted_rates")
        telemetry["cost"] = {"amount": 0, "currency": "USD", "source": "provider"}
        self.assertIsNone(estimate_measured_usage(quote, telemetry))
        self.assertIsNone(estimate_measured_usage(quote, {"usage": {"input_tokens": 10}}))

    def test_connection_override_quotes_selected_destination_without_changing_project(self):
        quote = estimate_project(self.project, connection_overrides={"target": {"model": "other", "base_url": "http://localhost:2345/v1"}},
                                 manual_rates=self.rates())
        self.assertEqual(quote["target"]["model"], "other")
        self.assertEqual(quote["target"]["base_url"], "http://localhost:2345/v1")
        self.assertEqual(self.kernel.get_settings(self.project)["target"]["model"], "local")

    def test_generator_override_rejects_credentials_and_native_custom_endpoints(self):
        for provider, url in (("mistral", "https://user:fixture-secret@example.invalid/v1"),
                              ("mistral", "https://example.invalid/v1"),
                              ("openai-compatible", "https://user:fixture-secret@example.invalid/v1")):
            with self.subTest(provider=provider, url=url), self.assertRaises(ValueError) as caught:
                estimate_project(self.project, connection_overrides={"generator": {
                    "provider": provider, "model": "fixture", "base_url": url,
                }})
            self.assertNotIn("fixture-secret", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
