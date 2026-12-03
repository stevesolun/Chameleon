"""Public CLI tests for durable execution, recovery, quotes and observability."""

import json
import unittest
from unittest.mock import Mock, patch

from tests import test_cli_release as fixtures
from chameleon.cli.reporting import render_progress, render_report, render_run_status
from chameleon.models.providers import TargetAdapter


class CliRuntimeTests(unittest.TestCase):
    setUp = fixtures.CliReleaseTests.setUp
    invoke = fixtures.CliReleaseTests.invoke
    ok = fixtures.CliReleaseTests.ok
    create = fixtures.CliReleaseTests.create
    generate = fixtures.CliReleaseTests.generate
    approve = fixtures.CliReleaseTests.approve

    def prepared(self):
        project = self.create()
        (code, _, error), _ = self.generate()
        self.assertEqual(code, 0, error)
        self.approve()
        return project

    def adapter(self, answer):
        return TargetAdapter(
            {"provider": "openai-compatible", "adapter": "test-fixture", "generation_settings": "test fixture"},
            answer_fn=answer,
            telemetry_fn=lambda: {"usage": {"input_tokens": 20, "output_tokens": 1, "total_tokens": 21},
                                  "usage_source": "provider_response",
                                  "cost": {"amount": .0001, "currency": "USD", "source": "provider"}},
        )

    def test_estimate_unknown_prices_remain_unknown_without_network(self):
        self.create()
        with patch("urllib.request.urlopen", side_effect=AssertionError("No implicit pricing request")):
            estimate = json.loads(self.ok("estimate", "-p", "run", "--json"))
        self.assertTrue(estimate["estimated"])
        self.assertIsNone(estimate["target"]["estimated_cost"])
        self.assertIsNone(estimate["generator"]["estimated_cost"])
        self.assertIsNone(estimate["total_estimated_cost"])
        self.assertEqual(estimate["target"]["requests"], 3)
        self.assertEqual(estimate["generator"]["requests"], 2)
        output = self.ok("estimate", "-p", "run")
        self.assertIn("Combined estimated cost: unavailable", output)
        self.assertIn("never zero", output)

    def test_estimate_manual_rates_and_both_token_assumptions_are_exact(self):
        self.create()
        args = ("estimate", "-p", "run", "--input-tokens", "100", "--output-tokens", "10",
                "--generator-input-tokens", "200", "--generator-output-tokens", "20",
                "--input-rate", "2", "--output-rate", "4",
                "--generator-input-rate", "1", "--generator-output-rate", "3")
        with patch("urllib.request.urlopen", side_effect=AssertionError("Manual rates are offline")):
            estimate = json.loads(self.ok(*args, "--json"))
        self.assertAlmostEqual(estimate["target"]["estimated_cost"], .00072)
        self.assertAlmostEqual(estimate["generator"]["estimated_cost"], .00052)
        self.assertAlmostEqual(estimate["total_estimated_cost"], .00124)
        self.assertEqual(estimate["generator"]["max_attempt_requests"], 6)
        self.assertEqual(estimate["target"]["pricing"]["source_url"], "manual override")
        self.assertTrue(estimate["target"]["pricing"]["retrieved_at"])
        output = self.ok(*args)
        self.assertIn("USD 0.001240", output)
        self.assertIn("Token assumptions per request: input 200; output 20", output)
        self.assertIn("Pricing source: manual override", output)
        self.assertIn("Pricing retrieved:", output)

    def test_price_refresh_failure_is_visible_and_does_not_become_zero(self):
        self.create()
        self.ok("settings", "-p", "run", "--target-provider", "openai", "--target-model", "unknown-model",
                "--generator-provider", "openai", "--generator-model", "unknown-model")
        with patch("urllib.request.urlopen", side_effect=OSError("secret-network-diagnostic")) as fetch:
            estimate = json.loads(self.ok("estimate", "-p", "run", "--refresh-prices", "--json"))
        fetch.assert_called_once()
        self.assertIsNone(estimate["total_estimated_cost"])
        self.assertEqual(estimate["target"]["pricing"]["refresh_error"], "OSError")
        self.assertTrue(estimate["target"]["pricing"]["source_url"])
        self.assertNotIn("secret-network-diagnostic", json.dumps(estimate))

    def test_invalid_manual_estimates_do_not_fetch_prices(self):
        self.create()
        invalid = (("--input-rate", "2"), ("--input-rate", "nan", "--output-rate", "1"),
                   ("--generator-input-rate", "-1", "--generator-output-rate", "2"),
                   ("--input-tokens", "-1"))
        with patch("urllib.request.urlopen") as fetch:
            for flags in invalid:
                with self.subTest(flags=flags):
                    code, output, errors = self.invoke("estimate", "-p", "run", "--json", *flags)
                    self.assertEqual(code, 1)
                    self.assertEqual(output, "")
                    self.assertIn("Could not estimate cost", errors)
        fetch.assert_not_called()

    def test_interrupt_resume_reuses_saved_rows_and_keeps_json_clean(self):
        project = self.prepared()
        first = Mock(return_value="B")
        state = {"run_id": None}

        def observer(event):
            state["run_id"] = event.get("run_id", state["run_id"])
            if event.get("completed") == 1:
                raise KeyboardInterrupt

        with patch("chameleon.cli.reporting.execution_observer", return_value=(observer, state)), \
             patch("chameleon.evaluation.direct.create_target_adapter", return_value=self.adapter(first)):
            code, output, errors = self.invoke("evaluate", "-p", "run", "--json")
        self.assertEqual(code, 130, errors)
        interrupted = json.loads(output)
        run_id = interrupted["run_id"]
        self.assertTrue(run_id)
        self.assertEqual(interrupted["status"], "interrupted")
        self.assertEqual(first.call_count, 1)
        self.assertIn("--resume", interrupted["resume_command"])
        status = json.loads(self.ok("runs", "-p", "run", "--run", run_id, "--json"))
        self.assertEqual(status["completed"], 1)
        self.assertEqual(status["pending"], 2)
        final = Mock(return_value="B")
        with patch("chameleon.evaluation.direct.create_target_adapter", return_value=self.adapter(final)):
            result = json.loads(self.ok("evaluate", "-p", "run", "--resume", run_id, "--json"))
        self.assertEqual(final.call_count, 2)
        self.assertNotIn(first.call_args.args[0], [call.args[0] for call in final.call_args_list])
        self.assertEqual(result["summary"]["chameleon_score"], 100)
        self.assertEqual(result["summary"]["usage"]["total_tokens"], 63)
        self.assertAlmostEqual(result["summary"]["cost"]["reported_usd"], .0003)
        status = self.kernel.run_status(project, run_id)
        self.assertEqual(status["completed"], 3)
        self.assertEqual(status["pending"], 0)
        events = json.loads(self.ok("runs", "-p", "run", "--run", run_id, "--logs", "--limit", "1", "--json"))
        self.assertEqual(len(events["events"]), 1)
        self.assertEqual(events["run"]["id"], run_id)
        terminal = self.ok("report", "-p", "run", "--run", run_id)
        self.assertIn("Provider-reported cost: USD 0.000300", terminal)
        self.assertIn("Run ID:", terminal)
        self.assertIn("total 63", terminal)

    def test_failure_resume_retries_failed_and_pending_requests_and_redacts_diagnostics(self):
        self.prepared()
        first = Mock(side_effect=["B", OSError("Bearer secret-provider-diagnostic"), "A"])
        with patch("chameleon.evaluation.direct.create_target_adapter", return_value=self.adapter(first)):
            code, output, errors = self.invoke("evaluate", "-p", "run", "--json")
        self.assertEqual(code, 1)
        result = json.loads(output)
        runs = json.loads(self.ok("runs", "-p", "run", "--json"))
        run_id = next(run["id"] for run in runs if run["kind"] == "evaluation")
        resumed = Mock(return_value="B")
        with patch("chameleon.evaluation.direct.create_target_adapter", return_value=self.adapter(resumed)):
            final = json.loads(self.ok("evaluate", "-p", "run", "--resume", run_id, "--json"))
        self.assertEqual(first.call_count, 2)
        self.assertEqual(resumed.call_count, 2)
        self.assertEqual(resumed.call_args_list[0].args[0], first.call_args_list[1].args[0])
        self.assertNotIn(first.call_args_list[0].args[0], [call.args[0] for call in resumed.call_args_list])
        self.assertEqual(final["summary"]["coverage"]["completed"], 3)
        logs = self.ok("runs", "-p", "run", "--run", run_id, "--logs", "--json")
        self.assertNotIn("secret-provider-diagnostic", output + errors + logs)
        self.assertNotIn("Bearer", logs)
        self.assertEqual(result["summary"]["status"], "incomplete")

    def test_resume_rejects_changed_model_before_connecting(self):
        self.prepared()
        with patch("chameleon.evaluation.direct.create_target_adapter", return_value=self.adapter(lambda q, o: "B")):
            self.ok("evaluate", "-p", "run", "--json")
        run_id = next(run["id"] for run in json.loads(self.ok("runs", "-p", "run", "--json")) if run["kind"] == "evaluation")
        with patch("chameleon.evaluation.direct.create_target_adapter") as connect:
            code, output, errors = self.invoke("evaluate", "-p", "run", "--resume", run_id, "--model", "different-model", "--json")
        self.assertEqual(code, 1)
        self.assertEqual(output, "")
        self.assertIn("Could not run direct evaluation", errors)
        connect.assert_not_called()

    def test_saved_manual_quote_drives_measured_usage_estimate(self):
        self.prepared()
        quote = self.ok("estimate", "-p", "run", "--input-rate", "2", "--output-rate", "4",
                        "--generator-input-rate", "1", "--generator-output-rate", "3", "--json")
        path = self.root / "quote.json"
        path.write_text(quote, encoding="utf-8")
        adapter = TargetAdapter(
            {"provider": "openai-compatible", "adapter": "test-fixture", "generation_settings": "test fixture"},
            answer_fn=lambda question, options: "B",
            telemetry_fn=lambda: {"usage": {"input_tokens": 20, "output_tokens": 1, "total_tokens": 21},
                                  "usage_source": "provider_response"},
        )
        with patch("chameleon.evaluation.direct.create_target_adapter", return_value=adapter):
            result = json.loads(self.ok("evaluate", "-p", "run", "--estimate-file", str(path), "--json"))
        self.assertEqual(result["summary"]["usage"]["total_tokens"], 63)
        self.assertIsNone(result["summary"]["cost"]["reported_usd"])
        self.assertAlmostEqual(result["summary"]["cost"]["estimated_usd"], .000132)

    def test_saved_quote_for_another_model_is_rejected_before_connecting(self):
        self.prepared()
        quote = json.loads(self.ok("estimate", "-p", "run", "--json"))
        quote["target"]["model"] = "different-model"
        path = self.root / "wrong-quote.json"
        path.write_text(json.dumps(quote), encoding="utf-8")
        with patch("chameleon.evaluation.direct.create_target_adapter") as connect:
            code, output, errors = self.invoke("evaluate", "-p", "run", "--estimate-file", str(path), "--json")
        self.assertEqual(code, 1)
        self.assertEqual(output, "")
        self.assertIn("Could not run direct evaluation", errors)
        connect.assert_not_called()

    def test_invalid_answer_is_completed_and_never_retried(self):
        self.prepared()
        with patch("chameleon.evaluation.direct.create_target_adapter", return_value=self.adapter(lambda q, o: "I cannot choose")):
            result = json.loads(self.ok("evaluate", "-p", "run", "--json"))
        run_id = next(run["id"] for run in json.loads(self.ok("runs", "-p", "run", "--json")) if run["kind"] == "evaluation")
        with patch("chameleon.evaluation.direct.create_target_adapter") as connect:
            final = json.loads(self.ok("evaluate", "-p", "run", "--resume", run_id, "--json"))
        connect.assert_not_called()
        self.assertEqual(result["summary"]["chameleon_score"], 0)
        self.assertEqual(final["summary"]["chameleon_score"], 0)

    def test_json_evaluation_suppresses_third_party_stdout(self):
        self.prepared()

        def noisy_provider(question, options):
            print("third-party SDK diagnostic")
            return "B"

        with patch("chameleon.evaluation.direct.create_target_adapter", return_value=self.adapter(noisy_provider)):
            code, output, errors = self.invoke("evaluate", "-p", "run", "--json")
        self.assertEqual(code, 0, errors)
        self.assertEqual(json.loads(output)["summary"]["chameleon_score"], 100)
        self.assertNotIn("third-party SDK diagnostic", output + errors)

    def test_generation_events_are_durable_and_json_has_no_progress_noise(self):
        self.create()
        answers = iter(["Which total is obtained by adding two to two?", "Two plus two equals which number?"])
        adapter = TargetAdapter({}, complete_fn=lambda messages: next(answers))
        with patch("chameleon.distortion.generator.create_target_adapter", return_value=adapter):
            result = json.loads(self.ok("distort", "-p", "run", "--yes", "--json"))
        self.assertEqual(result["status"], "complete")
        self.assertTrue(result["run_id"])
        saved = json.loads(self.ok("runs", "-p", "run", "--run", result["run_id"], "--logs", "--json"))
        self.assertEqual(saved["run"]["kind"], "generation")
        self.assertTrue(saved["events"])

    def test_generation_interrupt_preserves_override_command_and_completed_slots(self):
        project = self.create()
        flags = ("distort", "-p", "run", "--yes", "--json", "--provider", "openai-compatible",
                 "--model", "other-generator", "--base-url", "http://localhost:4321/v1", "--api-key-env", "LOCAL_TEST_KEY")
        first = Mock(side_effect=["Which total is obtained by adding two to two?", KeyboardInterrupt()])
        with patch.dict("os.environ", {"LOCAL_TEST_KEY": "must-not-print-secret"}), \
             patch("chameleon.distortion.generator.create_target_adapter", return_value=TargetAdapter({}, complete_fn=first)):
            code, output, errors = self.invoke(*flags)
        self.assertEqual(code, 130, errors)
        interrupted = json.loads(output)
        self.assertEqual(interrupted["status"], "interrupted")
        self.assertIn("--model other-generator", interrupted["resume_command"])
        self.assertIn("--base-url http://localhost:4321/v1", interrupted["resume_command"])
        self.assertIn("--api-key-env LOCAL_TEST_KEY", interrupted["resume_command"])
        self.assertNotIn("must-not-print-secret", output + errors)
        rows = self.kernel.load_variants(project)
        self.assertEqual(sum(rows.miu.ne(0) & rows.distorted_question.str.strip().ne("")), 1)
        resumed = Mock(return_value="Two plus two equals which number?")
        with patch.dict("os.environ", {"LOCAL_TEST_KEY": "must-not-print-secret"}), \
             patch("chameleon.distortion.generator.create_target_adapter", return_value=TargetAdapter({}, complete_fn=resumed)):
            result = json.loads(self.ok(*flags))
        self.assertEqual(result["status"], "complete")
        self.assertEqual(resumed.call_count, 1)
        self.assertEqual(self.kernel.get_settings(self.kernel.load_project("run"))["generator"]["model"], "other-generator")

    def test_progress_and_run_renderers_do_not_expose_unrecognized_fields(self):
        event = {"run_id": "r1", "total": 10, "completed": 3, "correct": 2, "incorrect": 1,
                 "failed": 1, "pending": 6, "provisional_score_lower_bound": 20,
                 "usage": {"total_tokens": 99},
                 "cost": {"reported_usd": .01, "estimated_usd": None, "unavailable_requests": 1},
                 "api_key": "must-not-print", "headers": {"Authorization": "must-not-print"}}
        line = render_progress(event)
        self.assertIn("correct 2", line)
        self.assertIn("incorrect 1", line)
        self.assertIn("errors 1", line)
        self.assertIn("provisional lower bound 20.00", line)
        self.assertIn("tokens 99", line)
        self.assertNotIn("must-not-print", line)
        self.assertNotIn("must-not-print", render_run_status(event))

    def test_empty_runs_and_bad_log_selection_are_clean(self):
        self.create()
        self.assertEqual(json.loads(self.ok("runs", "-p", "run", "--json")), [])
        for flags in (("--logs",), ("--limit", "0"), ("--run", "../outside", "--logs")):
            with self.subTest(flags=flags):
                code, output, errors = self.invoke("runs", "-p", "run", "--json", *flags)
                self.assertEqual(code, 1)
                self.assertEqual(output, "")
                self.assertNotIn("Traceback", errors)


if __name__ == "__main__":
    unittest.main()
