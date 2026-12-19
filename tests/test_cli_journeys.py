"""Public CLI authoring and durable pipeline journeys, using actual shared storage."""
import json
import threading
import unittest
from unittest.mock import Mock, patch

from tests import test_cli_release as fixtures
from chameleon.models.providers import TargetAdapter
from chameleon.operations import start_operation, wait_operation


class CliJourneyTests(unittest.TestCase):
    setUp = fixtures.CliReleaseTests.setUp
    invoke = fixtures.CliReleaseTests.invoke
    ok = fixtures.CliReleaseTests.ok
    create = fixtures.CliReleaseTests.create
    generate = fixtures.CliReleaseTests.generate
    approve = fixtures.CliReleaseTests.approve

    def probe(self, connection, **kwargs):
        return {"status": "connected", "provider": connection["provider"], "model": connection["model"],
                "base_url": connection.get("base_url"), "modality": kwargs["modality"],
                "request_message": "Reply with the word OK.", "response": "OK from fixture", "latency_seconds": .01,
                "usage": {}, "usage_source": "unavailable", "signature": "test-only", "checked_at": "fixture"}

    def test_author_append_export_and_reference_answer_literal(self):
        destination = self.root / "authored.json"
        self.ok("questions", "--add", "--question", "Return the literal code", "--question-type", "reference_answer",
                "--answer", "001, MiXeD", "--export", str(destination))
        self.ok("questions", "--file", str(destination), "--add", "--question", "Is two even?",
                "--options", '{"A":"Yes","B":"No"}', "--answer", "A")
        document = json.loads(destination.read_text())
        self.assertEqual(document["schema_version"], "chameleon-questions-v1")
        self.assertEqual(document["questions"][0]["correct_answer"], "001, MiXeD")
        self.assertEqual(document["questions"][0]["answer_options"], {})
        self.assertEqual(len({row["question_id"] for row in document["questions"]}), 2)
        before = destination.read_bytes()
        code, _, errors = self.invoke("questions", "--file", str(destination), "--add", "--question", "Invalid",
                                       "--options", '{"A":"Only one"}', "--answer", "A")
        self.assertEqual(code, 1, errors)
        self.assertEqual(destination.read_bytes(), before)
        self.source = destination
        project = self.create()
        exported = json.loads(self.ok("questions", "-p", "run", "--json"))
        self.assertEqual(exported, document)
        self.assertTrue((project.original_data_dir / "questions.json").is_file())
        code, _, error = self.invoke("questions", "-p", "run", "--add", "--question", "Mutation", "--answer", "0")
        self.assertEqual(code, 1)
        self.assertIn("immutable", error)

    def test_json_authoring_never_prompts_and_project_json_is_authoritative(self):
        with patch("builtins.input", side_effect=AssertionError("JSON must never prompt")):
            code, output, error = self.invoke("questions", "--add", "--json")
        self.assertEqual(code, 1)
        self.assertEqual(output, "")
        self.assertIn("--question", error)
        project = self.create()
        (project.original_data_dir / "questions.csv").write_text("broken,mirror\n1,2\n")
        self.ok("validate", "-p", "run")
        plan = json.loads(self.ok("plan", "-p", "run", "--all-questions", "--json"))
        self.assertEqual(plan["question_count"], 1)
        self.assertEqual(plan["questions"][0]["question_id"], "001")
        self.assertEqual(plan["questions"][0]["question_type"], "multiple_choice")

    def test_plan_offline_full_settings_counts_and_manual_quote(self):
        self.create()
        with patch("socket.socket.connect", side_effect=AssertionError("Dry run is offline")), \
             patch("chameleon.preflight.check_connection", side_effect=AssertionError("No model diagnostics")):
            plan = json.loads(self.ok("plan", "-p", "run", "--questions", "0", "--json",
                                     "--input-tokens", "100", "--output-tokens", "10", "--input-rate", "2", "--output-rate", "4"))
        self.assertEqual(plan["settings"]["levels"], [0, .5, 1])
        self.assertEqual(plan["questions"], [])
        self.assertEqual(plan["request_plan"]["target_requests"], 3)
        self.assertEqual(plan["validation"]["model_connection"], "not_checked")
        self.assertAlmostEqual(plan["cost_estimate"]["target"]["estimated_cost"], .00072)
        self.assertIsNone(plan["cost_estimate"]["total_estimated_cost"])
        self.assertEqual(self.invoke("plan", "-p", "run", "--questions", "-1")[0], 1)

    def test_local_presets_and_actual_probe_receipt(self):
        self.ok("init", "--name", "run", "--data", str(self.source), "--model", "loaded-model", "--local-server", "ollama",
                "--generator-model", "generator", "--generator-local-server", "lmstudio", "--mu", "0,1", "--variants", "1", "--yes")
        settings = json.loads(self.ok("settings", "-p", "run", "--json"))
        self.assertEqual(settings["target"]["base_url"], "http://localhost:11434/v1")
        self.assertEqual(settings["generator"]["base_url"], "http://localhost:1234/v1")
        self.ok("settings", "-p", "run", "--target-local-server", "vllm")
        with patch("chameleon.models.providers.create_target_adapter", return_value=TargetAdapter({}, complete_fn=lambda _: "ACTUAL REPLY")) as adapter:
            receipt = json.loads(self.ok("connect", "-p", "run", "--json"))
        self.assertEqual(receipt["response"], "ACTUAL REPLY")
        self.assertEqual(receipt["request_message"], "Reply with the word OK.")
        self.assertEqual(adapter.call_args.kwargs["base_url"], "http://localhost:8000/v1")
        self.assertIsNone(adapter.call_args.kwargs["api_key"])

    def media_questions(self, *, mixed=False):
        import wave
        with wave.open(str(self.root / "tone.wav"), "wb") as sound:
            sound.setparams((1, 2, 16000, 0, "NONE", ""))
            sound.writeframes(b"\x00\x20\x00\xe0" * 8000)
        source = self.root / "audio.json"
        questions = [{"question": "Which sound is present?", "question_type": "multiple_choice",
                      "answer_options": {"A": "Tone", "B": "Speech"}, "correct_answer": "A",
                      "asset_path": "tone.wav", "invariants": "The sound is a tone."}]
        if mixed:
            questions.append(dict(questions[0], question="Name the sound.", question_type="reference_answer",
                                  answer_options={}, correct_answer="tone"))
        source.write_text(json.dumps(questions), encoding="utf-8")
        return ("init", "--name", "run", "--data", str(source), "--modality", "audio", "--mu", "0,1", "--yes")

    def test_media_default_count_and_explicit_overrides(self):
        args = self.media_questions()
        for name, extra, expected in (("standard", (), 1), ("full", ("--preset", "full"), 10),
                                      ("custom", ("--variants", "4"), 4), ("ten", ("--variants", "10"), 10)):
            self.ok(*args, "--name", name, "--local-server", "media", *extra)
            self.assertEqual(self.kernel.get_settings(self.kernel.load_project(name))["variants"], expected)
        with patch("builtins.input", return_value=""):
            self.ok(*args[:-1], "--local-server", "media")
        self.assertEqual(self.kernel.get_settings(self.kernel.load_project("run"))["variants"], 1)

    def test_media_axis_requires_a_wording_model_before_archiving(self):
        self.ok(*self.media_questions(), "--local-server", "media")
        self.ok("distort", "-p", "run", "--yes")
        self.ok("review", "-p", "run", "--approve", "--all", "--reviewer", "Fixture",
                "--reason", "The same tone is audible at reduced gain.")
        project = self.kernel.load_project("run")
        source = project.distorted_data_dir / "distortions_complete.csv"
        before = source.read_bytes()
        for axis in ("joint", "question"):
            code, _, error = self.invoke("settings", "-p", "run", "--axis", axis, "--reset-variants")
            self.assertEqual(code, 1)
            self.assertIn("separate text generator", error)
            self.assertEqual(source.read_bytes(), before)
            self.assertFalse((project.project_dir / "variant_history").exists())
            self.assertEqual(self.kernel.get_settings(self.kernel.load_project("run"))["axis"], "media")
        self.ok("settings", "-p", "run", "--axis", "joint", "--reset-variants",
                "--generator-model", "text-model", "--generator-local-server", "llama_cpp")
        archive, = (project.project_dir / "variant_history").glob("*/distortions_complete.csv")
        self.assertEqual(archive.read_bytes(), before)

    def test_local_media_preset_selects_a_real_target_and_skips_the_generator(self):
        from chameleon.media.local import MODELS, ENDPOINT
        self.ok(*self.media_questions(), "--local-server", "media", "--generator-provider", "openai",
                "--generator-model", "unused")
        settings = json.loads(self.ok("settings", "-p", "run", "--json"))
        self.assertEqual(settings["target"], {"provider": "openai-compatible", "model": MODELS["audio"],
                                              "base_url": ENDPOINT, "api_key_env": None})
        self.assertEqual((settings["axis"], settings["transform"]), ("media", "gain"))
        self.assertNotIn("OPENAI_API_KEY", self.ok("doctor", "-p", "run"))
        with patch("chameleon.preflight.check_connection", side_effect=self.probe) as probes, \
             patch("chameleon.distortion.generator.create_target_adapter", side_effect=AssertionError("Called a generator")):
            launched = json.loads(self.ok("launch", "-p", "run", "--yes", "--json"))
        self.assertEqual(launched["operation"]["status"], "needs_review")
        self.assertEqual(launched["plan"]["cost_estimate"]["generator"]["requests"], 0)
        self.assertEqual(probes.call_count, 1)
        self.assertEqual(probes.call_args.kwargs["modality"], "audio")
        self.assertEqual(probes.call_args.kwargs["sample"]["choices"], {"A": "Tone", "B": "Speech"})
        self.assertNotIn("correct_answer", probes.call_args.kwargs["sample"])
        self.ok("settings", "-p", "run", "--target-model", "other")
        with patch("chameleon.preflight.check_connection", side_effect=self.probe):
            checked = json.loads(self.ok("connect", "-p", "run", "--local-server", "media", "--json"))
        self.assertEqual(checked["model"], MODELS["audio"])
        updated = json.loads(self.ok("settings", "-p", "run", "--target-local-server", "media",
                                     "--target-base-url", "http://localhost:8888/v1", "--json"))
        self.assertEqual(updated["target"]["base_url"], "http://localhost:8888/v1")
        self.assertEqual(updated["target"]["model"], MODELS["audio"])

    def test_local_media_rejects_unsupported_designs_and_mixed_questions_before_requests(self):
        from chameleon.media.local import MODELS
        with patch("socket.socket.connect", side_effect=AssertionError("No network")):
            args = self.media_questions()
            for options, message in ((("--axis", "joint"), "text generator"),
                                     (("--model", MODELS["image"]), MODELS["audio"]),
                                     (("--base-url", "https://example.org/v1"), "loopback URL")):
                code, _, error = self.invoke(*args, "--local-server", "media", *options)
                self.assertEqual(code, 1)
                self.assertIn(message, error)
                self.assertFalse((self.projects / "run").exists())
            mixed = self.media_questions(mixed=True)
            code, _, error = self.invoke(*mixed, "--local-server", "media")
            self.assertEqual(code, 1)
            self.assertIn("multiple-choice", error)
            self.ok(*mixed, "--model", MODELS["audio"], "--base-url", "https://example.org/v1", "--axis", "media")
            for operation in (("connect", "--local-server"), ("settings", "--target-local-server")):
                code, _, error = self.invoke(*operation, "media", "-p", "run")
                self.assertEqual(code, 1)
                self.assertIn("multiple-choice", error)

    def test_launch_review_continue_and_report_preserve_accepted_quote(self):
        project = self.create()
        quote = self.root / "accepted.json"
        quote.write_text(self.ok("plan", "-p", "run", "--json", "--input-rate", "2", "--output-rate", "4"))
        generator = Mock(side_effect=["What sum results from two and two?", "Two added to two equals what?"])
        with patch("chameleon.preflight.check_connection", side_effect=self.probe) as probes, \
             patch("chameleon.distortion.generator.create_target_adapter", return_value=TargetAdapter({}, complete_fn=generator)), \
             patch("chameleon.evaluation.direct.create_target_adapter") as target:
            launched = json.loads(self.ok("launch", "-p", "run", "--yes", "--json", "--estimate-file", str(quote)))
        self.assertEqual(launched["operation"]["status"], "needs_review")
        self.assertEqual(probes.call_count, 2)
        self.assertEqual(generator.call_count, 2)
        target.assert_not_called()
        self.assertIn(str(self.projects.resolve()), launched["continue_command"])
        self.assertIsNotNone(launched["operation"]["cost_estimate"])
        with patch("chameleon.preflight.check_connection") as probes:
            code, output, error = self.invoke("continue", "-p", "run", "--yes", "--json")
        self.assertEqual(code, 1)
        self.assertEqual(output, "")
        self.assertIn("approve", error.lower())
        probes.assert_not_called()
        self.approve()
        answers = Mock(side_effect=["B", "B", "A"])
        with patch("chameleon.preflight.check_connection", side_effect=self.probe), \
             patch("chameleon.evaluation.direct.create_target_adapter", return_value=TargetAdapter({}, answer_fn=answers)):
            finished = json.loads(self.ok("continue", "-p", "run", "--yes", "--json"))
        self.assertEqual(finished["operation"]["status"], "completed")
        self.assertEqual(finished["operation"]["operation_id"], launched["operation"]["operation_id"])
        self.assertEqual(finished["operation"]["cost_estimate"], launched["operation"]["cost_estimate"])
        self.assertEqual(finished["report"]["summary"]["coverage"]["completed"], 3)
        self.assertEqual(answers.call_count, 3)
        logs = json.loads(self.ok("operations", "-p", "run", "--operation", launched["operation"]["operation_id"], "--logs", "--json"))
        self.assertEqual(logs["operation"]["status"], "completed")
        self.assertTrue(logs["events"])
        with patch("chameleon.preflight.check_connection") as probes:
            self.assertEqual(self.invoke("continue", "-p", "run", "--yes")[0], 1)
        probes.assert_not_called()

    def test_pause_command_waits_boundary_then_continue_only_pending_requests(self):
        project = self.create()
        (code, _, error), _ = self.generate()
        self.assertEqual(code, 0, error)
        self.approve()
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        def blocked(*args):
            entered.set()
            self.assertTrue(release.wait(5))
            return "B"
        with patch("chameleon.evaluation.direct.create_target_adapter", return_value=TargetAdapter({}, answer_fn=blocked)):
            operation = start_operation(self.kernel, project, stage="evaluation")
            self.assertTrue(entered.wait(5))
            paused = json.loads(self.ok("pause", "-p", "run", "--json"))
            self.assertEqual(paused["status"], "pausing")
            release.set()
            state = wait_operation(project, operation["operation_id"], timeout=10)
        self.assertEqual(state["status"], "paused")
        self.assertEqual(state["progress"]["completed"], 1)
        answers = Mock(return_value="B")
        with patch("chameleon.preflight.check_connection", side_effect=self.probe), \
             patch("chameleon.evaluation.direct.create_target_adapter", return_value=TargetAdapter({}, answer_fn=answers)):
            final = json.loads(self.ok("continue", "-p", "run", "--yes", "--json"))
        self.assertEqual(final["operation"]["status"], "completed")
        self.assertEqual(answers.call_count, 2)
        self.assertEqual(final["operation"]["run_id"], state["run_id"])

    def test_provider_failure_pauses_cli_and_resume_keeps_completed_rows(self):
        self.create()
        with patch("chameleon.preflight.check_connection", side_effect=self.probe), \
             patch("chameleon.distortion.generator.create_target_adapter", return_value=TargetAdapter({}, complete_fn=lambda _: "What is the sum of two and two?")):
            self.ok("launch", "-p", "run", "--yes", "--json")
        self.approve()
        initial = Mock(side_effect=["B", RuntimeError("PRIVATE provider balance and credential")])
        with patch("chameleon.preflight.check_connection", side_effect=self.probe), \
             patch("chameleon.evaluation.direct.create_target_adapter", return_value=TargetAdapter({}, answer_fn=initial)):
            output = self.ok("continue", "-p", "run", "--yes", "--json")
        self.assertNotIn("PRIVATE", output)
        paused = json.loads(output)
        self.assertEqual(paused["operation"]["status"], "paused")
        self.assertEqual(paused["operation"]["pause_reason"], "provider_error")
        self.assertEqual(initial.call_count, 2)
        remaining = Mock(return_value="B")
        with patch("chameleon.preflight.check_connection", side_effect=self.probe), \
             patch("chameleon.evaluation.direct.create_target_adapter", return_value=TargetAdapter({}, answer_fn=remaining)):
            final = json.loads(self.ok("continue", "-p", "run", "--yes", "--json"))
        self.assertEqual(remaining.call_count, 2)
        self.assertEqual(final["operation"]["run_id"], paused["operation"]["run_id"])
        self.assertEqual(final["report"]["summary"]["coverage"]["completed"], 3)

    def test_workflow_uses_review_gate_and_changed_design_blocks_probe(self):
        self.create()
        with patch("chameleon.preflight.check_connection", side_effect=self.probe), \
             patch("chameleon.distortion.generator.create_target_adapter", return_value=TargetAdapter({}, complete_fn=lambda _: "What is the sum of two and two?")):
            output = self.ok("workflow", "-p", "run")
        self.assertIn("Review the variants", output)
        self.assertIn(str(self.projects.resolve()), output)
        self.approve()
        self.ok("settings", "-p", "run", "--answer-format", "strict")
        with patch("chameleon.preflight.check_connection") as probes:
            code, _, error = self.invoke("continue", "-p", "run", "--yes")
        self.assertEqual(code, 1)
        self.assertIn("design changed", error)
        probes.assert_not_called()

    def test_reference_batch_rejected_before_model_or_credential_prompts(self):
        path = self.root / "reference.json"
        self.ok("questions", "--add", "--question", "Give the code", "--question-type", "reference_answer", "--answer", "001", "--export", str(path))
        self.source = path
        self.create()
        with patch("builtins.input", side_effect=AssertionError("No prompts")), \
             patch("socket.socket.connect", side_effect=AssertionError("No network")):
            for args in (("evaluate", "-p", "run", "--mode", "batch"),
                         ("init", "--name", "batch", "--data", str(path), "--model", "gpt", "--evaluation-mode", "batch", "--yes")):
                code, _, error = self.invoke(*args)
                self.assertEqual(code, 1)
                self.assertIn("Reference-answer", error)

    def test_reference_literal_survives_review_import_evaluation_and_terminal_report(self):
        path = self.root / "reference.json"
        self.ok("questions", "--add", "--question", "Give the exact code", "--question-type", "reference_answer",
                "--answer", "001", "--export", str(path))
        self.source = path
        self.create()
        (code, _, errors), _ = self.generate("What is the exact code?", "State the exact code.")
        self.assertEqual(code, 0, errors)
        review = self.root / "review.csv"
        self.ok("review", "-p", "run", "--export", str(review))
        self.ok("review", "-p", "run", "--import", str(review))
        self.assertEqual(set(self.kernel.load_variants(self.kernel.load_project("run")).answer), {"001"})
        self.approve()
        answer = Mock(side_effect=["001", "1e3", "001"])
        with patch("chameleon.evaluation.direct.create_target_adapter", return_value=TargetAdapter({}, answer_fn=answer)):
            report = json.loads(self.ok("evaluate", "-p", "run", "--json"))
        self.assertEqual(report["summary"]["coverage"]["completed"], 3)
        self.assertEqual(report["failures"][0]["correct_answer"], "001")
        self.assertEqual(report["failures"][0]["raw_model_answer"], "1e3")
        terminal = self.ok("report", "-p", "run")
        self.assertIn("001", terminal)
        self.assertIn("1e3", terminal)


if __name__ == "__main__":
    unittest.main()
