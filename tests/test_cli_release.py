"""Release journeys through the public CLI, with only inference replaced by fixtures.

Live network/model and browser execution are separate release gates. These tests
exercise real files, generation, review bindings, evaluation, scoring and reports.
"""

import contextlib
import csv
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from chameleon.cli.commands import main
from chameleon.kernel import BenchmarkKernel
from chameleon.models.providers import TargetAdapter


class CliReleaseTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.projects = self.root / "projects with spaces"
        self.source = self.root / "questions.csv"
        with self.source.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["question_id", "subject", "question", "answer_options", "correct_answer"])
            writer.writerow(["001", "Arithmetic", "What is two plus two?", '{"A":"3","B":"4"}', "B"])
        self.kernel = BenchmarkKernel(self.projects)

    def invoke(self, *args):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            try:
                code = main([*args, "--projects-dir", str(self.projects)])
            except SystemExit as exc:
                code = exc.code
        return code, output.getvalue(), errors.getvalue()

    def ok(self, *args):
        code, output, errors = self.invoke(*args)
        self.assertEqual(code, 0, (args, output, errors))
        self.assertNotIn("Traceback", output + errors)
        return output

    def create(self, name="run", *extra):
        self.ok("init", "--name", name, "--data", str(self.source), "--model", "fixture-model",
                "--provider", "openai-compatible", "--base-url", "http://localhost:1234/v1",
                "--mu", "0,0.5,1", "--variants", "1", "--yes", *extra)
        return self.kernel.load_project(name)

    def generate(self, *responses, name="run"):
        responses = responses or ("Which total is obtained by adding two to two?", "Two plus two equals which number?")
        complete = Mock(side_effect=responses)
        adapter = TargetAdapter({"provider": "openai-compatible"}, complete_fn=complete)
        with patch("chameleon.distortion.generator.create_target_adapter", return_value=adapter):
            result = self.invoke("distort", "-p", name, "--yes")
        return result, complete

    def approve(self, *selection):
        return self.ok("review", "-p", "run", "--approve", "--reviewer", "Fixture reviewer",
                       "--reason", "Both wordings ask the same arithmetic question with unchanged choices.",
                       *(selection or ("--all",)))

    def evaluate(self, *answers, extra=()):
        answer = Mock(side_effect=answers or ("B", "B", "A"))
        adapter = TargetAdapter({"provider": "openai-compatible", "adapter": "test-fixture", "generation_settings": "test fixture"}, answer_fn=answer)
        with patch("chameleon.evaluation.direct.create_target_adapter", return_value=adapter):
            result = self.invoke("evaluate", "-p", "run", *extra)
        return result, answer

    def test_every_command_exposes_help_without_side_effects(self):
        commands = ("demo", "ui", "init", "validate", "doctor", "list", "status", "analyze",
                    "distort", "evaluate", "workflow", "modules", "settings", "review", "report", "verify", "compare",
                    "connect", "delete", "edit", "config", "runs", "estimate", "keys", "help")
        with patch("builtins.input", side_effect=AssertionError("Help must never prompt")):
            for command in commands:
                with self.subTest(command=command):
                    self.assertIn("usage: chameleon", self.ok(command, "--help"))
            self.assertIn("Available commands", self.ok("help"))
        self.assertFalse(self.projects.exists())

    def test_python_module_entrypoint_runs_and_parser_errors_exit_two(self):
        run = subprocess.run([sys.executable, "-m", "chameleon", "modules", "--json"],
                             capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual({module["id"] for module in json.loads(run.stdout)},
                         {"text", "image", "audio", "video", "time_series", "sensor"})
        code, _, error = self.invoke("evaluate")
        self.assertEqual(code, 2)
        self.assertIn("required", error)
        code, _, error = self.invoke("unknown-command")
        self.assertEqual(code, 2)
        self.assertIn("invalid choice", error)

    def test_complete_file_generation_review_report_journey(self):
        self.assertIn("No projects found", self.ok("list"))
        project = self.create()
        self.ok("validate", "--data", str(self.source))
        self.ok("validate", "-p", "run")
        self.assertIn("Local checks passed", self.ok("doctor", "-p", "run"))
        (code, output, errors), complete = self.generate()
        self.assertEqual(code, 0, errors)
        self.assertEqual(complete.call_count, 2)
        for call in complete.call_args_list:
            self.assertTrue(call.args[0][-1]["content"].endswith("What is two plus two?"))
            self.assertIn("Do not answer or solve it", call.args[0][-1]["content"])
            self.assertNotIn('"B":"4"', str(call.args))
        before = json.loads(self.ok("status", "-p", "run", "--json"))
        self.assertEqual(before["variants"]["rows"], 3)
        self.assertEqual(before["variants"]["review"]["unreviewed"], 2)
        export = self.root / "review" / "rows.csv"
        self.ok("review", "-p", "run", "--export", str(export))
        self.assertEqual(len(pd.read_csv(export)), 3)
        self.approve("--question-id", "001")
        (code, output, errors), answers = self.evaluate()
        self.assertEqual(code, 0, errors)
        self.assertEqual(answers.call_count, 3)
        self.assertIn("CHAMELEON BENCHMARK REPORT", output)
        self.assertIn("μ", output)
        self.assertIn("Received: A", output)
        report = json.loads(self.ok("report", "-p", "run", "--json"))
        self.assertEqual(report["summary"]["status"], "complete")
        self.assertEqual(report["summary"]["coverage"], {"completed": 3, "expected": 3, "fraction": 1.0})
        directory = Path(report["run_directory"])
        for filename in ("REPORT.md", "score.json", "results.csv", "failures.csv"):
            self.assertTrue((directory / filename).is_file(), filename)
        self.assertIn("CHAMELEON BENCHMARK REPORT", self.ok("report", "-p", "run", "--run", directory.name))
        self.assertIn("CHAMELEON BENCHMARK REPORT", self.ok("analyze", "-p", "run"))
        self.assertEqual(len(report["failures"]), 1)
        self.assertIn("Failures: 1", self.ok("report", "-p", "run", "--failures", "0"))
        after = json.loads(self.ok("status", "-p", "run", "--json"))
        self.assertEqual(after["variants"]["review"]["approved"], 2)
        self.assertEqual(Path(after["latest_report"]), directory)
        self.assertTrue(project.project_dir.is_dir())

    def test_list_shows_effective_settings_after_edit(self):
        self.create()
        self.ok("settings", "-p", "run", "--mu", "0,0.125,1", "--target-model", "new-target",
                "--generator-model", "new-generator", "--distortions-per-question", "2")
        listing = self.ok("list")
        self.assertIn("new-target", listing)
        self.assertIn("new-generator", listing)
        self.assertIn("0.125", listing)
        self.assertIn("Distortions/Question: 2", listing)
        self.assertNotIn("fixture-model", listing)

    def test_list_preserves_legacy_synthetic_projects(self):
        from chameleon.core.project import Project
        from chameleon.core.schemas import BackendType, DistortionEngineConfig, Modality
        Project.create("legacy", Modality.TEXT, "Synthetic fixture", BackendType.DUMMY,
                       base_dir=self.projects,
                       distortion_engine=DistortionEngineConfig(vendor="bundled", model_name="Hand-written"))
        listing = self.ok("list")
        self.assertIn("Synthetic fixture", listing)
        self.assertNotIn("Could not load effective settings", listing)

    def test_all_provider_names_and_aliases_create_without_network(self):
        providers = {"openai": "openai", "anthropic": "anthropic", "claude": "anthropic",
                     "gemini": "gemini", "google": "gemini", "xai": "xai", "grok": "xai",
                     "openrouter": "openrouter", "openai-compatible": "openai-compatible", "local": "openai-compatible"}
        with patch("socket.socket.connect", side_effect=AssertionError("Setup must be offline")):
            for index, (supplied, canonical) in enumerate(providers.items()):
                with self.subTest(provider=supplied):
                    name = "provider" + str(index)
                    extra = ("--base-url", "http://localhost:1234/v1") if canonical == "openai-compatible" else ()
                    self.ok("init", "--name", name, "--data", str(self.source), "--model", "exact-model-id",
                            "--provider", supplied, "--mu", "0,1", "--yes", *extra)
                    settings = json.loads(self.ok("settings", "-p", name, "--json"))
                    self.assertEqual(settings["target"]["provider"], canonical)
                    self.assertEqual(settings["generator"], settings["target"])
                    self.assertFalse((self.projects / name / ".env").exists())

    def test_generation_failure_is_nonzero_and_resume_only_requests_missing_slots(self):
        self.create()
        (code, _, errors), complete = self.generate("Which total is obtained by adding two to two?", "", "", "")
        self.assertEqual(code, 1)
        self.assertIn("incomplete", errors)
        self.assertEqual(complete.call_count, 4)
        (code, _, errors), complete = self.generate("Two plus two equals which number?")
        self.assertEqual(code, 0, errors)
        self.assertEqual(complete.call_count, 1)
        rows = self.kernel.load_variants(self.kernel.load_project("run"))
        self.assertEqual(len(rows), 3)
        self.assertTrue(rows.distorted_question.str.len().gt(0).all())

    def test_edited_review_import_cannot_reuse_or_forge_approval(self):
        self.create()
        self.generate()
        self.approve()
        exported = self.root / "edits.csv"
        self.ok("review", "-p", "run", "--export", str(exported))
        frame = pd.read_csv(exported, keep_default_na=False, dtype={"question_id": str, "distortion_id": str})
        frame.loc[1, "distorted_question"] = "What total results when two is added to two?"
        frame.loc[1, "semantic_review"] = "approved"
        frame.to_csv(exported, index=False)
        data = json.loads(self.ok("review", "-p", "run", "--import", str(exported), "--json"))
        self.assertEqual(data[1]["semantic_review"], "unreviewed")
        self.assertEqual(data[2]["semantic_review"], "approved")
        with patch("chameleon.evaluation.direct.create_target_adapter") as target:
            code, _, errors = self.invoke("evaluate", "-p", "run")
        self.assertEqual(code, 1)
        self.assertIn("Approve every variant", errors)
        target.assert_not_called()

    def test_selected_rejection_blocks_inference_and_can_be_revised(self):
        project = self.create()
        self.generate()
        self.approve()
        distortion_id = str(self.kernel.load_variants(project).iloc[1].distortion_id)
        rows = json.loads(self.ok("review", "-p", "run", "--reject", "--distortion-id", distortion_id,
                                  "--reviewer", "Fixture reviewer", "--reason", "Requires another inspection", "--json"))
        self.assertEqual([row["semantic_review"] for row in rows], ["baseline", "rejected", "approved"])
        with patch("chameleon.evaluation.direct.create_target_adapter") as target:
            code, _, _ = self.invoke("evaluate", "-p", "run", "--allow-unreviewed")
        self.assertEqual(code, 1)
        target.assert_not_called()
        self.approve("--distortion-id", distortion_id)
        (code, _, errors), _ = self.evaluate()
        self.assertEqual(code, 0, errors)

    def test_invalid_review_selectors_do_not_mutate_rows(self):
        project = self.create()
        self.generate()
        original = self.kernel.load_variants(project).to_csv(index=False)
        cases = (("--all", "--question-id", "001"), ("--question-id", "missing"), ("--distortion-id", "missing"))
        for selection in cases:
            with self.subTest(selection=selection):
                code, _, errors = self.invoke("review", "-p", "run", "--approve", "--reviewer", "Tester", "--reason", "Checked", *selection)
                self.assertEqual(code, 1, errors)
                self.assertEqual(self.kernel.load_variants(project).to_csv(index=False), original)
        code, _, errors = self.invoke("review", "-p", "run", "--approve", "--all")
        self.assertEqual(code, 1)
        self.assertIn("--reviewer and --reason", errors)

    def test_transport_failure_withholds_score_and_returns_nonzero(self):
        self.create()
        self.generate()
        self.approve()
        (code, output, errors), answer = self.evaluate("B", TimeoutError("private transport detail"), "B")
        self.assertEqual(code, 1, errors)
        self.assertEqual(answer.call_count, 2)
        self.assertIn("Score withheld", output)
        self.assertNotIn("private transport detail", output + errors)
        report = json.loads(self.ok("report", "-p", "run", "--json"))
        self.assertEqual(report["summary"]["status"], "incomplete")
        self.assertIsNone(report["summary"]["chameleon_score"])
        self.assertEqual(report["summary"]["coverage"]["completed"], 1)

    def test_explicit_unreviewed_evaluation_is_labelled_provisional(self):
        self.create()
        self.generate()
        (code, _, errors), _ = self.evaluate(extra=("--allow-unreviewed",))
        self.assertEqual(code, 0, errors)
        report = json.loads(self.ok("report", "-p", "run", "--json"))
        self.assertEqual(report["summary"]["status"], "complete_unreviewed")
        self.assertTrue(any("provisional" in warning for warning in report["summary"]["warnings"]))

    def test_workflow_stops_at_review_and_resumes(self):
        self.create()
        self.generate()
        with patch("chameleon.evaluation.direct.create_target_adapter") as target:
            code, _, errors = self.invoke("workflow", "-p", "run", "--skip-distortion")
        self.assertEqual(code, 1)
        self.assertIn("Approve every variant", errors)
        target.assert_not_called()
        self.approve()
        adapter = TargetAdapter({"provider": "openai-compatible", "adapter": "test-fixture", "generation_settings": "test fixture"}, answer_fn=lambda question, choices: "B")
        with patch("chameleon.evaluation.direct.create_target_adapter", return_value=adapter):
            self.assertIn("Chameleon Score 100.00", self.ok("workflow", "-p", "run", "--skip-distortion"))
        self.assertIn("CHAMELEON BENCHMARK REPORT", self.ok("workflow", "-p", "run", "--skip-distortion", "--skip-evaluation"))
        self.ok("workflow", "-p", "run", "--skip-distortion", "--skip-evaluation", "--skip-analysis")

    def test_connection_probe_success_empty_and_transport_error(self):
        self.create()
        for role in ("target", "generator"):
            with self.subTest(role=role):
                complete = Mock(return_value="OK")
                with patch("chameleon.models.providers.create_target_adapter", return_value=TargetAdapter({}, complete_fn=complete)):
                    self.assertIn("Connection verified", self.ok("connect", "-p", "run", "--role", role))
                complete.assert_called_once()
        for effect in ("", RuntimeError("private provider response")):
            with self.subTest(effect=type(effect).__name__):
                complete = Mock(side_effect=effect) if isinstance(effect, Exception) else Mock(return_value=effect)
                with patch("chameleon.models.providers.create_target_adapter", return_value=TargetAdapter({}, complete_fn=complete)):
                    code, _, errors = self.invoke("connect", "-p", "run")
                self.assertEqual(code, 1)
                self.assertIn("Connection check failed", errors)
                self.assertNotIn("private provider response", errors)

    def test_native_mistral_generator_probe_and_dependency_guidance(self):
        self.create()
        self.ok("settings", "-p", "run", "--generator-provider", "mistral", "--generator-model", "mistral-small-latest")
        complete = Mock(return_value="OK")
        with patch.dict("os.environ", {"MISTRAL_API_KEY": "private-test-key"}), patch(
            "chameleon.models.providers.create_target_adapter", return_value=TargetAdapter({}, complete_fn=complete)
        ) as connect:
            self.assertIn("Connection verified", self.ok("connect", "-p", "run", "--role", "generator"))
        self.assertEqual(connect.call_args.kwargs["provider"], "mistral")
        complete.assert_called_once()
        with patch("chameleon.cli.onboarding.find_spec", return_value=None):
            output = self.ok("doctor", "-p", "run")
        self.assertIn("Paraphrase generation dependencies missing (litellm). Install chameleon-eval[providers].", output)

    def test_provider_choices_are_unique(self):
        import re
        for command in ("init", "distort", "settings", "connect"):
            with self.subTest(command=command):
                output = self.ok(command, "--help")
                for choices in re.findall(r"\{([^{}]+)\}", output):
                    values = choices.replace("\n", "").replace(" ", "").split(",")
                    self.assertEqual(len(values), len(set(values)), values)

    def test_invalid_failure_count_is_rejected_before_inference(self):
        self.create()
        self.generate()
        self.approve()
        with patch("chameleon.evaluation.direct.create_target_adapter") as target:
            code, _, errors = self.invoke("evaluate", "-p", "run", "--failures", "-1")
        self.assertEqual(code, 1)
        self.assertIn("--failures must be zero", errors)
        target.assert_not_called()

    def test_missing_projects_and_reports_return_clean_errors(self):
        for command in ("status", "settings", "review", "report", "connect", "validate", "doctor", "distort", "evaluate", "analyze", "workflow", "delete", "edit", "config", "runs", "estimate"):
            with self.subTest(command=command):
                code, output, errors = self.invoke(command, "-p", "absent")
                self.assertEqual(code, 1)
                self.assertNotIn("Traceback", output + errors)
        self.create()
        code, _, errors = self.invoke("report", "-p", "run")
        self.assertEqual(code, 1)
        self.assertIn("Could not show report", errors)

    def test_invalid_settings_leave_configuration_unchanged(self):
        project = self.create()
        config = project.project_dir / "config.yaml"
        original = config.read_bytes()
        for options in (("--parameters", "[]"), ("--transport", "not-json"), ("--mu", "nan"),
                        ("--distortions-per-question", "0"), ("--target-base-url", "http://user:secret@localhost/v1")):
            with self.subTest(options=options):
                code, _, errors = self.invoke("settings", "-p", "run", *options)
                self.assertEqual(code, 1, errors)
                self.assertEqual(config.read_bytes(), original)
                self.assertNotIn("user:secret", errors)

    def test_cancelled_interactive_actions_preserve_project(self):
        project = self.create()
        original = (project.project_dir / "config.yaml").read_bytes()
        for command, answers in (("delete", ["no"]), ("delete", ["yes", "wrong-name"]),
                                 ("edit", ["q"]), ("distort", ["n"])):
            with self.subTest(command=command, answers=answers), patch("builtins.input", side_effect=answers):
                self.ok(command, "-p", "run")
            self.assertEqual((project.project_dir / "config.yaml").read_bytes(), original)
        self.ok("delete", "-p", "run", "--force")
        self.assertFalse(project.project_dir.exists())
        with patch("builtins.input", return_value="q"):
            code, output, _ = self.invoke("init")
        self.assertEqual(code, 1)
        self.assertIn("cancelled", output)

    def test_project_path_traversal_and_external_symlinks_are_rejected(self):
        self.projects.mkdir()
        outside = self.root / "outside"
        outside.mkdir()
        sentinel = outside / "keep.txt"
        sentinel.write_text("must remain", encoding="utf-8")
        for name in ("../outside", str(outside), "..", "."):
            with self.subTest(name=name):
                code, _, errors = self.invoke("delete", "-p", name, "--force")
                self.assertEqual(code, 1)
                self.assertIn("Invalid command options", errors)
                self.assertEqual(sentinel.read_text(encoding="utf-8"), "must remain")
        link = self.projects / "external"
        try:
            link.symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError):
            return  # Windows runners may disallow symlink creation without privilege.
        for command in ("delete", "status", "evaluate", "distort", "settings"):
            with self.subTest(command=command):
                code, _, errors = self.invoke(command, "-p", "external", *(('--force',) if command == 'delete' else ()))
                self.assertEqual(code, 1)
                self.assertIn("inside --projects-dir", errors)
                self.assertTrue(sentinel.is_file())

    def test_ui_rejects_invalid_port_without_launching(self):
        for port in ("0", "65536", "-1"):
            with self.subTest(port=port):
                code, _, errors = self.invoke("ui", "--port", port)
                self.assertEqual(code, 1)
                self.assertIn("between 1 and 65535", errors)

    def test_defaults_plan_ten_trials_at_ten_nonzero_levels(self):
        source = pd.read_csv(self.source, keep_default_na=False)
        hundred = pd.concat([source] * 100, ignore_index=True)
        hundred["question_id"] = [str(index) for index in range(100)]
        hundred.to_csv(self.source, index=False)
        output = self.ok("init", "--name", "defaults", "--data", str(self.source), "--model", "local-model",
                         "--provider", "local", "--base-url", "http://localhost:1234/v1", "--yes")
        settings = json.loads(self.ok("settings", "-p", "defaults", "--json"))
        self.assertEqual(settings["levels"], [index / 10 for index in range(11)])
        self.assertEqual(settings["variants"], 10)
        self.assertEqual(settings["plan"], {
            "question_count": 100, "nonzero_mu_count": 10, "variants_per_mu": 10,
            "baseline_requests": 100, "distorted_requests": 10000, "target_requests": 10100,
        })
        self.assertIn("Planned evaluation rows 10,100", output)
        self.assertEqual(settings["scoring"], {"aggregation": "trial_median", "weighting": "uniform", "answer_policy": "choice"})

    def test_large_mu_grid_and_positive_n_are_not_artificially_capped(self):
        self.create()
        settings = json.loads(self.ok("settings", "-p", "run", "--mu", "0.0005-1:0.0005", "-N", "123", "--json"))
        self.assertEqual(len(settings["levels"]), 2001)
        self.assertEqual(settings["levels"][0], 0)
        self.assertEqual(settings["levels"][-1], 1)
        self.assertEqual(settings["variants"], 123)
        self.assertEqual(settings["plan"]["target_requests"], 246001)
        selected = json.loads(self.ok("settings", "-p", "run", "--mu", "0.125,0.875", "--n", "101", "--json"))
        self.assertEqual(selected["levels"], [0, .125, .875])
        self.assertEqual(selected["variants"], 101)

    def test_settings_and_status_remain_usable_while_repairing_source_data(self):
        project = self.create()
        (project.original_data_dir / "questions.json").write_text('{"schema_version":"invalid","questions":[]}', encoding="utf-8")
        settings = json.loads(self.ok("settings", "-p", "run", "--variants", "20", "--json"))
        self.assertEqual(settings["variants"], 20)
        self.assertEqual(settings["plan"]["status"], "unavailable")
        status = json.loads(self.ok("status", "-p", "run", "--json"))
        self.assertEqual(status["plan"]["status"], "unavailable")
        code, _, _ = self.invoke("validate", "-p", "run")
        self.assertEqual(code, 1)

    def test_random_mu_grid_is_seeded_persisted_and_reused(self):
        for name in ("first", "second"):
            self.ok("init", "--name", name, "--data", str(self.source), "--model", "local-model",
                    "--provider", "local", "--base-url", "http://localhost:1234/v1", "--yes",
                    "--mu", "random:1001", "--mu-seed", "7", "--variants", "2")
        first = json.loads(self.ok("settings", "-p", "first", "--json"))
        second = json.loads(self.ok("settings", "-p", "second", "--json"))
        self.assertEqual(first["levels"], second["levels"])
        self.assertEqual(len(first["levels"]), 1002)
        self.assertEqual(first["levels"][0], 0)
        self.assertEqual(first["mu_generation"], {"method": "random", "count": 1001, "seed": 7})
        changed = json.loads(self.ok("settings", "-p", "first", "--target-model", "different-target", "--json"))
        self.assertEqual(changed["levels"], first["levels"])
        self.assertEqual(changed["mu_generation"], first["mu_generation"])
        updated = json.loads(self.ok("settings", "-p", "first", "--mu", "random:1200", "--mu-seed", "13", "--json"))
        self.assertEqual(len(updated["levels"]), 1201)
        self.assertEqual(updated["mu_generation"]["seed"], 13)
        self.assertEqual(self.kernel.get_settings(self.kernel.load_project("first"))["levels"], updated["levels"])
        ranged = json.loads(self.ok("settings", "-p", "first", "--mu", "0.2-1:0.2", "--json"))
        self.assertEqual(ranged["mu_generation"], {"method": "range", "spec": "0.2-1:0.2"})
        explicit = json.loads(self.ok("settings", "-p", "first", "--mu", "0.2,0.8", "--json"))
        self.assertEqual(explicit["mu_generation"], {"method": "explicit"})

    def test_target_reruns_and_scoring_changes_reuse_exact_approved_variants(self):
        project = self.create()
        self.generate()
        self.approve()
        variants = project.distorted_data_dir / "distortions_complete.csv"
        original = variants.read_bytes()
        saved_grid = self.kernel.get_settings(project)["levels"]
        models = []

        def adapter(model, **kwargs):
            models.append(model)
            return TargetAdapter({"provider": "openai-compatible", "adapter": "test-fixture", "generation_settings": "test fixture"},
                                 answer_fn=lambda question, choices: "B")

        for model in ("first-target", "second-target"):
            with patch("chameleon.distortion.generator.create_target_adapter", side_effect=AssertionError("Evaluation must not regenerate variants")), \
                 patch("chameleon.evaluation.direct.create_target_adapter", side_effect=adapter):
                self.ok("evaluate", "-p", "run", "--model", model)
            self.assertEqual(variants.read_bytes(), original)
            self.assertEqual(self.kernel.get_settings(self.kernel.load_project("run"))["levels"], saved_grid)
        self.assertEqual(models, ["first-target", "second-target"])
        settings = json.loads(self.ok("settings", "-p", "run", "--aggregation", "mean",
                                      "--mu-weighting", "severity", "--answer-format", "strict", "--json"))
        self.assertEqual(settings["scoring"], {"aggregation": "mean", "weighting": "severity", "answer_policy": "strict"})
        self.assertEqual(variants.read_bytes(), original)
        self.assertEqual(settings["levels"], saved_grid)
        (code, _, errors), _ = self.evaluate()
        self.assertEqual(code, 0, errors)


if __name__ == "__main__":
    unittest.main()
