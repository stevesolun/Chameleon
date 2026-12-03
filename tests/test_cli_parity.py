"""UI-independent CLI coverage for the shared settings/review/report lifecycle."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from chameleon.cli.commands import main
from chameleon.cli.reporting import render_report
from chameleon.cli.validators import ValidationError, validate_miu_values
from chameleon.kernel import BenchmarkKernel
from chameleon.models.providers import TargetAdapter


class CliParityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.projects = self.root / "projects"
        self.source = self.root / "questions.csv"
        with self.source.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["question_id", "question", "answer_options", "correct_answer"])
            writer.writerow(["001", "What is two plus two?", '{"A":"3","B":"4"}', "B"])

    def invoke(self, *args):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            result = main([*args, "--projects-dir", str(self.projects)])
        return result, output.getvalue(), errors.getvalue()

    def create(self, levels="0,1"):
        result = self.invoke("init", "--name", "run", "--model", "local-model", "--provider", "openai-compatible", "--base-url", "http://localhost:1234/v1", "--data", str(self.source), "--mu", levels, "--variants", "1", "--yes")
        self.assertEqual(result[0], 0, result)
        kernel = BenchmarkKernel(self.projects)
        return kernel, kernel.load_project("run")

    def variants(self, kernel, project):
        frame = pd.DataFrame([
            {"question_id": "001", "question_text": "What is two plus two?", "distorted_question": question,
             "options_json": '{"A":"3","B":"4"}', "answer": "B", "miu": level,
             "distortion_id": f"001__{level}__0"}
            for level, question in [(0.0, "What is two plus two?"), (1.0, "Which number is the sum of two and two?")]
        ])
        return kernel.save_variants(project, frame)

    def test_mu_precision_and_bounded_ranges(self):
        self.assertEqual(validate_miu_values("0,0.125,0.333,1"), [0, 0.125, 0.333, 1])
        self.assertEqual(validate_miu_values("0-0.02:0.005"), [0, .005, .01, .015, .02])
        for value in ("nan", "inf", "0-1:0", "0-1:1e-20", "-0.1", "1.1"):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                validate_miu_values(value)

    def test_settings_machine_output_and_same_target_generator(self):
        self.create("0,0.125,1")
        code, output, errors = self.invoke("settings", "-p", "run", "--json")
        self.assertEqual(code, 0, errors)
        data = json.loads(output)
        self.assertEqual(data["levels"], [0, .125, 1])
        self.assertEqual(data["generator"], data["target"])
        code, output, errors = self.invoke("settings", "-p", "run", "--mu", "0,0.375,1", "--seed", "23", "--json")
        self.assertEqual(code, 0, errors)
        self.assertEqual(json.loads(output)["levels"], [0, .375, 1])

    def test_generator_endpoint_override_does_not_borrow_target_key(self):
        code, _, errors = self.invoke("init", "--name", "run", "--model", "model", "--provider", "openai",
            "--data", str(self.source), "--yes", "--generator-base-url", "http://localhost:1234/v1")
        self.assertEqual(code, 0, errors)
        code, output, errors = self.invoke("settings", "-p", "run", "--json")
        self.assertEqual(code, 0, errors)
        settings = json.loads(output)
        self.assertEqual(settings["generator"]["provider"], "openai-compatible")
        self.assertIsNone(settings["generator"]["api_key_env"])
        self.assertEqual(settings["target"]["api_key_env"], "OPENAI_API_KEY")

    def test_interactive_setup_uses_shared_kernel(self):
        answers = iter(["run", "text", str(self.source), "openai-compatible", "local-model", "http://localhost:1234/v1", "0,0.125,1", "2", "y"])
        with patch("builtins.input", side_effect=lambda prompt: next(answers)):
            code, _, errors = self.invoke("init")
        self.assertEqual(code, 0, errors)
        settings = BenchmarkKernel(self.projects).get_settings(BenchmarkKernel(self.projects).load_project("run"))
        self.assertEqual(settings["levels"], [0, .125, 1])
        self.assertEqual(settings["variants"], 2)
        self.assertEqual(settings["generator"], settings["target"])

    def test_status_config_and_edit_use_shared_safe_settings(self):
        kernel, project = self.create()
        project.update_user_config({"distortion": {"engine": {"api_key": "must-never-print"}}})
        code, output, errors = self.invoke("status", "-p", "run", "--json")
        self.assertEqual(code, 0, errors)
        self.assertNotIn("must-never-print", output)
        status = json.loads(output)
        self.assertEqual(status["settings"]["levels"], [0, 1])
        self.assertIsNone(status["latest_report"])
        answers = iter(["levels", "0,0.125,1", "y"])
        with patch("builtins.input", side_effect=lambda prompt: next(answers)):
            code, _, errors = self.invoke("edit", "-p", "run")
        self.assertEqual(code, 0, errors)
        code, output, errors = self.invoke("config", "-p", "run", "--show")
        self.assertEqual(code, 0, errors)
        self.assertEqual(json.loads(output)["levels"], [0, .125, 1])

    def test_explicit_review_then_evaluate_and_terminal_report(self):
        kernel, project = self.create()
        self.variants(kernel, project)
        with patch("chameleon.evaluation.direct.create_target_adapter") as target:
            code, output, errors = self.invoke("evaluate", "-p", "run")
            self.assertEqual(code, 1)
            self.assertIn("Approve every variant", errors)
            target.assert_not_called()
        code, output, errors = self.invoke("review", "-p", "run", "--approve", "--all", "--reviewer", "Tester", "--reason", "The same arithmetic task and choices are preserved.", "--json")
        self.assertEqual(code, 0, errors)
        reviewed = json.loads(output)
        self.assertEqual([row["semantic_review"] for row in reviewed], ["baseline", "approved"])
        adapter = TargetAdapter({"provider": "openai-compatible", "adapter": "test", "generation_settings": "test fixture"}, answer_fn=lambda question, choices: "B" if question.startswith("What") else "A")
        with patch("chameleon.evaluation.direct.create_target_adapter", return_value=adapter):
            code, output, errors = self.invoke("evaluate", "-p", "run")
        self.assertEqual(code, 0, errors)
        self.assertIn("CHAMELEON BENCHMARK REPORT", output)
        self.assertIn("95% confidence interval", output)
        self.assertIn("Original: What is two plus two?", output)
        self.assertIn("Received: A", output)
        code, output, errors = self.invoke("report", "-p", "run", "--json")
        self.assertEqual(code, 0, errors)
        report = json.loads(output)
        self.assertEqual(report["summary"]["status"], "complete")
        self.assertEqual(len(report["failures"]), 1)
        code, output, errors = self.invoke("analyze", "-p", "run")
        self.assertEqual(code, 0, errors)
        self.assertIn("CHAMELEON BENCHMARK REPORT", output)

    def test_review_requires_explicit_selection(self):
        kernel, project = self.create()
        self.variants(kernel, project)
        code, _, errors = self.invoke("review", "-p", "run", "--approve", "--reviewer", "Tester", "--reason", "Checked")
        self.assertEqual(code, 1)
        self.assertIn("explicitly --all", errors)

    def test_changed_grid_needs_explicit_reset_and_archives_variants(self):
        kernel, project = self.create()
        self.variants(kernel, project)
        code, _, errors = self.invoke("settings", "-p", "run", "--mu", "0,0.5,1")
        self.assertEqual(code, 1)
        self.assertIn("--reset-variants", errors)
        code, _, errors = self.invoke("settings", "-p", "run", "--mu", "0,0.5,1", "--reset-variants")
        self.assertEqual(code, 0, errors)
        self.assertFalse((project.distorted_data_dir / "distortions_complete.csv").exists())
        self.assertEqual(len(list((project.project_dir / "variant_history").rglob("distortions_complete.csv"))), 1)

    def test_invalid_settings_print_clean_error(self):
        self.create()
        code, _, errors = self.invoke("settings", "-p", "run", "--mu", "nan")
        self.assertEqual(code, 1)
        self.assertIn("finite", errors)

    def test_terminal_output_removes_control_sequences(self):
        directory = self.root / "report"
        directory.mkdir()
        (directory / "score.json").write_text(json.dumps({"model": "unsafe\x1b[2J", "chameleon_score": 50, "warnings": ["\x1b]0;title\x07"]}))
        rendered = render_report(directory)
        self.assertNotIn("\x1b", rendered)
        self.assertNotIn("\x07", rendered)

    def test_incomplete_report_prints_coverage_and_errors_without_a_score(self):
        directory = self.root / "incomplete"
        directory.mkdir()
        (directory / "score.json").write_text(json.dumps({
            "model": "target", "status": "incomplete", "chameleon_score": None,
            "coverage": {"completed": 1, "expected": 2},
            "score_by_subject": [{"subject": "Math", "chameleon_score": None, "question_count": 1}],
        }))
        (directory / "failures.csv").write_text("question_id,miu,failure_type,evaluation_error\n001,1,request_failed_or_missing,TimeoutError\n")
        rendered = render_report(directory)
        self.assertIn("Score withheld", rendered)
        self.assertIn("Response coverage: 1 / 2", rendered)
        self.assertIn("Math: unavailable", rendered)
        self.assertIn("Error: TimeoutError", rendered)

    def test_media_cli_import_distort_review_evaluate_and_report(self):
        from PIL import Image
        import numpy as np
        from chameleon.models.multimodal import create_multimodal_adapter as real_adapter

        image = self.root / "picture.png"
        pixels = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
        Image.fromarray(pixels).save(image)
        audio = self.root / "sound.wav"
        with wave.open(str(audio), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(8000)
            stream.writeframes((np.sin(np.arange(800) / 10) * 1000).astype("<i2").tobytes())
        series = self.root / "series.csv"
        series.write_text("time,value\n0,1\n1,4\n2,2\n", encoding="utf-8")
        for modality, asset in (("image", image), ("audio", audio), ("time_series", series), ("sensor", series)):
            with self.subTest(modality=modality):
                manifest = self.root / (modality + "-questions.csv")
                with manifest.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["question_id", "question", "answer_options", "correct_answer", "asset_path", "invariants"])
                    writer.writerow(["001", "Does the signal contain the target pattern?", '{"A":"No","B":"Yes"}', "B", asset.name, "The answer about the target pattern must remain unchanged."])
                code, _, errors = self.invoke("init", "--name", modality, "--modality", modality,
                    "--model", "local-model", "--provider", "openai-compatible", "--base-url", "http://localhost:1234/v1",
                    "--data", str(manifest), "--mu", "0,1", "--variants", "1", "--axis", "media", "--yes")
                self.assertEqual(code, 0, errors)
                code, _, errors = self.invoke("validate", "-p", modality)
                self.assertEqual(code, 0, errors)
                with patch("chameleon.models.providers.create_target_adapter", side_effect=AssertionError("Media-only generation must be offline")):
                    code, _, errors = self.invoke("distort", "-p", modality, "--yes")
                self.assertEqual(code, 0, errors)
                code, _, errors = self.invoke("review", "-p", modality, "--approve", "--all", "--reviewer", "Fixture tester", "--reason", "Reviewed this test fixture's invariant.")
                self.assertEqual(code, 0, errors)
                calls = []

                def answer(question, choices, assets):
                    calls.append((question, choices, assets))
                    return "B"

                def fixture_adapter(model, **kwargs):
                    return real_adapter(model, provider="python", modality=kwargs["modality"], answer_fn=answer)

                with patch("chameleon.models.multimodal.create_multimodal_adapter", side_effect=fixture_adapter):
                    code, output, errors = self.invoke("evaluate", "-p", modality)
                self.assertEqual(code, 0, errors)
                self.assertEqual(len(calls), 2)
                self.assertIn("Chameleon Score 100.00 / 100", output)
                self.assertIn("Modality: " + modality, output)
                code, output, errors = self.invoke("report", "-p", modality, "--json")
                self.assertEqual(code, 0, errors)
                self.assertEqual(json.loads(output)["summary"]["experimental_design"]["axis"], "media")


if __name__ == "__main__":
    unittest.main()
