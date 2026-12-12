"""Deterministic scale checks. Only the release workflow sends real requests."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from statistics import mean, median
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from chameleon.benchmark import summarize_results
from chameleon.cli.commands import main
from chameleon.models.providers import TargetAdapter
from scripts import release_scale
from tests.test_scoring_v2 import results


class DefaultGridTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("CHAMELEON_RECOVERY_STRESS") == "1", "Opt-in disk-intensive recovery exercise")
    def test_recover_10100_responses(self):
        """Exercise the full journal and exports with no endpoint or credentials."""
        from collections import Counter
        import pandas as pd
        from chameleon.core.datasets import load_project_questions
        from chameleon.distortion.generator import _new_rows
        from chameleon.kernel import BenchmarkKernel
        from chameleon.pdf_report import render_pdf
        from chameleon.runs import RunInterrupted
        from chameleon.verification import verify_run

        with tempfile.TemporaryDirectory() as temp:
            kernel = BenchmarkKernel(temp)
            fixture = release_scale.QUESTION
            questions = pd.DataFrame([
                {"question_id": str(i), "subject": "Recovery fixture",
                 "question": f"Problem {i}. " + fixture["question_text"],
                 "answer_options": json.dumps(fixture["answer_options"]), "correct_answer": fixture["correct_answer"]}
                for i in range(1, 101)
            ])
            project = kernel.create_project(questions, "scale", "controlled-test", provider="python")
            data = _new_rows(load_project_questions(project), release_scale.LEVELS, 10)
            stems = release_scale.reviewed_stems()
            data["distorted_question"] = [
                f"Problem {row.question_id}. " + stems[row.miu, row.trial_index] for row in data.itertuples()
            ]
            kernel.save_variants(project, data)
            kernel.review_variants(project, reviewer="Synthetic test", reason="Fixed arithmetic with indexed prompts")
            calls = Counter()

            def answer(question, choices):
                calls[question] += 1
                return "C" if int(question.partition(".")[0].split()[-1]) <= 65 else "A"

            def interrupt(event):
                if event["event"] == "row_completed" and len(calls) == 2500:
                    raise KeyboardInterrupt

            with self.assertRaises(RunInterrupted) as interrupted:
                kernel.evaluate(project, answer_fn=answer, event_callback=interrupt)
            saved = interrupted.exception
            partial = verify_run(saved.reports["score"].parent)
            self.assertTrue(partial["ok"], partial)
            self.assertEqual(partial["completed"], 2500)
            self.assertIsNone(partial["score"])
            recovered = BenchmarkKernel(temp)
            paths = recovered.evaluate(recovered.load_project("scale"), answer_fn=answer, resume_run_id=saved.run_id)
            directory = paths["score"].parent
            self.assertEqual(calls, Counter(data["distorted_question"]))
            self.assertEqual(len(calls), 10100)
            final = verify_run(directory)
            self.assertTrue(final["ok"], final)
            self.assertEqual(final["completed"], 10100)
            self.assertAlmostEqual(final["score"], 65.0)
            pdf = directory / "final_report" / "REPORT.pdf"
            pdf.write_bytes(render_pdf(directory))
            release_scale.verify_report_exports(pdf.with_suffix(".md"), pdf, json.loads(paths["score"].read_text(encoding="utf-8")))

    def test_changed_wording_cannot_inherit_review(self):
        changed = release_scale.REWRITES.replace("added to", "subtracted from", 1)
        with patch.object(release_scale, "REWRITES", changed):
            with self.assertRaisesRegex(ValueError, "Review"):
                release_scale.reviewed_stems()

    def test_default_cli_run_with_simulated_target_and_real_exports(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            received = []

            def cli(*args):
                output = StringIO()
                with redirect_stdout(output), redirect_stderr(output):
                    code = main(["--projects-dir", str(directory / "projects"), *map(str, args)])
                self.assertEqual(code, 0, output.getvalue())

            def answer(stem, choices):
                self.assertEqual(choices, release_scale.QUESTION["answer_options"])
                received.append(stem)
                return "C" if len(received) % 2 else "A"

            def telemetry():
                return {"usage": {"input_tokens": 10, "output_tokens": 1, "total_tokens": 11},
                        "usage_source": "provider_response", "response_id": f"fixture-{len(received)}"}

            metadata = {"provider": "openai-compatible", "adapter": "offline test fixture"}
            adapter = TargetAdapter(metadata, answer_fn=answer, telemetry_fn=telemetry)
            with patch("chameleon.evaluation.direct.create_target_adapter", return_value=adapter):
                checked = release_scale._exercise(directory, cli)
            self.assertEqual(len(received), 101)
            self.assertCountEqual(received, release_scale.reviewed_stems().values())
            self.assertEqual(checked["usage"]["total_tokens"], 101 * 11)
            self.assertEqual(checked["correct"], 51)
            self.assertAlmostEqual(checked["recomputed_score"], 100 * (1 + 10 * 0.5) / 11)
            self.assertGreater(checked["cli_exports"]["pdf_pages"], 0)
            # Retain the aggregate counts, but repeat a provider ID. Such a
            # journal must fail the release check even if its score is correct.
            report = next((directory / "projects").rglob("events.jsonl")).parent
            events = [json.loads(line) for line in (report / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            completed = [e for e in events if e["event"] == "row_completed"]
            completed[-1]["telemetry"]["response_id"] = completed[0]["telemetry"]["response_id"]
            with self.assertRaises(AssertionError):
                release_scale._check_results(report, events)

    def test_synthetic_100_questions_10100_rows_scoring_only(self):
        # A skewed trial profile forces the median to differ from the mean.
        # Each column has an independently known number of correct responses.
        correct_at_baseline = 91
        trial_losses = (0, 1, 2, 3, 4, 9, 12, 13, 22, 30)
        expected = [correct_at_baseline / 100]
        matrices = {}
        for step in range(1, 11):
            counts = [100 - 4 * step - loss for loss in trial_losses]
            expected.append(median(counts) / 100)
            matrices[step / 10] = np.arange(100)[:, None] < np.array(counts)
        frame = results(baseline=np.arange(100) < correct_at_baseline, matrices=matrices)
        self.assertEqual(len(frame), 10_100)
        score = summarize_results(frame, bootstrap_samples=100)
        self.assertEqual(score["coverage"], {"completed": 10_100, "expected": 10_100, "fraction": 1.0})
        self.assertEqual(score["sample_plan"]["baseline_requests"], 100)
        self.assertEqual([v["trial_count"] for v in score["accuracy_by_miu"]], [1] + [10] * 10)
        for row, accuracy in zip(score["accuracy_by_miu"], expected):
            self.assertAlmostEqual(row["accuracy"], accuracy)
            self.assertAlmostEqual(row["weighted_contribution"], 100 * accuracy / 11)
        self.assertAlmostEqual(score["chameleon_score"], 100 * mean(expected))
