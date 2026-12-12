"""Portable per-run CSV and human-readable report contracts."""

import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from chameleon.benchmark import write_benchmark_report
from chameleon.kernel import BenchmarkKernel
from tests.test_scoring_v2 import results


class ReportLayoutTests(unittest.TestCase):
    def test_resuming_invalidates_only_the_generated_pdf(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            partial = results()
            partial.loc[1, "evaluation_status"] = "request_failed"
            paths = write_benchmark_report(partial, root)
            previous = paths["final_report"].parent / "REPORT.pdf"
            previous.write_bytes(b"old provisional PDF")
            notes = previous.with_name("notes.pdf")
            notes.write_bytes(b"user notes")
            write_benchmark_report(results(), root)
            self.assertFalse(previous.exists())
            self.assertEqual(notes.read_bytes(), b"user notes")
            self.assertIsNotNone(json.loads(paths["final_score"].read_text())["chameleon_score"])

    def test_linked_report_destination_cannot_overwrite_another_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outside = root / "protected"
            outside.mkdir()
            protected = outside / "REPORT.md"
            protected.write_text("original")
            run = root / "run"
            run.mkdir()
            final = run / "final_report"
            final.mkdir()
            os.link(protected, final / "REPORT.md")
            with self.assertRaisesRegex(ValueError, "hard links"):
                write_benchmark_report(results(), run)
            self.assertEqual(protected.read_text(), "original")
            (final / "REPORT.md").unlink()
            final.rmdir()
            try:
                final.symlink_to(outside, target_is_directory=True)
            except OSError as exc:
                self.skipTest(f"Directory symlinks unavailable: {exc}")
            with self.assertRaisesRegex(ValueError, "symbolic"):
                write_benchmark_report(results(), run)
            self.assertEqual(protected.read_text(), "original")
            self.assertFalse((run / "results.csv").exists())

    def test_binary_rows_preserve_coordinates_and_missing_requests(self):
        data = results()
        data.loc[1, "evaluation_status"] = "request_failed"
        data.loc[1, "evaluation_error"] = "quota_exhausted"
        with tempfile.TemporaryDirectory() as directory:
            run_directory = Path(directory) / "run"
            paths = write_benchmark_report(data, run_directory)
            with paths["results"].open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 12)
            self.assertEqual({row["is_correct"] for row in rows}, {"0", "1", ""})
            self.assertEqual(rows[1]["is_correct"], "")
            self.assertEqual(rows[1]["evaluation_error"], "quota_exhausted")
            self.assertEqual(len({(row["mu"], row["question_id"], row["distortion_id"]) for row in rows}), 12)
            for row in rows:
                self.assertEqual(row["mu"], row["miu"])
                self.assertEqual(row["expected_answer"], row["answer"])
                self.assertEqual(row["model_answer"], row["target_model_answer"])
                self.assertTrue(row["trial_index"])
            with paths["failures"].open(newline="") as handle:
                failures = list(csv.DictReader(handle))
            self.assertEqual({row["is_correct"] for row in failures}, {"0", ""})
            missing = next(row for row in failures if row["is_correct"] == "")
            self.assertEqual(missing["evaluation_status"], "request_failed")
            self.assertIsNone(json.loads(paths["final_score"].read_text())["chameleon_score"])
            self.assertEqual(paths["score"].read_bytes(), paths["final_score"].read_bytes())
            self.assertEqual(paths["final_report"].parent.name, "final_report")
            project = SimpleNamespace(results_dir=Path(directory))
            self.assertEqual(BenchmarkKernel(directory).latest_report(project), run_directory)
            text = paths["final_report"].read_text()
            self.assertIn("[results.csv](../results.csv)", text)
            self.assertIn("Accuracy by distortion", text)
            self.assertIn("How the score works", text)
            self.assertIn("blank for unanswered", text)

    def test_literal_reference_answers_survive_csv_and_report(self):
        data = results().iloc[:4].copy()
        data["question_type"] = "reference_answer"
        data["options_json"] = "{}"
        data["answer"] = "001"
        data["target_model_answer"] = ["001", "001", "1", "001"]
        data["raw_model_answer"] = data["target_model_answer"]
        data["is_correct"] = [True, True, False, True]
        data["answer_format_valid"] = pd.NA
        with tempfile.TemporaryDirectory() as directory:
            paths = write_benchmark_report(data, Path(directory))
            with paths["results"].open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["expected_answer"] for row in rows], ["001"] * 4)
            self.assertEqual([row["is_correct"] for row in rows], ["1", "1", "0", "1"])
            self.assertIn("NFC", paths["final_report"].read_text())


if __name__ == "__main__":
    unittest.main()
