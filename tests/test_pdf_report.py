"""Independent reading, pagination, and safe export of direct benchmark PDFs."""

import csv
import importlib.util
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from chameleon.benchmark import write_benchmark_report
from chameleon.evaluation.direct import evaluate_dataframe
from chameleon.pdf_report import _evidence, check_pdf_support, render_pdf
from tests.test_reference_answers import reference_rows
from tests.test_scoring_v2 import results


class PdfInstallationTests(unittest.TestCase):
    def test_missing_dependency_has_actionable_preflight_error(self):
        with patch.dict(sys.modules, {"reportlab.pdfbase": None}):
            with self.assertRaisesRegex(ImportError, r"chameleon-eval\[pdf\]"):
                check_pdf_support()


@unittest.skipUnless(importlib.util.find_spec("reportlab") and importlib.util.find_spec("pypdf"),
                     "PDF rendering and inspection are installed with the dev extra")
class PdfReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "run"

    def pages(self, data):
        from pypdf import PdfReader

        self.assertTrue(data.startswith(b"%PDF-"))
        document = PdfReader(BytesIO(data))
        self.assertFalse(document.is_encrypted)
        return [page.extract_text() for page in document.pages]

    def test_real_scored_run_is_searchable_and_identical_for_both_folders(self):
        paths = write_benchmark_report(results(), self.root)
        summary = json.loads(paths["score"].read_text(encoding="utf-8"))
        with patch("socket.socket.connect", side_effect=AssertionError("Offline export")):
            data = render_pdf(self.root)
            self.assertEqual(data, render_pdf(self.root / "final_report"))
        text = " ".join(" ".join(self.pages(data)).split())
        self.assertIn(f"{summary['chameleon_score']:.2f} / 100", text)
        self.assertIn("Accuracy by distortion", text)
        self.assertIn("How the score works", text)
        self.assertIn("Failure evidence", text)
        self.assertIn("μ = 0.5", text)
        self.assertIn("Expected: A", text)
        self.assertIn("Model: B", text)
        self.assertIn("Provider-reported cost: unavailable", text)
        self.assertFalse((self.root / "final_report" / "REPORT.pdf").exists())

    def test_incomplete_run_is_never_shown_as_zero_score(self):
        table = results()
        table.loc[1, "evaluation_status"] = "request_failed"
        write_benchmark_report(table, self.root)
        text = " ".join(" ".join(self.pages(render_pdf(self.root))).split())
        self.assertIn("Withheld", text)
        self.assertIn("11 / 12", text)
        self.assertIn("Unanswered: 1", text)
        self.assertNotIn("0.00 / 100", text)

    def test_oversize_csv_field_keeps_four_failures_and_only_clips_for_display(self):
        table = results()
        long_answer = 'Long response, "quoted"\n' + 'x' * 150_000 + "END_OF_RAW_OUTPUT"
        failed = table.index[~table.is_correct]
        table.loc[failed[1], "raw_model_answer"] = long_answer
        table.loc[failed[2], "raw_model_answer"] = "001"
        table.loc[failed[3], "raw_model_answer"] = "NA"
        write_benchmark_report(table, self.root)
        original_limit = csv.field_size_limit()
        _, examples = _evidence(self.root)
        self.assertEqual(len(examples), 4)
        self.assertEqual([row["raw_model_answer"] for row in examples[1:]], [long_answer, "001", "NA"])
        text = " ".join(" ".join(self.pages(render_pdf(self.root))).split())
        self.assertIn("Showing 4 of 6 failures", text)
        self.assertIn('Long response, "quoted"', text)
        self.assertIn("Raw response: NA", text)
        self.assertNotIn("END_OF_RAW_OUTPUT", text)
        self.assertEqual(csv.field_size_limit(), original_limit)

    def test_literal_references_and_untrusted_markup_are_text_not_resources(self):
        replies = iter(["001", '<img src="https://invalid.test/a"/>'])
        data = evaluate_dataframe(reference_rows("001"), "Café & μ", answer_fn=lambda *_: next(replies))
        write_benchmark_report(data, self.root)
        with patch("socket.socket.connect", side_effect=AssertionError("Remote resource loaded")):
            text = " ".join(" ".join(self.pages(render_pdf(self.root))).split())
        self.assertIn("Café & μ", text)
        self.assertIn("Expected: 001", text)
        self.assertIn('<img src="https://invalid.test/a"/>', text)
        self.assertIn("Reference answers", text)
        # This fixture predates configurable weights. The legacy rule gives
        # its only correct response (baseline) a weight of 1 / (1 + exp(2)).
        self.assertIn("Weighting: severity", text)
        self.assertIn("11.92 / 100", text)

    def test_scope_and_fingerprints_stay_on_one_page(self):
        import pandas as pd

        fixture = Path(__file__).parents[1] / "docs" / "example-results.csv"
        rows = pd.read_csv(fixture, dtype=str, keep_default_na=False)
        write_benchmark_report(rows, self.root)
        pages = self.pages(render_pdf(self.root))
        self.assertTrue(all(label in pages[-1] for label in
                            ("Scope and reproducibility", "Dataset SHA-256", "Experiment SHA-256")))

    def test_long_grid_repeats_column_headers_and_retains_last_level(self):
        paths = write_benchmark_report(results(), self.root)
        summary = json.loads(paths["score"].read_text(encoding="utf-8"))
        # Stress report layout without running a large, redundant bootstrap.
        summary["accuracy_by_miu"] = [dict(summary["accuracy_by_miu"][1], miu=i / 1000) for i in range(92)]
        paths["score"].write_text(json.dumps(summary), encoding="utf-8")
        pages = self.pages(render_pdf(self.root))
        self.assertGreaterEqual(sum("Selected" in p and "Points" in p for p in pages), 3)
        self.assertTrue(all("CHAMELEON" in p and f"Page {i}" in p for i, p in enumerate(pages, 1)))
        self.assertIn("0.091", " ".join(pages))

    def test_hardlinked_input_cannot_be_used_as_public_evidence(self):
        paths = write_benchmark_report(results(), self.root)
        for name in ("score", "failures"):
            with self.subTest(name=name):
                outside = self.root.parent / name
                os.link(paths[name], outside)
                with self.assertRaisesRegex(ValueError, "hard links"):
                    render_pdf(self.root)
                outside.unlink()
