"""CLI report exports, destination safety and recovery without repeat inference."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tests import test_cli_release as fixtures


class CliExportTests(unittest.TestCase):
    setUp = fixtures.CliReleaseTests.setUp
    invoke = fixtures.CliReleaseTests.invoke
    ok = fixtures.CliReleaseTests.ok
    create = fixtures.CliReleaseTests.create
    generate = fixtures.CliReleaseTests.generate
    approve = fixtures.CliReleaseTests.approve
    evaluate = fixtures.CliReleaseTests.evaluate

    def prepared(self):
        project = self.create()
        (code, _, errors), _ = self.generate()
        self.assertEqual(code, 0, errors)
        self.approve()
        return project

    def simulated_renderer(self):
        # Layout and actual PDF bytes have separate renderer and release tests.
        renderer = SimpleNamespace(check_pdf_support=Mock(), render_pdf=Mock(return_value=b"%PDF-fixture"))
        active = patch.dict(sys.modules, {"chameleon.pdf_report": renderer})
        active.start()
        self.addCleanup(active.stop)
        return renderer

    def test_evaluate_outputs_both_formats_and_report_exports_without_model_calls(self):
        project = self.prepared()
        renderer = self.simulated_renderer()
        (code, output, errors), answers = self.evaluate(extra=("--markdown", "--pdf", "--json"))
        self.assertEqual(code, 0, errors)
        self.assertEqual(answers.call_count, 3)
        result = json.loads(output)
        directory = self.kernel.latest_report(project)
        renderer.render_pdf.assert_called_once_with(directory)
        self.assertEqual(result["exports"], {
            "markdown": str(directory / "final_report" / "REPORT.md"),
            "pdf": str(directory / "final_report" / "REPORT.pdf"),
        })
        self.assertEqual(Path(result["exports"]["pdf"]).read_bytes(), b"%PDF-fixture")
        self.assertIn("](../results.csv)", Path(result["exports"]["markdown"]).read_text(encoding="utf-8"))
        copy = self.root / "exported reports" / "run.md"
        pdf = copy.with_suffix(".pdf")
        with patch("chameleon.evaluation.direct.create_target_adapter", side_effect=AssertionError("No inference")):
            text = self.ok("report", "-p", "run", "--run", directory.name, "--markdown", str(copy), "--pdf", str(pdf))
        self.assertEqual(copy.read_bytes(), (directory / "REPORT.md").read_bytes())
        self.assertEqual(pdf.read_bytes(), b"%PDF-fixture")
        self.assertIn(str(copy), text)
        self.assertIn(str(pdf), text)
        self.assertNotIn("exports", json.loads(self.ok("report", "-p", "run", "--json")))

    def test_invalid_output_or_missing_pdf_support_stops_before_inference(self):
        self.prepared()
        renderer = self.simulated_renderer()
        renderer.check_pdf_support.side_effect = ImportError("Install chameleon-eval[pdf]")
        existing = self.root / "notes.md"
        existing.write_text("keep", encoding="utf-8")
        for flags, message in ((("--markdown", str(existing)), "Refusing to overwrite"),
                               (("--pdf", str(self.source)), ".pdf filename"),
                               (("--pdf",), "chameleon-eval[pdf]"),
                               (("--mode", "batch", "--pdf"), "--mode direct")):
            with self.subTest(flags=flags):
                (code, _, errors), answer = self.evaluate(extra=flags)
                self.assertEqual(code, 1)
                self.assertIn(message, errors)
                answer.assert_not_called()
        self.assertEqual(existing.read_text(), "keep")
        renderer.render_pdf.assert_not_called()

    def test_render_failure_preserves_run_and_allows_offline_recovery(self):
        project = self.prepared()
        renderer = self.simulated_renderer()
        renderer.render_pdf.side_effect = RuntimeError("private-implementation-detail")
        (code, _, errors), answers = self.evaluate(extra=("--pdf",))
        self.assertEqual(code, 1)
        self.assertEqual(answers.call_count, 3)
        self.assertIn("chameleon report", errors)
        self.assertNotIn("private-implementation-detail", errors)
        directory = self.kernel.latest_report(project)
        self.assertIn(directory.name, errors)
        self.assertTrue((directory / "final_report" / "REPORT.md").is_file())
        self.assertFalse((directory / "final_report" / "REPORT.pdf").exists())
        renderer.render_pdf.side_effect = None
        recovered = json.loads(self.ok("report", "-p", "run", "--run", directory.name, "--pdf", "--json"))
        self.assertEqual(Path(recovered["exports"]["pdf"]).read_bytes(), b"%PDF-fixture")

    def test_pdf_of_an_incomplete_run_keeps_withheld_score_and_nonzero_status(self):
        self.prepared()
        self.simulated_renderer()
        (code, output, _), _ = self.evaluate("B", TimeoutError("unavailable"), extra=("--pdf", "--json"))
        self.assertEqual(code, 1)
        report = json.loads(output)
        self.assertIsNone(report["summary"]["chameleon_score"])
        self.assertEqual(report["summary"]["coverage"]["completed"], 1)
        self.assertTrue(Path(report["exports"]["pdf"]).is_file())

    def test_linked_pdf_destination_cannot_overwrite_source_data(self):
        project = self.prepared()
        self.simulated_renderer()
        (code, _, errors), _ = self.evaluate()
        self.assertEqual(code, 0, errors)
        directory = self.kernel.latest_report(project)
        original = self.source.read_bytes()
        try:
            (directory / "final_report" / "REPORT.pdf").symlink_to(self.source)
        except (OSError, NotImplementedError):
            self.skipTest("Symlink creation is unavailable")
        code, _, errors = self.invoke("report", "-p", "run", "--pdf")
        self.assertEqual(code, 1)
        self.assertIn("unlinked file", errors)
        self.assertEqual(self.source.read_bytes(), original)
