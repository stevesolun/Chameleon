"""Product-level response diagnostics, including incomplete and resumed requests."""

from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

from chameleon.benchmark import summarize_results, write_benchmark_report
from chameleon.cli.reporting import render_report
from chameleon.models.providers import TargetAdapter
from chameleon.pdf_report import render_pdf
from chameleon.runs import RunInterrupted
from chameleon.ui import _answer_filters, _show_run_answers
from chameleon.verification import verify_run
from tests import test_run_journal
from tests.test_scoring_v2 import results


class ResponseDiagnosticsTests(unittest.TestCase):
    def test_count_transitions_even_if_the_median_hides_them(self):
        frame = results()
        frame["finish_reason"] = "stop"
        frame.loc[1, "finish_reason"] = "length"  # Correct but output-limited.
        frame.loc[3, ["evaluation_status", "target_model_answer", "raw_model_answer",
                      "answer_format_valid", "finish_reason"]] = ["invalid_answer", "", "unclear", False, "max_tokens"]
        frame.loc[4, "finish_reason"] = "unknown"
        expected = {"finish_reason_reported": 11, "output_limited": 2, "invalid_output_limited": 1,
                    "by_mu": [{"miu": 0.5, "retained": 3, "lost": 3, "recovered": 1,
                               "both_incorrect": 2, "unpaired": 0}]}
        with tempfile.TemporaryDirectory() as temp:
            from pypdf import PdfReader

            paths = write_benchmark_report(frame.sample(frac=1, random_state=11), Path(temp))
            summary = json.loads(paths["score"].read_text(encoding="utf-8"))
            self.assertEqual(summary["response_diagnostics"], expected)
            self.assertAlmostEqual(summary["chameleon_score"], 200 / 3)
            table = pd.read_csv(paths["results"], keep_default_na=False)
            filters = _answer_filters(table)
            self.assertEqual({key: int(mask.sum()) for key, mask in filters.items()}, {
                "All responses": 12, "Correct to wrong": 3, "Wrong to correct": 1, "Invalid answers": 1,
                "Unanswered": 0, "Output cutoffs": 2,
            })
            st = MagicMock()
            st.selectbox.return_value = "Output cutoffs"
            _show_run_answers(st, Path(temp))
            self.assertEqual(set(st.dataframe.call_args.args[0].finish_reason), {"length", "max_tokens"})
            pdf = PdfReader(BytesIO(render_pdf(temp)))
            for report in (render_report(temp), paths["report"].read_text(encoding="utf-8"),
                           " ".join(page.extract_text() for page in pdf.pages)):
                text = " ".join(report.split())
                self.assertIn("Changes from baseline", text)
                self.assertIn("2 output cutoffs", text)
                self.assertIn("Unparseable replies among those cutoffs: 1", text)

    def test_missing_baselines_and_variants_are_unpaired(self):
        frame = results()
        frame.loc[[0, 5], "evaluation_status"] = "api_error"
        frame["finish_reason"] = "max_output_tokens"
        score = summarize_results(frame)
        self.assertIsNone(score["chameleon_score"])
        diagnostics = score["response_diagnostics"]
        self.assertEqual(diagnostics["output_limited"], 10)
        self.assertEqual(diagnostics["by_mu"], [{"miu": 0.5, "retained": 0, "lost": 2, "recovered": 1,
                                                  "both_incorrect": 2, "unpaired": 4}])

    def test_one_question_has_no_question_sampling_uncertainty_estimate(self):
        for method in ("trial_median", "mean", "question_median"):
            frame = results(baseline=[0], matrices={1.0: [[0, 0, 1]]}, scoring={"aggregation": method})
            score = summarize_results(frame)
            self.assertIsNone(score["confidence_interval_95"])
            self.assertEqual(score["bootstrap"]["samples"], 0)
            self.assertEqual(score["score_by_subject"][0]["chameleon_score"], score["chameleon_score"])


class SavedFinishReasons(unittest.TestCase):
    setUp = test_run_journal.DurableRunTests.setUp

    def test_finish_reason_survives_reopen_without_replaying_a_request(self):
        answers = iter(["a verbose unparseable answer", "B"])
        reasons = iter(["length", "stop"])
        adapter = TargetAdapter({"provider": "python", "adapter": "test"},
                                answer_fn=lambda *_: next(answers),
                                telemetry_fn=lambda: {"finish_reason": next(reasons)})

        def stop(event):
            if event["event"] == "row_completed":
                raise KeyboardInterrupt()

        with patch("chameleon.evaluation.direct.create_target_adapter", return_value=adapter):
            with self.assertRaises(RunInterrupted) as interrupted:
                self.kernel.evaluate(self.project, event_callback=stop)
            saved = interrupted.exception
            partial = pd.read_csv(saved.reports["results"], keep_default_na=False)
            self.assertEqual(partial.finish_reason.tolist(), ["length", ""])
            self.assertEqual(int(_answer_filters(partial)["Unanswered"].sum()), 1)
            self.assertTrue(verify_run(saved.reports["score"].parent)["ok"])
            output = self.kernel.evaluate(self.project, resume_run_id=saved.run_id)
        checked = verify_run(output["score"].parent)
        self.assertTrue(checked["ok"], checked)
        self.assertEqual(pd.read_csv(output["results"]).finish_reason.tolist(), ["length", "stop"])
        self.assertEqual(pd.read_csv(output["failures"]).finish_reason.tolist(), ["length"])
        self.assertEqual(json.loads(output["score"].read_text(encoding="utf-8"))["response_diagnostics"],
                         {"finish_reason_reported": 2, "output_limited": 1, "invalid_output_limited": 1,
                          "by_mu": [{"miu": 1.0, "retained": 0, "lost": 0, "recovered": 1,
                                     "both_incorrect": 0, "unpaired": 0}]})
