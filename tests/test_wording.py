"""Wording diagnostics are descriptive and never change the scoring policy."""

import tempfile
import unittest
from pathlib import Path

from chameleon.benchmark import summarize_results, write_benchmark_report
from chameleon.cli.reporting import render_report
from chameleon.wording import wording_audit
from tests.test_scoring_v2 import results, TRIALS


class WordingTests(unittest.TestCase):
    def test_reuse_is_within_question_and_invariant_to_order(self):
        data = results(matrices={0.5: TRIALS, 1.0: TRIALS})
        expected = summarize_results(data, bootstrap_samples=100)
        mask = data.miu.eq(1) & data.trial_index.eq(1)
        data.loc[mask, "distorted_question"] = [
            text.upper() for text in data.loc[data.miu.eq(0.5) & data.trial_index.eq(1), "distorted_question"]
        ]
        measured = summarize_results(data.sample(frac=1, random_state=42), bootstrap_samples=100)
        audit = measured["wording_audit"]
        self.assertEqual(audit["by_mu"][0]["median_distance"], 0)
        self.assertEqual([level["reused_from_lower_mu"] for level in audit["by_mu"]], [0, 0, 3])
        self.assertEqual(measured["chameleon_score"], expected["chameleon_score"])
        self.assertEqual(audit, summarize_results(data, bootstrap_samples=100)["wording_audit"])
        with tempfile.TemporaryDirectory() as tmp:
            write_benchmark_report(data, tmp)
            for text in (render_report(tmp), (Path(tmp) / "REPORT.md").read_text(encoding="utf-8")):
                self.assertIn("Observed wording changes", text)
                self.assertIn("Repeated wordings from lower μ levels: 3", text)

    def test_decreasing_distance_and_asset_only_bypass(self):
        data = results(matrices={0.5: TRIALS, 1.0: TRIALS})
        data["question_mu"] = data.miu
        data.loc[data.miu.eq(0.5), "distorted_question"] = "zzzz"
        data.loc[data.miu.eq(1), "distorted_question"] = data.loc[data.miu.eq(1), "question_text"] + "!"
        audit = wording_audit(data)
        self.assertEqual(audit["decreases"], 1)
        self.assertEqual(audit["by_mu"][1]["median_distance"], 1)
        data["question_mu"] = 0
        self.assertIsNone(wording_audit(data))
