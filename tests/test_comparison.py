"""Paired differences must use the same inputs, prompt and resampling draws."""
import json
import shutil
import unittest
from unittest.mock import patch

import numpy as np

from chameleon.comparison import compare_runs, _paired_scores
from tests import test_cli_release as fixtures
from tests.test_scoring_v2 import results


class PairedTests(unittest.TestCase):
    setUp = fixtures.CliReleaseTests.setUp
    invoke = fixtures.CliReleaseTests.invoke
    ok = fixtures.CliReleaseTests.ok
    create = fixtures.CliReleaseTests.create
    generate = fixtures.CliReleaseTests.generate
    approve = fixtures.CliReleaseTests.approve
    evaluate = fixtures.CliReleaseTests.evaluate

    def evaluated(self):
        project = self.create()
        self.assertEqual(self.generate()[0][0], 0)
        self.approve()
        (code, _, errors), _ = self.evaluate("A", "B", "A")
        self.assertEqual(code, 0, errors)
        reference = self.kernel.latest_report(project)
        (code, _, errors), _ = self.evaluate("B", "B", "A", extra=("--model", "candidate"))
        self.assertEqual(code, 0, errors)
        candidate = next(d for d in reference.parent.iterdir() if d.is_dir() and d != reference)
        return project, reference, candidate

    def test_paired_terminal_and_json_without_network_or_side_effects(self):
        _, reference, candidate = self.evaluated()
        saved = (candidate / "events.jsonl").read_bytes()
        args = ("compare", "-p", "run", "--reference", reference.name, "--candidate", candidate.name)
        with patch("chameleon.evaluation.direct.create_target_adapter", side_effect=AssertionError("No model")):
            data = json.loads(self.ok(*args, "--json"))
            report = self.ok(*args)
        self.assertEqual((candidate / "events.jsonl").read_bytes(), saved)
        self.assertIn("Candidate minus reference  +33.33 points", report)
        self.assertAlmostEqual(data["delta_points"], 100 / 3)
        self.assertEqual(data["candidate"]["model"], "candidate")
        self.assertEqual([r["gained_answers"] for r in data["by_mu"]], [1, 0, 0])
        self.assertIsNone(data["paired_interval_95"])
        self.assertEqual(self.invoke(*args[:-1], reference.name)[0], 1)
        self.assertEqual(self.invoke(*args[:-1], "../run")[0], 1)

    def test_modified_evidence_and_different_experiments_are_rejected(self):
        project, reference, candidate = self.evaluated()
        clone = shutil.copytree(reference, self.root / "duplicate")
        with self.assertRaisesRegex(ValueError, "same run"):
            compare_runs(reference, clone)
        (candidate / "results.csv").write_text("altered", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "failed verification"):
            compare_runs(reference, candidate)
        variants = self.kernel.load_variants(project)
        variants.loc[variants.miu.eq(1), "distorted_question"] = "How much is two plus two?"
        self.kernel.save_variants(project, variants)
        self.approve()
        self.assertEqual(self.evaluate()[0][0], 0)
        with self.assertRaisesRegex(ValueError, "different inputs"):
            compare_runs(reference, self.kernel.latest_report(project))

    def test_provisional_scores_can_be_checked_but_never_compared(self):
        project = self.create()
        self.assertEqual(self.generate()[0][0], 0)
        self.assertEqual(self.evaluate(extra=("--allow-unreviewed",))[0][0], 0)
        exploratory = self.kernel.latest_report(project)
        result = json.loads(self.ok("verify", "-p", "run", "--json"))
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["status"], "complete_unreviewed")
        self.assertIn("Provisional", self.ok("verify", "-p", "run"))
        self.approve()
        self.assertEqual(self.evaluate()[0][0], 0)
        with self.assertRaisesRegex(ValueError, "approved"):
            compare_runs(exploratory, self.kernel.latest_report(project))

    def test_paired_cluster_bootstrap_reuses_draws_for_nonlinear_reducers(self):
        first = results()
        changed = results([1, 1, 1], {0.5: np.ones((3, 3), int)})
        for name in ("trial_median", "mean", "question_median"):
            with self.subTest(method=name):
                args = ({"aggregation": name}, [0., 0.5], [0.5, 0.5])
                _, same = _paired_scores(first, first.iloc[::-1], *args, samples=100)
                self.assertEqual(same, [0, 0])
                rows, interval = _paired_scores(first, changed, *args, samples=100)
                self.assertEqual(rows[1]["gained_answers"], 5)
                self.assertAlmostEqual(rows[1]["reference_accuracy"],
                                       {"trial_median": 2/3, "mean": 4/9, "question_median": 1/3}[name])
                _, flipped = _paired_scores(changed, first, *args, samples=100)
                np.testing.assert_allclose(interval, [-flipped[1], -flipped[0]])
