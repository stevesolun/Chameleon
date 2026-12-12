"""Independent arithmetic and portable-report checks for repeated μ trials."""

import json
import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from chameleon.benchmark import REPEATED_SCORE_VERSION, SCORE_VERSION, summarize_results, write_benchmark_report
from chameleon.cli.reporting import render_report


DEFAULT_SCORING = {"aggregation": "trial_median", "weighting": "uniform", "answer_policy": "choice"}
BASELINE = np.array([1, 1, 0])
TRIALS = np.array([[1, 1, 0], [1, 0, 0], [0, 1, 0]])


def results(baseline=BASELINE, matrices=None, scoring=None):
    matrices = {0.5: TRIALS} if matrices is None else matrices
    scoring = {**DEFAULT_SCORING, **(scoring or {})}
    rows = []
    for qi, base in enumerate(baseline):
        question = f"Which option is correct for question {qi}?"
        for level, answers in [(0.0, [base])] + [(mu, values[qi]) for mu, values in matrices.items()]:
            for offset, correct in enumerate(answers):
                trial = 0 if level == 0 else offset + 1
                rows.append({
                    "question_id": f"q{qi:04}", "question_text": question,
                    "distorted_question": question if level == 0 else f"Choose the correct option for item {qi}, version {level!r}/{trial}.",
                    "options_json": '{"A":"Correct","B":"Incorrect"}', "answer": "A",
                    "subject": "Arithmetic", "miu": level, "distortion_id": f"q{qi}-mu{level!r}-t{trial}",
                    "trial_index": trial, "trial_index_source": "explicit",
                    "semantic_review": "baseline" if level == 0 else "approved",
                    "target_model_name": "fixture-model", "target_provider": "python",
                    "target_model_answer": "A" if correct else "B", "raw_model_answer": "A" if correct else "B",
                    "evaluation_status": "completed", "is_correct": bool(correct),
                    "answer_policy": scoring["answer_policy"], "answer_parser_version": "chameleon-choice-parser-v1",
                    "answer_format_valid": True,
                })
    frame = pd.DataFrame(rows)
    frame.attrs["experiment_settings"] = {"scoring": scoring, "levels": [0.0, *sorted(matrices)]}
    return frame


class RepeatedScoringTests(unittest.TestCase):
    def test_zero_medians_do_not_hide_partial_success_or_invalid_answers(self):
        from chameleon.benchmark import explain_responses
        matrix = {i / 10: [[1] * n + [0] * (10 - n)] for i, n in enumerate([3] * 8 + [2] * 2, 1)}
        frame = results(baseline=[0], matrices=matrix)
        frame.loc[0, ["evaluation_status", "target_model_answer", "raw_model_answer", "answer_format_valid"]] = [
            "invalid_answer", "", "undecided", False]
        summary = self.summary(frame)
        self.assertEqual(summary["chameleon_score"], 0)
        note = explain_responses(summary)
        self.assertIn("28/101 (27.7%)", note)
        self.assertIn("1 of 101 responses could not be parsed", note)
        self.assertIn("Every μ had a trial median of 0%", note)
        self.assertEqual(explain_responses({}), "")

    def summary(self, frame, **kwargs):
        return summarize_results(frame, bootstrap_samples=100, **kwargs)

    def test_trial_median_differs_from_two_other_aggregators(self):
        expected = {"trial_median": 200 / 3, "mean": 500 / 9, "question_median": 50}
        for method, score in expected.items():
            with self.subTest(aggregation=method):
                summary = self.summary(results(scoring={"aggregation": method}))
                self.assertEqual(summary["score_version"], REPEATED_SCORE_VERSION)
                self.assertAlmostEqual(summary["chameleon_score"], score)
                level = summary["accuracy_by_miu"][1]
                self.assertAlmostEqual(level["mean_accuracy"], 4 / 9)
                self.assertAlmostEqual(level["median_accuracy"], 2 / 3)
                self.assertAlmostEqual(level["question_median_accuracy"], 1 / 3)
                self.assertEqual([trial["accuracy"] for trial in level["trials"]], [2 / 3, 2 / 3, 0])
                self.assertEqual([trial["trial_index"] for trial in level["trials"]], [1, 2, 3])
                self.assertEqual((level["correct"], level["expected"], level["completed"], level["trial_count"]), (4, 9, 9, 3))
                self.assertAlmostEqual(sum(row["weighted_contribution"] for row in summary["accuracy_by_miu"]), score)
                self.assertEqual(summary["sample_plan"]["substitution"], "3 * (1 + 1 * 3) = 12")

    def test_uniform_and_optional_severity_weights_include_baseline_once(self):
        matrix = np.zeros((3, 3), dtype=int)
        for weighting in ("uniform", "severity"):
            summary = self.summary(results(matrices={0.5: TRIALS, 1.0: matrix}, scoring={"weighting": weighting}))
            raw = [1, 1, 1] if weighting == "uniform" else [1, math.exp(1), math.exp(2)]
            weights = [value / sum(raw) for value in raw]
            expected = 100 * (weights[0] * 2 / 3 + weights[1] * 2 / 3)
            self.assertAlmostEqual(summary["chameleon_score"], expected)
            self.assertEqual(summary["sample_plan"]["total_requests"], 21)
            self.assertEqual(summary["sample_plan"]["baseline_requests"], 3)
            self.assertEqual(summary["accuracy_by_miu"][0]["trial_count"], 1)
            self.assertEqual(summary["accuracy_by_miu"][0]["trials"][0]["trial_index"], 0)
            np.testing.assert_allclose([row["weight"] for row in summary["weights"]], weights)

    def test_even_n_median_averages_the_two_middle_trial_accuracies(self):
        matrix = np.array([[1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 0]])
        summary = self.summary(results(matrices={1.0: matrix}))
        self.assertEqual(summary["accuracy_by_miu"][1]["median_accuracy"], 0.5)
        self.assertAlmostEqual(summary["chameleon_score"], 100 * (2 / 3 + 0.5) / 2)
        self.assertIn("two central", summary["calculation"]["median_tie"])

    def test_one_trial_reduces_to_ordinary_question_accuracy(self):
        summary = self.summary(results(matrices={1.0: np.array([[1], [0], [1]])}))
        self.assertEqual(summary["accuracy_by_miu"][1]["trial_count"], 1)
        self.assertAlmostEqual(summary["chameleon_score"], 200 / 3)

    def test_cluster_bootstrap_recomputes_nonlinear_median(self):
        seed = 91
        summary = self.summary(results(), seed=seed)
        rng = np.random.default_rng(seed)
        independent_scores = []
        for _ in range(100):
            sampled = rng.integers(0, len(BASELINE), size=len(BASELINE))
            baseline_score = BASELINE[sampled].mean()
            level_score = np.median(TRIALS[sampled].mean(axis=0))
            independent_scores.append(100 * (baseline_score + level_score) / 2)
        np.testing.assert_allclose(summary["confidence_interval_95"], np.quantile(independent_scores, [0.025, 0.975]))
        # A median cannot be reduced to a fixed scalar per question before resampling.
        wrong = (BASELINE + np.median(TRIALS, axis=1)) * 50
        self.assertNotAlmostEqual(summary["chameleon_score"], wrong.mean())

    def test_missing_response_withholds_headline_and_keeps_full_denominators(self):
        data = results(matrices={0.5: TRIALS, 1.0: TRIALS})
        missing = data.index[data.question_id.eq("q0000") & data.miu.eq(1.0) & data.trial_index.eq(1)][0]
        data.loc[missing, "evaluation_status"] = "request_failed"
        # Stale correctness must not turn a failed request into a valid answer.
        summary = self.summary(data)
        self.assertIsNone(summary["chameleon_score"])
        self.assertEqual(summary["coverage"], {"completed": 20, "expected": 21, "fraction": 20 / 21})
        self.assertAlmostEqual(summary["accuracy_by_miu"][1]["accuracy"], 2 / 3)
        level = summary["accuracy_by_miu"][2]
        self.assertIsNone(level["accuracy"])
        self.assertEqual((level["expected"], level["completed"], level["request_errors"]), (9, 8, 1))
        self.assertEqual(level["trials"][0]["expected"], 3)
        self.assertIsNone(level["trials"][0]["accuracy"])
        self.assertAlmostEqual(level["trials"][1]["accuracy"], 2 / 3)

    def test_rejected_variation_withholds_its_level_and_headline(self):
        data = results()
        data.loc[1, "semantic_review"] = "rejected"
        summary = self.summary(data)
        self.assertEqual(summary["status"], "rejected_paraphrases")
        self.assertIsNone(summary["chameleon_score"])
        self.assertIsNone(summary["accuracy_by_miu"][1]["accuracy"])
        self.assertAlmostEqual(summary["accuracy_by_miu"][0]["accuracy"], 2 / 3)

    def test_trial_identity_is_required_and_must_form_complete_slots(self):
        original = results()
        invalids = [("missing_column", original.drop(columns="trial_index"), "trial_index")]
        slots_message = "baseline trial_index=0.*1 through N exactly once"
        for case, indices, value, message in [
            ("nonzero_trial_zero", [1], 0, slots_message),
            ("baseline_trial_one", [0], 1, slots_message),
            ("duplicate_trial", [1], 2, slots_message),
            ("gap_in_all_questions", [3, 7, 11], 4, slots_message),
            ("fractional_trial", [1], 1.5, "integer"),
        ]:
            changed = original.copy()
            changed["trial_index"] = changed.trial_index.astype(object)
            changed.loc[indices, "trial_index"] = value
            invalids.append((case, changed, message))
        invalids.append(("unequal_question_trial_counts", original.drop(index=3), "1..N"))
        for case, data, message in invalids:
            with self.subTest(case=case):
                with self.assertRaisesRegex(ValueError, message):
                    self.summary(data)

    def test_recorded_design_must_match_configured_mu_and_n(self):
        data = results()
        data.attrs["experiment_settings"]["variants"] = 10
        with self.assertRaisesRegex(ValueError, "configured variants"):
            self.summary(data)
        data.attrs["experiment_settings"].pop("variants")
        data.attrs["experiment_settings"]["levels"] = [0, 0.5, 1]
        with self.assertRaisesRegex(ValueError, "configured experiment grid"):
            self.summary(data)

    def test_legacy_mean_severity_without_trial_assignments_stays_v1(self):
        data = results().drop(columns=["trial_index", "trial_index_source", "answer_policy", "answer_parser_version"])
        data.attrs = {}
        data = data.drop(index=3)  # Unequal variant counts still receive equal question weight.
        summary = self.summary(data)
        mean = (1 + 1 / 3 + 1 / 3) / 3
        expected = 100 * (2 / 3 + math.exp(1) * mean) / (1 + math.exp(1))
        self.assertEqual(summary["score_version"], SCORE_VERSION)
        self.assertEqual(summary["scoring"], {"aggregation": "mean", "weighting": "severity", "answer_policy": "strict"})
        self.assertAlmostEqual(summary["chameleon_score"], expected)
        self.assertIsNone(summary["accuracy_by_miu"][1]["median_accuracy"])

    def test_old_project_keeps_v1_after_normalized_settings_reach_report(self):
        from chameleon.kernel import BenchmarkKernel
        legacy = {"aggregation": "mean", "weighting": "severity", "answer_policy": "strict"}
        original = pd.DataFrame([{
            "question_id": "q0000", "question": "Which option is correct for question 0?",
            "answer_options": '{"A":"Correct","B":"Incorrect"}', "correct_answer": "A",
        }])
        data = results(baseline=np.array([1]), matrices={1.0: np.array([[0]])})
        data = data[["question_id", "question_text", "distorted_question", "options_json", "answer", "miu", "subject"]]
        data.attrs = {}
        with tempfile.TemporaryDirectory() as directory:
            kernel = BenchmarkKernel(Path(directory) / "projects")
            project = kernel.create_project(original, "legacy", "fixture", [0, 1], variants=1, provider="python")
            historical_config = project.get_user_config()
            historical_config.pop("scoring")
            project.create_user_config(historical_config)
            project = kernel.load_project("legacy")
            self.assertNotIn("scoring", project.get_user_config())
            self.assertEqual(kernel.get_settings(project)["scoring"], legacy)
            kernel.save_variants(project, data)
            kernel.review_variants(project, reviewer="Fixture author", reason="Known authored question rewrite")
            kernel.evaluate(project, provider="python", answer_fn=lambda question, options: "A" if question.startswith("Which") else "B")
            report = json.loads((kernel.latest_report(project) / "score.json").read_text(encoding="utf-8"))
            self.assertEqual(report["score_version"], SCORE_VERSION)
            self.assertEqual(report["scoring"], legacy)
            self.assertEqual(report["experimental_design"]["settings"]["scoring"], legacy)
            self.assertAlmostEqual(report["chameleon_score"], 100 / (1 + math.exp(2)))

    def test_separate_content_correctness_and_label_format_compliance(self):
        data = results()
        data.loc[0, "raw_model_answer"] = "A: Correct"
        data.loc[0, "answer_format_valid"] = False
        summary = self.summary(data)
        self.assertAlmostEqual(summary["chameleon_score"], 200 / 3)
        self.assertEqual(summary["answer_format"], {"compliant": 11, "completed": 12, "fraction": 11 / 12, "scored_correct_noncompliant": 1})
        baseline = summary["accuracy_by_miu"][0]
        self.assertEqual((baseline["format_compliant"], baseline["format_completed"], baseline["correct_noncompliant"]), (2, 3, 1))
        self.assertEqual(baseline["format_fraction"], 2 / 3)
        data.loc[0, "answer_policy"] = "strict"
        with self.assertRaisesRegex(ValueError, "one answer policy"):
            self.summary(data)

    def test_strict_policy_rejects_completed_noncompliant_imported_answers(self):
        for index, flag in ((0, False), (3, "False")):
            with self.subTest(index=index, format_flag=flag):
                data = results(scoring={"answer_policy": "strict"})
                data["answer_format_valid"] = data.answer_format_valid.astype(object)
                data.loc[index, "answer_format_valid"] = flag
                label = data.loc[index, "target_model_answer"]
                data.loc[index, "raw_model_answer"] = label + (": Correct" if label == "A" else ": Incorrect")
                with self.assertRaisesRegex(ValueError, "Strict answer policy.*noncompliant"):
                    self.summary(data)
        # Historical files without format measurements remain readable.
        legacy = results(scoring={"answer_policy": "strict"}).drop(columns="answer_format_valid")
        self.assertAlmostEqual(self.summary(legacy)["chameleon_score"], 200 / 3)

    def test_reordering_rows_keeps_saved_trials_and_fingerprints(self):
        data = results()
        first = self.summary(data)
        shuffled = self.summary(data.sample(frac=1, random_state=6))
        for key in ("chameleon_score", "confidence_interval_95", "dataset_sha256", "experiment_sha256", "accuracy_by_miu"):
            self.assertEqual(first[key], shuffled[key])
        serialized = data.copy()
        serialized["trial_index"] = serialized.trial_index.astype(str)
        self.assertEqual(first["dataset_sha256"], self.summary(serialized)["dataset_sha256"])
        # Reassigning two saved trial slots for a question changes the benchmark design.
        data.loc[[6, 7], "trial_index"] = [3, 2]
        reassigned = self.summary(data)
        self.assertNotEqual(first["dataset_sha256"], reassigned["dataset_sha256"])

    def test_default_ten_mu_ten_variants_gives_101_requests_per_question(self):
        matrices = {i / 10: np.ones((2, 10), dtype=int) for i in range(1, 11)}
        summary = self.summary(results(baseline=np.ones(2, dtype=int), matrices=matrices))
        self.assertEqual(summary["sample_plan"]["substitution"], "2 * (1 + 10 * 10) = 202")
        self.assertEqual(summary["chameleon_score"], 100)
        self.assertEqual(summary["confidence_interval_95"], [100, 100])
        self.assertEqual(sum(row["expected"] for row in summary["accuracy_by_miu"]), 202)
        self.assertEqual(len(summary["accuracy_by_miu"]), 11)

    def test_adjacent_float_mu_preserves_coordinates_and_fingerprint(self):
        first_mu = 0.1234567
        next_mu = float(np.nextafter(first_mu, 1))
        original = results(matrices={first_mu: TRIALS})
        changed = deepcopy(original)
        changed.attrs = deepcopy(original.attrs)
        changed.loc[changed.miu.ne(0), "miu"] = next_mu
        changed.attrs["experiment_settings"]["levels"] = [0, next_mu]
        first = self.summary(original)
        second = self.summary(changed)
        self.assertNotEqual(first["dataset_sha256"], second["dataset_sha256"])
        both = results(matrices={first_mu: TRIALS, next_mu: TRIALS})
        # Strings exercise the exact parser as well as JSON serialization.
        both["question_mu"] = both.miu.map(repr)
        both["media_mu"] = "0.0"
        summary = self.summary(both)
        self.assertEqual(summary["miu_levels"], [0, first_mu, next_mu])

    def test_reports_roundtrip_all_calculations_and_terminal_precision(self):
        first_mu = 0.1234567
        next_mu = float(np.nextafter(first_mu, 1))
        data = results(matrices={first_mu: TRIALS, next_mu: TRIALS})
        data.loc[0, ["raw_model_answer", "answer_format_valid"]] = ["A: Correct", False]
        data["answer_parse_status"] = "label_only"
        with tempfile.TemporaryDirectory() as directory:
            paths = write_benchmark_report(data, directory)
            stored = json.loads(paths["score"].read_text(encoding="utf-8"))
            exported = pd.read_csv(paths["results"], keep_default_na=False, float_precision="round_trip")
            restored = summarize_results(exported)
            for key in ("score_version", "scoring", "dataset_sha256", "experiment_sha256", "accuracy_by_miu", "sample_plan", "chameleon_score", "confidence_interval_95"):
                self.assertEqual(stored[key], restored[key])
            terminal = render_report(directory)
            markdown = paths["report"].read_text(encoding="utf-8")
            for report in (terminal, markdown):
                self.assertIn("3 * (1 + 2 * 3) = 21", report)
                self.assertIn("trial_median", report)
                self.assertIn("uniform", report)
                self.assertIn(str(first_mu), report)
                self.assertIn(str(next_mu), report)
                self.assertIn("Contribution", report)
                self.assertIn("median_t", report)
                self.assertIn("t=1: 2/3", report)
                self.assertIn("label-format compliance", report)
            cli_json = json.loads(render_report(directory, json_output=True))
            self.assertEqual(cli_json["summary"]["accuracy_by_miu"], stored["accuracy_by_miu"])
            failures = pd.read_csv(paths["failures"])
            self.assertIn("trial_index", failures)
            self.assertIn("answer_parse_status", failures)


if __name__ == "__main__":
    unittest.main()
