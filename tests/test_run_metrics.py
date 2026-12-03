"""Incremental counters agree with independent full-denominator arithmetic."""

import json
import math
import unittest

import numpy as np
import pandas as pd

from chameleon.run_metrics import RunMetrics, _FrequencyTree


def planned(questions=3, repetitions=3):
    return pd.DataFrame([
        {"question_id": str(question), "miu": level, "trial_index": trial}
        for question in range(questions) for level in (0, 0.4, 1.0)
        for trial in ([0] if level == 0 else range(1, repetitions + 1))
    ])


def full_score(data, correct, aggregation, weighting):
    levels = sorted(data.miu.unique())
    raw_weights = np.exp(2 * np.array(levels)) if weighting == "severity" else np.ones(len(levels))
    weights = raw_weights / raw_weights.sum()
    by_level = []
    values = data.assign(correct=correct)
    for level in levels:
        subset = values[values.miu.eq(level)]
        if aggregation == "trial_median":
            score = np.median(subset.groupby("trial_index").correct.mean().to_numpy())
        elif aggregation == "question_median":
            score = subset.groupby("question_id").correct.median().mean()
        else:
            score = subset.groupby("question_id").correct.mean().mean()
        by_level.append(score)
    return 100 * np.dot(weights, by_level)


class RunMetricsTests(unittest.TestCase):
    def test_every_partial_score_and_retry_matches_independent_recomputation(self):
        rng = np.random.default_rng(49)
        for n in (1, 2, 3, 4):
            for aggregation in ("mean", "trial_median", "question_median"):
                for weighting in ("uniform", "severity"):
                    with self.subTest(n=n, aggregation=aggregation, weighting=weighting):
                        inputs = planned(repetitions=n)
                        ids = list(range(len(inputs)))
                        metrics = RunMetrics(inputs, ids, {"aggregation": aggregation, "weighting": weighting})
                        correct = np.zeros(len(inputs))
                        order = rng.permutation(ids)
                        for row in order:
                            metrics.start(int(row))
                            answer = bool(rng.integers(0, 2))
                            correct[row] = int(answer)
                            metrics.complete(int(row), {"evaluation_status": "completed", "is_correct": answer})
                            snapshot = metrics.snapshot()
                            self.assertAlmostEqual(snapshot["provisional_score_lower_bound"], full_score(inputs, correct, aggregation, weighting), places=10)
                            self.assertEqual(snapshot["completed"] + snapshot["failed"] + snapshot["pending"] + snapshot["indeterminate"], len(inputs))
                        retry = int(order[0])
                        metrics.start(retry)
                        correct[retry] = 0
                        self.assertAlmostEqual(metrics.snapshot()["provisional_score_lower_bound"], full_score(inputs, correct, aggregation, weighting), places=10)
                        metrics.complete(retry, {"evaluation_status": "completed", "is_correct": True})
                        correct[retry] = 1
                        self.assertAlmostEqual(metrics.snapshot()["provisional_score_lower_bound"], full_score(inputs, correct, aggregation, weighting), places=10)

    def test_unknown_usage_is_none_and_partial_measurements_have_coverage(self):
        inputs = planned(questions=1, repetitions=1)
        metrics = RunMetrics(inputs, ["a", "b", "c"], {})
        self.assertIsNone(metrics.snapshot()["usage"]["input_tokens"])
        metrics.start("a")
        metrics.complete("a", {"evaluation_status": "completed", "is_correct": True}, {})
        metrics.start("b")
        metrics.complete("b", {"evaluation_status": "api_error", "is_correct": None}, {
            "usage_source": "provider_response", "usage": {"input_tokens": 17, "output_tokens": 2, "total_tokens": 19}, "latency_seconds": 0.75,
        })
        metrics.start("b")
        metrics.complete("b", {"evaluation_status": "invalid_answer", "is_correct": False}, {
            "usage_source": "sdk_normalized_response", "usage": {"input_tokens": 10, "output_tokens": 1, "reasoning_tokens": 0}, "latency_seconds": 0.25,
        })
        metrics.start("c")
        metrics.indeterminate("c")
        snapshot = metrics.snapshot()
        self.assertEqual((snapshot["completed"], snapshot["correct"], snapshot["incorrect"], snapshot["invalid"], snapshot["failed"], snapshot["pending"], snapshot["indeterminate"]), (2, 1, 1, 1, 0, 0, 1))
        self.assertEqual(snapshot["usage"]["input_tokens"], 27)
        self.assertEqual(snapshot["usage"]["output_tokens"], 3)
        self.assertEqual(snapshot["usage"]["total_tokens"], 19)  # Never invent the omitted second total.
        self.assertEqual(snapshot["usage"]["reasoning_tokens"], 0)  # Reported zero differs from unknown.
        self.assertIsNone(snapshot["usage"]["cache_read_tokens"])
        self.assertEqual(snapshot["usage_coverage"]["requests"], 3)
        self.assertEqual(snapshot["usage_coverage"]["input_tokens"], 2)
        self.assertEqual(snapshot["usage_coverage"]["total_tokens"], 1)
        self.assertEqual(snapshot["usage_coverage"]["unavailable_requests"], 1)
        self.assertEqual(snapshot["usage_coverage"]["unresolved_requests"], 1)
        self.assertEqual(snapshot["request_seconds"], 1)

    def test_all_retry_costs_accumulate_but_estimates_are_separate(self):
        inputs = planned(questions=1, repetitions=1)
        metrics = RunMetrics(inputs, ["a", "b", "c"], {})
        metrics.start("a")
        for telemetry in (
            {"cost": {"amount": 0.0007, "currency": "USD", "source": "provider"}},
            {"cost_estimate": {"amount": 0.0005, "currency": "USD", "source": "litellm_calculated"}},
            {"cost": {"amount": 0.0002, "currency": None, "source": "provider"}},
        ):
            metrics.record_telemetry(telemetry)
        metrics.complete("a", {"evaluation_status": "completed", "is_correct": None})
        snapshot = metrics.snapshot()
        self.assertEqual((snapshot["completed"], snapshot["correct"], snapshot["incorrect"]), (1, 0, 0))
        self.assertEqual(snapshot["usage_coverage"]["requests"], 3)
        self.assertEqual(snapshot["cost"], {"reported_usd": 0.0007, "estimated_usd": 0.0005,
                                           "reported_requests": 1, "estimated_requests": 1, "unavailable_requests": 1})
        metrics.start("b")
        metrics.complete("b", {"evaluation_status": "api_error"}, {"cost": {"amount": 0, "currency": "USD", "source": "provider"}})
        self.assertEqual(metrics.snapshot()["cost"]["reported_requests"], 2)

    def test_invalid_numeric_telemetry_cannot_poison_json_or_create_negative_cost(self):
        metrics = RunMetrics(planned(questions=1, repetitions=1), [0, 1, 2], {})
        metrics.record_telemetry({"usage": {"input_tokens": float("nan"), "output_tokens": -1, "total_tokens": True},
                                  "cost": {"amount": float("inf"), "currency": "USD"},
                                  "cost_estimate": {"amount": -2, "currency": "USD"}, "latency_seconds": float("nan"),
                                  "authorization": "do-not-export", "usage_source": "do-not-export"})
        snapshot = metrics.snapshot()
        self.assertIsNone(snapshot["usage"]["input_tokens"])
        self.assertIsNone(snapshot["cost"]["reported_usd"])
        self.assertEqual(snapshot["cost"]["unavailable_requests"], 1)
        self.assertNotIn("do-not-export", json.dumps(snapshot, allow_nan=False))

    def test_snapshot_does_not_scan_rows_groups_or_history(self):
        class NoScanDict(dict):
            def __iter__(self):
                raise AssertionError("Snapshot scanned planned rows")
            def items(self):
                raise AssertionError("Snapshot scanned planned rows")
            def values(self):
                raise AssertionError("Snapshot scanned planned rows")
        data = planned(questions=1000, repetitions=10)
        metrics = RunMetrics(data, list(range(len(data))), {"aggregation": "trial_median"})
        metrics.complete(0, {"evaluation_status": "completed", "is_correct": True})
        for attribute in ("_rows", "_states", "_correct", "_group_sizes", "_group_correct", "_trial_correct", "_medians"):
            setattr(metrics, attribute, NoScanDict(getattr(metrics, attribute)))
        for _ in range(100):
            self.assertEqual(metrics.snapshot()["completed"], 1)

    def test_sparse_median_tree_matches_even_and_odd_order_statistics(self):
        rng = np.random.default_rng(431)
        for count in (1, 2, 3, 10, 101):
            values = np.zeros(count, dtype=int)
            tree = _FrequencyTree(1000, count)
            for _ in range(300):
                slot = int(rng.integers(0, count))
                replacement = int(rng.integers(0, 1001))
                tree.add(int(values[slot]), -1)
                tree.add(replacement, 1)
                values[slot] = replacement
                self.assertEqual(tree.median(), float(np.median(values)))
            self.assertLessEqual(len(tree.tree), min(1001, count * 11))

    def test_legacy_unequal_variant_counts_keep_question_balance(self):
        inputs = planned(questions=2, repetitions=3).drop(index=3).reset_index(drop=True)
        metrics = RunMetrics(inputs, list(range(len(inputs))), {"aggregation": "mean", "weighting": "severity"})
        correct = np.array([int(row.question_id == "0") for row in inputs.itertuples()])
        for index, value in enumerate(correct):
            metrics.complete(index, {"evaluation_status": "completed", "is_correct": bool(value)})
        self.assertAlmostEqual(metrics.snapshot()["provisional_score_lower_bound"], 50)

    def test_unknown_row_rejected_before_usage_or_counts_change(self):
        metrics = RunMetrics(planned(questions=1, repetitions=1), [0, 1, 2], {})
        before = metrics.snapshot()
        with self.assertRaises(KeyError):
            metrics.complete("not-planned", {"evaluation_status": "completed", "is_correct": True}, {})
        self.assertEqual(before, metrics.snapshot())


if __name__ == "__main__":
    unittest.main()
