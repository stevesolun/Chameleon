"""Incremental progress accounting with fixed planned scoring denominators.

Updates touch one question/level and one trial. Snapshots never scan saved rows
or request history. The trial-median index uses sparse frequency trees over
integer correct-answer counts, so it does not allocate a questions × μ array.
"""

import math
from collections import Counter


TOKEN_FIELDS = ("input_tokens", "output_tokens", "total_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens")
SUCCESS_STATUSES = {"completed", "invalid_answer"}


class _FrequencyTree:
    """Sparse Fenwick order-statistic tree for trial counts in [0, Q]."""

    def __init__(self, maximum, count):
        self.size = maximum + 1
        self.count = count
        self.tree = {}
        self.add(0, count)

    def add(self, value, difference):
        index = value + 1
        while index <= self.size:
            updated = self.tree.get(index, 0) + difference
            if updated:
                self.tree[index] = updated
            else:
                self.tree.pop(index, None)
            index += index & -index

    def order(self, rank):
        index = 0
        step = 1 << (self.size.bit_length() - 1)
        while step:
            candidate = index + step
            frequency = self.tree.get(candidate, 0)
            if candidate <= self.size and frequency < rank:
                index = candidate
                rank -= frequency
            step >>= 1
        return index

    def median(self):
        middle = self.count // 2
        return float(self.order(middle + 1)) if self.count % 2 else (self.order(middle) + self.order(middle + 1)) / 2


def _finite_nonnegative(value, *, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value < 0 or (integer and int(value) != value):
        return None
    return int(value) if integer else float(value)


def _binary_median(correct, count):
    return 0.0 if 2 * correct < count else 1.0 if 2 * correct > count else 0.5


class RunMetrics:
    """Cached row state, score lower bound, and all-attempt usage/cost totals.

    ``complete(..., telemetry=None)`` changes row state only. Passing even an
    empty dict records one actual request with unavailable telemetry. Generator
    retries can call ``record_telemetry`` for every attempt and then complete the
    accepted slot without counting its final attempt twice.
    """

    def __init__(self, inputs, row_ids, scoring):
        from chameleon.core.design import normalize_scoring
        self.scoring = normalize_scoring(scoring)
        row_ids = list(row_ids)
        if len(row_ids) != len(inputs) or len(set(row_ids)) != len(row_ids) or not row_ids:
            raise ValueError("Metrics require one distinct row identity for every planned input.")
        self._rows, self._states, self._correct = {}, {}, {}
        self._group_sizes, self._group_correct, self._trial_correct = Counter(), Counter(), Counter()
        questions, trials, trial_sizes = {}, {}, Counter()
        has_trials = "trial_index" in inputs
        if self.scoring["aggregation"] == "trial_median" and not has_trials:
            raise ValueError("Trial-median progress requires saved trial_index values.")
        for row_id, row in zip(row_ids, inputs.itertuples(index=False)):
            level = float(row.miu)
            if not math.isfinite(level) or not 0 <= level <= 1:
                raise ValueError("Progress μ values must be finite and in [0, 1].")
            question = str(row.question_id)
            trial = int(row.trial_index) if has_trials else 0
            group, slot = (question, level), (level, trial)
            self._rows[row_id] = (group, slot)
            self._states[row_id] = "pending"
            self._correct[row_id] = 0
            self._group_sizes[group] += 1
            questions.setdefault(level, set()).add(question)
            trials.setdefault(level, set()).add(trial)
            trial_sizes[slot] += 1
        self._question_counts = {level: len(ids) for level, ids in questions.items()}
        raw = {level: math.exp(2 * level) if self.scoring["weighting"] == "severity" else 1.0 for level in questions}
        denominator = math.fsum(raw.values())
        self._weights = {level: value / denominator for level, value in raw.items()}
        self._medians = {}
        if self.scoring["aggregation"] == "trial_median":
            for level, labels in trials.items():
                if level == 0:
                    continue
                if labels != set(range(1, len(labels) + 1)) or any(trial_sizes[(level, label)] != self._question_counts[level] for label in labels):
                    raise ValueError("Every original question needs the same complete trial set 1..N at each μ.")
                self._medians[level] = _FrequencyTree(self._question_counts[level], len(labels))
        self._counts = {"total": len(row_ids), "completed": 0, "correct": 0, "incorrect": 0,
                        "invalid": 0, "failed": 0, "pending": len(row_ids), "indeterminate": 0}
        self._weighted_score, self._score_correction = 0.0, 0.0
        self._usage = dict.fromkeys(TOKEN_FIELDS, 0)
        self._usage_reported = dict.fromkeys(TOKEN_FIELDS, 0)
        self._usage_sources = set()
        self._attempts, self._measured_attempts, self._latency = 0, 0, 0.0
        self._cost = {"reported_usd": None, "estimated_usd": None, "reported_requests": 0,
                      "estimated_requests": 0, "unavailable_requests": 0}

    def _score_update(self, row_id, correct):
        difference = correct - self._correct[row_id]
        if not difference:
            return
        self._correct[row_id] = correct
        group, slot = self._rows[row_id]
        level = group[1]
        questions = self._question_counts[level]
        method = self.scoring["aggregation"]
        if method == "trial_median" and level != 0:
            tree = self._medians[level]
            before = tree.median()
            previous = self._trial_correct[slot]
            tree.add(previous, -1)
            self._trial_correct[slot] += difference
            tree.add(previous + difference, 1)
            change = (tree.median() - before) / questions
        elif method == "question_median":
            previous = self._group_correct[group]
            self._group_correct[group] += difference
            count = self._group_sizes[group]
            change = (_binary_median(previous + difference, count) - _binary_median(previous, count)) / questions
        else:
            change = difference / (questions * self._group_sizes[group])
        # Compensated addition avoids accumulating one rounding error per row.
        increment = change * self._weights[level] - self._score_correction
        updated = self._weighted_score + increment
        self._score_correction = (updated - self._weighted_score) - increment
        self._weighted_score = updated

    def _count_state(self, state, difference):
        if state in ("correct", "incorrect", "invalid", "completed_unscored"):
            self._counts["completed"] += difference
            if state != "completed_unscored":
                self._counts["correct" if state == "correct" else "incorrect"] += difference
            if state == "invalid":
                self._counts["invalid"] += difference
        else:
            self._counts[state] += difference

    def _transition(self, row_id, state):
        previous = self._states[row_id]  # Unknown row IDs fail before mutation.
        if previous == state:
            return
        self._count_state(previous, -1)
        self._count_state(state, 1)
        self._states[row_id] = state
        self._score_update(row_id, int(state == "correct"))

    def start(self, row_id):
        self._transition(row_id, "indeterminate")

    def indeterminate(self, row_id):
        self._transition(row_id, "indeterminate")

    def defer(self, row_id):
        """Return an announced row to pending when no request was submitted."""
        self._transition(row_id, "pending")

    def complete(self, row_id, result, telemetry=None):
        status = result.get("evaluation_status")
        if status == "invalid_answer":
            state = "invalid"
        elif status == "completed":
            correctness = result.get("is_correct")
            state = "correct" if correctness is True else "incorrect" if correctness is False else "completed_unscored"
        else:
            state = "failed"
        self._transition(row_id, state)
        if telemetry is not None:
            self.record_telemetry(telemetry)

    def record_telemetry(self, telemetry):
        """Accumulate one request, including failed and discarded generations."""
        self._attempts += 1
        telemetry = telemetry if isinstance(telemetry, dict) else {}
        usage = telemetry.get("usage") or {}
        usage = usage if isinstance(usage, dict) else {}
        measured = False
        for name in TOKEN_FIELDS:
            number = _finite_nonnegative(usage.get(name), integer=True)
            if number is not None:
                self._usage[name] += number
                self._usage_reported[name] += 1
                measured = True
        self._measured_attempts += int(measured)
        source = telemetry.get("usage_source", "unavailable")
        allowed_sources = {"provider", "provider_response", "sdk_normalized_response", "unavailable", "python_callable"}
        self._usage_sources.add(source if isinstance(source, str) and source in allowed_sources and measured else "unavailable")
        self._latency += _finite_nonnegative(telemetry.get("latency_seconds")) or 0.0
        available = False
        for name, kind in (("cost", "reported"), ("cost_estimate", "estimated")):
            money = telemetry.get(name)
            money = money if isinstance(money, dict) else {}
            amount = _finite_nonnegative(money.get("amount"))
            if money.get("currency") == "USD" and amount is not None:
                self._cost[kind + "_usd"] = (self._cost[kind + "_usd"] or 0) + amount
                self._cost[kind + "_requests"] += 1
                available = True
        if not available:
            self._cost["unavailable_requests"] += 1

    def snapshot(self):
        """Return fixed-size copies only, independent of rows and attempt count."""
        score = max(0.0, min(100.0, 100 * self._weighted_score))
        if abs(score - 100) < 1e-12:
            score = 100.0
        return {**self._counts, "provisional_score_lower_bound": score,
                "provisional_score_note": "Lower bound using the full planned denominator; unfinished responses temporarily contribute zero. Final incomplete scores remain withheld.",
                "usage": {name: self._usage[name] if self._usage_reported[name] else None for name in TOKEN_FIELDS},
                "usage_coverage": {"requests": self._attempts, "reported_requests": self._measured_attempts,
                                   "unavailable_requests": self._attempts - self._measured_attempts,
                                   "unresolved_requests": self._counts["indeterminate"], **self._usage_reported},
                "usage_sources": sorted(self._usage_sources), "cost": dict(self._cost), "request_seconds": self._latency}
