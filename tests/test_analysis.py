"""Offline checks for metrics and correctly paired benchmark observations."""

import numpy as np
import pandas as pd
import pytest

from chameleon.analysis.analysis import (
    compute_accuracy_by_miu,
    compute_cri,
    compute_elasticity,
    compute_question_tiers,
    mcnemar_distortion,
)
from chameleon.analysis.metrics import (
    calculate_accuracy,
    calculate_accuracy_by_group,
    calculate_degradation,
    clean_model_answer,
)
from chameleon.analysis.mcnemar import (
    McNemarResult,
    analyze_distortion_significance,
    analyze_subject_significance,
    calculate_confidence_interval,
    mcnemar_test,
)


@pytest.fixture
def paired_results():
    """The same IDs across levels are essential for paired significance tests."""
    return pd.DataFrame([
        {
            "question_id": f"q{question}",
            "subject": "math" if question < 8 else "history",
            "miu": miu,
            "target_model_name": "synthetic-test",
            "model_answer": "A" if correct else "B",
            "correct_answer": "A",
            "is_correct": correct,
        }
        for miu in [0.0, 0.4, 0.9]
        for question in range(16)
        for correct in [question < (16 if miu == 0.0 else 12 if miu == 0.4 else 8)]
    ])


class TestMetrics:
    def test_accuracy_from_correctness_or_comparison(self, paired_results):
        assert calculate_accuracy(paired_results) == 0.75
        assert calculate_accuracy(paired_results.drop(columns="is_correct"), is_correct_col=None) == 0.75

    def test_unanswered_records_excluded_from_precomputed_accuracy(self):
        data = pd.DataFrame({"is_correct": [True, False, None]})
        assert calculate_accuracy(data) == 0.5
        assert calculate_accuracy(data.iloc[0:0]) == 0.0

    def test_group_accuracy_and_counts(self, paired_results):
        result = calculate_accuracy_by_group(paired_results, "miu")
        assert result["accuracy"].tolist() == [1.0, 0.75, 0.5]
        assert result["total_count"].tolist() == [16, 16, 16]

    def test_degradation_is_relative_to_baseline(self, paired_results):
        result = calculate_degradation(paired_results, {"miu": 0.0}, "miu")
        assert result["degradation"].tolist() == [0.0, 0.25, 0.5]
        assert result["degradation_percent"].tolist() == [0.0, 25.0, 50.0]

    @pytest.mark.parametrize("answer, expected", [
        ("A", "A"), ("  c  ", "C"), ("The answer is A", "A"),
        ("I think B is correct", "B"), ("Option C", "C"), ("answer: b", "B"),
        ("", ""), (None, ""), (np.nan, ""),
        ("A or B", "A OR B"), ("because", "BECAUSE"),
    ])
    def test_clean_model_answer(self, answer, expected):
        assert clean_model_answer(answer) == expected

    def test_cri_matches_documented_weighting(self, paired_results):
        result = compute_cri(paired_results, ["target_model_name"])
        weights = np.exp(2.0 * np.array([0.0, 0.4, 0.9]))
        expected = np.dot([1.0, 0.75, 0.5], weights / weights.sum())
        assert result.iloc[0]["CRI"] == pytest.approx(expected)

    def test_elasticity_has_accuracy_per_unit_miu_units(self):
        curve = pd.DataFrame({
            "target_model_name": ["test"] * 3,
            "miu": [0.0, 0.4, 0.9],
            "accuracy": [0.9, 0.7, 0.45],
        })
        assert compute_elasticity(curve).iloc[0]["elasticity_slope"] == pytest.approx(-0.5)

    def test_active_analysis_uses_paired_ids(self, paired_results):
        curve = compute_accuracy_by_miu(paired_results)
        assert curve["accuracy"].tolist() == [1.0, 0.75, 0.5]
        result = mcnemar_distortion(paired_results)
        assert result["n_pairs"].tolist() == [16, 16]
        assert set(result["miu_level"]) == {0.4, 0.9}
        tiers = compute_question_tiers(paired_results)
        assert tiers["total_classified"] == 16
        assert tiers["tier_counts"]["easy"] == 8
        assert tiers["tier_counts"]["chameleon_breakers"] == 8


class TestMcNemar:
    def test_significant_paired_difference(self):
        baseline = np.array([True] * 40)
        distorted = np.array([True] * 10 + [False] * 30)
        result = mcnemar_test(baseline, distorted)
        assert isinstance(result, McNemarResult)
        assert result.accuracy_difference == 0.75
        assert result.discordant_pairs == 30
        assert result.p_value < 0.001
        np.testing.assert_array_equal(result.contingency_table, [[10, 30], [0, 0]])
        assert "p_value" in result.to_dict()

    def test_identical_answers_have_no_discordance(self):
        group = np.array([True, True, False, False])
        result = mcnemar_test(group, group)
        assert result.accuracy_difference == 0
        assert result.discordant_pairs == 0

    def test_wilson_confidence_interval(self):
        lower, upper = calculate_confidence_interval(0.8, 100)
        assert lower == pytest.approx(0.7111708)
        assert upper == pytest.approx(0.8666331)

    def test_confidence_interval_edges(self):
        assert calculate_confidence_interval(0.5, 0) == (0.0, 0.0)
        assert calculate_confidence_interval(1.0, 100)[1] == pytest.approx(1.0)
        assert calculate_confidence_interval(0.0, 100)[0] == pytest.approx(0.0)

    def test_significance_helpers_match_questions_across_levels(self, paired_results):
        by_level = analyze_distortion_significance(paired_results)
        assert by_level["sample_size"].tolist() == [16, 16]
        assert by_level["accuracy_difference"].tolist() == [0.25, 0.5]
        by_subject = analyze_subject_significance(paired_results)
        assert set(by_subject["subject"]) == {"math", "history"}
        assert by_subject["sample_size"].tolist() == [8, 8]
        assert by_subject["degradation_percent"].tolist() == [100.0, 0.0]

    def test_unmatched_questions_are_not_paired(self, paired_results):
        unpaired = paired_results.copy()
        mask = unpaired["miu"] != 0.0
        unpaired.loc[mask, "question_id"] += "_different"
        assert analyze_distortion_significance(unpaired).empty
        assert mcnemar_distortion(unpaired).empty
