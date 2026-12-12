"""Visible μ/N/scoring configuration uses the same persisted experiment as CLI."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from chameleon.core.design import parse_mu_levels
from chameleon.kernel import BenchmarkKernel
from chameleon.models.providers import TargetAdapter
from chameleon.ui import format_mu


def start_app(monkeypatch, directory):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    import chameleon.ui
    monkeypatch.setattr(sys, "argv", ["ui.py", "--projects-dir", str(directory)])
    app = AppTest.from_file(str(Path(chameleon.ui.__file__))).run(timeout=30)
    assert not app.exception
    return app


def originals(count=1):
    return pd.DataFrame([{
        "question_id": f"q{i}", "subject": "Arithmetic", "question": "What is 2 plus 2?",
        "answer_options": '{"A":"3","B":"4"}', "correct_answer": "B",
    } for i in range(count)])


def test_mu_labels_preserve_distinct_nearby_float_values():
    values = [0, .1234567890123, .1234567890124, 1]
    labels = [format_mu(value) for value in values]
    assert labels == ["0", "0.1234567890123", "0.1234567890124", "1"]
    assert [float(label) for label in labels] == values


def test_new_ui_defaults_show_10100_request_plan_for_100_questions(tmp_path, monkeypatch):
    app = start_app(monkeypatch, tmp_path)
    app.radio(key="setup_mode").set_value("All settings").run(timeout=30)
    assert app.number_input(key="new_variants").value == 10
    assert app.selectbox(key="new_scoring_aggregation").value == "trial_median"
    assert app.selectbox(key="new_scoring_weighting").value == "uniform"
    assert app.selectbox(key="new_scoring_answer_policy").value == "choice"
    next(item for item in app.radio if item.label == "Add questions").set_value("Paste CSV").run(timeout=30)
    app.text_area(key="questions_csv").set_value(originals(100).to_csv(index=False)).run(timeout=30)
    assert any("100 × (1 + 10 × 10) = 10,100" in item.value for item in app.caption)
    app.text_input(key="new_project_name").set_value("defaults")
    app.text_input(key="create_model_openai").set_value("target-model").run(timeout=30)
    assert not app.button(key="create_submit").disabled
    app.button(key="create_submit").click().run(timeout=30)
    assert not app.exception
    kernel = BenchmarkKernel(tmp_path)
    saved = kernel.get_settings(kernel.load_project("defaults"))
    assert saved["levels"] == [index / 10 for index in range(11)]
    assert saved["variants"] == 10
    assert saved["scoring"] == {"aggregation": "trial_median", "weighting": "uniform", "answer_policy": "choice"}
    assert any("10 nonzero μ levels + baseline" in item.value for item in app.info)
    assert any("100 × (1 + 10 × 10) = 10,100" in item.value for item in app.caption)


def test_random_thousand_level_grid_seed_and_large_n_persist_without_huge_header(tmp_path, monkeypatch):
    kernel = BenchmarkKernel(tmp_path)
    kernel.create_project(originals(), "random-grid", "target-model", [0, 1], 1)
    app = start_app(monkeypatch, tmp_path)
    app.selectbox(key="active_project").select("random-grid").run(timeout=30)
    assert app.number_input(key="settings_random-grid_variants").value == 1
    app.radio(key="settings_random-grid_mu_mode").set_value("Random μ grid").run(timeout=30)
    app.number_input(key="settings_random-grid_mu_random_count").set_value(1000).run(timeout=30)
    app.text_input(key="settings_random-grid_mu_random_seed").set_value("17").run(timeout=30)
    app.number_input(key="settings_random-grid_variants").set_value(123).run(timeout=30)
    app.selectbox(key="settings_random-grid_scoring_aggregation").select("mean").run(timeout=30)
    app.selectbox(key="settings_random-grid_scoring_weighting").select("severity").run(timeout=30)
    app.selectbox(key="settings_random-grid_scoring_answer_policy").select("strict").run(timeout=30)
    app.button(key="save_settings").click().run(timeout=30)
    assert not app.exception
    saved = kernel.get_settings(kernel.load_project("random-grid"))
    assert saved["levels"] == parse_mu_levels("random:1000", seed=17)
    assert saved["mu_generation"] == {"method": "random", "count": 1000, "seed": 17}
    assert saved["variants"] == 123
    assert saved["scoring"] == {"aggregation": "mean", "weighting": "severity", "answer_policy": "strict"}
    headline = next(item.value for item in app.info if "nonzero μ levels + baseline" in item.value)
    assert "1,000 nonzero μ" in headline and len(headline) < 300
    assert any("1 × (1 + 1,000 × 123) = 123,001" in item.value for item in app.caption)
    reloaded = start_app(monkeypatch, tmp_path)
    reloaded.selectbox(key="active_project").select("random-grid").run(timeout=30)
    assert reloaded.text_input(key="settings_random-grid_mu_random_seed").value == "17"
    reloaded.button(key="save_settings").click().run(timeout=30)
    assert not reloaded.exception
    assert kernel.get_settings(kernel.load_project("random-grid"))["levels"] == saved["levels"]


@pytest.mark.parametrize("seed", [-1, 2 ** 70])
def test_ui_preserves_signed_or_large_integer_seed_from_cli_project(tmp_path, monkeypatch, seed):
    kernel = BenchmarkKernel(tmp_path)
    levels = parse_mu_levels("random:3", seed=seed)
    kernel.create_project(originals(), "cli-seed", "target-model", levels, 1,
                          mu_generation={"method": "random", "count": 3, "seed": seed})
    app = start_app(monkeypatch, tmp_path)
    app.selectbox(key="active_project").select("cli-seed").run(timeout=30)
    assert not app.exception
    assert app.text_input(key="settings_cli-seed_mu_random_seed").value == str(seed)
    app.button(key="save_settings").click().run(timeout=30)
    assert not app.exception
    saved = kernel.get_settings(kernel.load_project("cli-seed"))
    assert saved["mu_generation"]["seed"] == seed
    assert saved["levels"] == levels


def test_range_and_precise_custom_grids_and_all_aggregation_options_persist(tmp_path, monkeypatch):
    kernel = BenchmarkKernel(tmp_path)
    kernel.create_project(originals(), "grids", "target-model", [0, 1], 1)
    app = start_app(monkeypatch, tmp_path)
    app.selectbox(key="active_project").select("grids").run(timeout=30)
    app.radio(key="settings_grids_mu_mode").set_value("Range μ grid").run(timeout=30)
    app.text_input(key="settings_grids_mu_range").set_value("0.1-0.3:0.1").run(timeout=30)
    app.selectbox(key="settings_grids_scoring_aggregation").select("question_median").run(timeout=30)
    app.button(key="save_settings").click().run(timeout=30)
    assert not app.exception
    saved = kernel.get_settings(kernel.load_project("grids"))
    assert saved["levels"] == [0, .1, .2, .3]
    assert saved["mu_generation"] == {"method": "range", "spec": "0.1-0.3:0.1"}
    assert saved["scoring"]["aggregation"] == "question_median"
    app.radio(key="settings_grids_mu_mode").set_value("Custom μ grid").run(timeout=30)
    app.text_input(key="settings_grids_mu").set_value("0.1234567890123,0.1234567890124").run(timeout=30)
    app.button(key="save_settings").click().run(timeout=30)
    saved = kernel.get_settings(kernel.load_project("grids"))
    assert saved["levels"] == [0, .1234567890123, .1234567890124]
    assert saved["variants"] == 1
    assert not app.exception


def test_report_table_uses_saved_trial_median_instead_of_recomputing_mean(tmp_path, monkeypatch):
    kernel = BenchmarkKernel(tmp_path)
    project = kernel.create_project(originals(), "median", "target-model", [0, 1], 3,
                                    scoring={"aggregation": "trial_median", "weighting": "uniform", "answer_policy": "choice"})
    wording = ["What is 2 plus 2?", "Calculate the sum of 2 and 2.", "Which value equals 2 plus 2?", "Add 2 and 2."]
    data = pd.DataFrame([{
        "question_id": "q0", "question_text": wording[0], "distorted_question": text,
        "options_json": '{"A":"3","B":"4"}', "answer": "B", "miu": 0 if index == 0 else 1,
        "distortion_id": f"q0-{index}",
    } for index, text in enumerate(wording)])
    kernel.save_variants(project, data)
    kernel.review_variants(project, reviewer="Fixture reviewer", reason="All three authored variants ask for the same sum with unchanged choices and answer.")
    import chameleon.evaluation.direct
    monkeypatch.setattr(chameleon.evaluation.direct, "create_target_adapter", lambda **kwargs:
                        TargetAdapter({"adapter": "fixture", "provider": "python", "generation_settings": "fixture"},
                                      answer_fn=lambda question, choices: "A" if question.startswith("Add") else "B"))
    kernel.evaluate(project)
    summary = json.loads((kernel.latest_report(project) / "score.json").read_text(encoding="utf-8"))
    assert summary["chameleon_score"] == 100
    app = start_app(monkeypatch, tmp_path)
    app.selectbox(key="active_project").select("median").run(timeout=30)
    assert not app.exception
    contribution = next(item.value for item in app.dataframe if "weighted_contribution" in item.value.columns)
    distorted = contribution.loc[contribution.miu.eq("1")].iloc[0]
    assert distorted.accuracy == distorted.median_accuracy == 1
    assert distorted.mean_accuracy == pytest.approx(2 / 3)
    assert any("Saved method: trial_median" in item.value for item in app.caption)
    assert any("Response-format adherence" in item.value for item in app.caption)
    answer_filter = next(item for item in app.selectbox if item.label == "Filter responses")
    answer_filter.select("Correct to wrong").run(timeout=30)
    assert not app.exception
    assert any("Showing 1 of 4 planned responses" in item.value for item in app.caption)
    matches = next(item.value for item in app.dataframe if "raw_model_answer" in item.value.columns
                   and "finish_reason" in item.value.columns)
    assert matches.distorted_question.tolist() == ["Add 2 and 2."]
