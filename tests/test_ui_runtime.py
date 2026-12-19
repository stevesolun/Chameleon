"""Cost planning, durable UI run history and exact request recovery journeys."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from chameleon.kernel import BenchmarkKernel
from chameleon.models.providers import TargetAdapter


def wait_for_operation(app, project):
    """Wait for the real background worker, then render its persisted outcome."""
    from chameleon.operations import operation_status, wait_operation
    current = operation_status(project)
    assert current is not None
    finished = wait_operation(project, current["operation_id"], timeout=30)
    assert not finished["active_lock"], finished
    assert finished["status"] != "failed", finished
    app.run(timeout=30)
    assert not app.exception
    return finished


@pytest.fixture
def runtime_ui(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    import chameleon.ui
    kernel = BenchmarkKernel(tmp_path)
    source = pd.DataFrame([{"question_id": "q1", "question": "What is 2 plus 2?",
        "answer_options": '{"A":"3","B":"4"}', "correct_answer": "B"}])
    project = kernel.create_project(source, "runtime", "test-model", [0, 1], 1,
        provider="openai-compatible", base_url="http://localhost:8080/v1")
    rows = pd.DataFrame([{"question_id": "q1", "question_text": source.question.iloc[0],
        "distorted_question": wording, "options_json": source.answer_options.iloc[0], "answer": "B", "miu": mu}
        for mu, wording in [(0, source.question.iloc[0]), (1, "Calculate the sum of 2 and 2.")]])
    kernel.save_variants(project, rows)
    kernel.review_variants(project, reviewer="Fixture reviewer", reason="Authored rewrite preserves the same sum and answer.")
    monkeypatch.setattr(sys, "argv", ["ui.py", "--projects-dir", str(tmp_path)])
    app = AppTest.from_file(str(Path(chameleon.ui.__file__))).run(timeout=30)
    app.selectbox(key="active_project").select("runtime").run(timeout=30)
    assert not app.exception
    return app, kernel, project


def test_cost_calculator_unknown_manual_validation_and_download(runtime_ui):
    app, _, _ = runtime_ui
    app.button(key="cost_runtime_calculate").click().run(timeout=30)
    assert not app.exception
    assert next(item for item in app.metric if item.label == "Estimated experiment cost").value == "Unavailable"
    app.checkbox(key="cost_runtime_target_manual").check().run(timeout=30)
    assert app.button(key="cost_runtime_calculate").disabled
    app.text_input(key="cost_runtime_target_input_rate").set_value("NaN").run(timeout=30)
    app.text_input(key="cost_runtime_target_output_rate").set_value("0.8").run(timeout=30)
    assert app.button(key="cost_runtime_calculate").disabled
    app.text_input(key="cost_runtime_target_input_rate").set_value("0.2").run(timeout=30)
    app.checkbox(key="cost_runtime_generator_manual").check().run(timeout=30)
    app.text_input(key="cost_runtime_generator_input_rate").set_value("0.1").run(timeout=30)
    app.text_input(key="cost_runtime_generator_output_rate").set_value("0.5").run(timeout=30)
    app.button(key="cost_runtime_calculate").click().run(timeout=30)
    assert not app.exception
    estimate = app.session_state["cost_runtime_result"]["estimate"]
    assert estimate["estimated"] is True
    assert estimate["total_estimated_cost"] == pytest.approx(.0003712)
    assert estimate["target"]["pricing"]["source_url"] == "manual override"
    assert any("not measured usage or billed charges" in item.value for item in app.caption)
    app.text_input(key="target_model_runtime_openai-compatible").set_value("different-model").run(timeout=30)
    assert not any(item.label == "Estimated experiment cost" for item in app.metric)
    app.text_input(key="generator_model_runtime_openai-compatible").set_value("current-generator").run(timeout=30)
    app.button(key="cost_runtime_calculate").click().run(timeout=30)
    quote = app.session_state["cost_runtime_result"]["estimate"]
    assert quote["target"]["model"] == "different-model"
    assert quote["generator"]["model"] == "current-generator"
    app.text_input(key="generator_model_runtime_openai-compatible").set_value("changed-generator").run(timeout=30)
    assert not any(item.label == "Estimated experiment cost" for item in app.metric)


def test_price_refresh_is_explicit_and_source_is_visible(runtime_ui, monkeypatch):
    app, _, _ = runtime_ui
    import chameleon.models.pricing
    calls = []
    def catalog(name, directory, *, refresh=False):
        calls.append(refresh)
        return {"catalog": name, "source_url": "https://prices.example/catalog.json", "retrieved_at": "2026-12-03T00:00:00+00:00",
            "age_seconds": 0, "stale": False, "refresh_error": None,
            "data": {"priced-model": {"litellm_provider": "openai", "input_cost_per_token": .000001, "output_cost_per_token": .000002}}}
    monkeypatch.setattr(chameleon.models.pricing, "load_catalog", catalog)
    app.selectbox(key="provider_runtime").select("openai").run(timeout=30)
    app.text_input(key="target_model_runtime_openai").set_value("priced-model").run(timeout=30)
    assert calls == []
    app.button(key="cost_runtime_calculate").click().run(timeout=30)
    assert calls == [False]
    app.button(key="cost_runtime_refresh").click().run(timeout=30)
    assert calls == [False, True]
    assert any("https://prices.example/catalog.json" in item.value for item in app.caption)
    # The local generator remains unpriced. A known target quote must not turn
    # the unknown full experiment price into a misleading zero or partial sum.
    assert next(item for item in app.metric if item.label == "Estimated experiment cost").value == "Unavailable"


def test_failed_request_resumes_once_and_loading_destination_clears_credentials(runtime_ui, monkeypatch):
    app, kernel, project = runtime_ui
    import chameleon.evaluation.direct
    requests = []
    def answer(question, options):
        requests.append(question)
        if len(requests) == 2:
            raise ConnectionError("private-provider-diagnostic")
        return "B"
    monkeypatch.setattr(chameleon.evaluation.direct, "create_target_adapter", lambda **kwargs:
        TargetAdapter({"adapter": "fixture", "provider": "openai-compatible", "generation_settings": "fixture"}, answer_fn=answer))
    key = "target_key_runtime_openai-compatible_http://localhost:8080/v1"
    consent = "evaluation_consent_runtime_openai-compatible_http://localhost:8080/v1_test-model"
    app.text_input(key=key).set_value("fixture-secret").run(timeout=30)
    app.checkbox(key=consent).check().run(timeout=30)
    next(item for item in app.button if item.label == "Run benchmark").click().run(timeout=30)
    paused = wait_for_operation(app, project)
    assert paused["status"] == "paused", paused

    assert len(requests) == 2
    runs = kernel.list_runs(project)
    assert len(runs) == 1
    run_id = runs[0]["id"]
    before = kernel.run_status(project, run_id)
    assert before["completed"] == 1 and before["failed"] == 1
    assert before["provisional_score_lower_bound"] == pytest.approx(50)
    directory = Path(before["run_directory"])
    assert "fixture-secret" not in (directory / "run.json").read_text(encoding="utf-8")
    assert "private-provider-diagnostic" not in (directory / "events.jsonl").read_text(encoding="utf-8")
    app.button(key="history_load_runtime").click().run(timeout=30)
    key += "_reset1"
    consent += "_reset1"
    assert app.text_input(key=key).value == ""
    assert not app.checkbox(key=consent).value
    assert app.button(key="history_resume_runtime").disabled
    app.checkbox(key=consent).check().run(timeout=30)
    assert not app.button(key="history_resume_runtime").disabled
    app.button(key="history_resume_runtime").click().run(timeout=30)
    resumed = wait_for_operation(app, project)
    assert resumed["operation_id"] != paused["operation_id"]
    assert resumed["run_id"] == run_id
    assert resumed["status"] == "completed", resumed
    assert len(requests) == 3
    assert requests.count("What is 2 plus 2?") == 1
    assert requests.count("Calculate the sum of 2 and 2.") == 2
    assert len(kernel.list_runs(project)) == 1
    after = kernel.run_status(project, run_id)
    assert after["completed"] == 2 and after["failed"] == 0
    assert app.button(key="history_resume_runtime").disabled
    assert any("Run saved" in item.value for item in app.success)
    from chameleon.operations import operation_status
    assert operation_status(project)["status"] == "completed"
    summary = json.loads((directory / "score.json").read_text(encoding="utf-8"))
    assert summary["chameleon_score"] == 100
    app.button(key="history_refresh_runtime").click().run(timeout=30)
    assert not app.exception


def test_generation_history_continues_missing_slots_without_evaluation(runtime_ui, monkeypatch):
    app, kernel, project = runtime_ui
    import chameleon.distortion.generator
    # Remove only this fixture's variants so the real generator lifecycle builds
    # and checkpoints a missing slot; returned model text is an explicit stub.
    (project.distorted_data_dir / "distortions_complete.csv").unlink()
    calls = []
    responses = iter(["", "", "", "Compute the sum of 2 and 2."])
    def complete(messages):
        calls.append(messages)
        return next(responses)
    monkeypatch.setattr(chameleon.distortion.generator, "create_target_adapter", lambda **kwargs:
        TargetAdapter({}, complete_fn=complete))
    app.run(timeout=30)
    consent = "generation_consent_runtime_openai-compatible_http://localhost:8080/v1_test-model"
    app.checkbox(key=consent).check().run(timeout=30)
    next(item for item in app.button if item.label == "Generate missing variants").click().run(timeout=30)
    wait_for_operation(app, project)
    assert not app.exception
    assert len(calls) == 3
    assert kernel.list_runs(project)[0]["kind"] == "generation"
    assert not any(item.label == "Saved provisional score lower bound" for item in app.metric)
    assert app.button(key="history_resume_runtime").label == "Resume missing variants"
    app.button(key="history_load_runtime").click().run(timeout=30)
    consent += "_reset1"
    assert not app.checkbox(key=consent).value
    assert app.button(key="history_resume_runtime").disabled
    app.checkbox(key=consent).check().run(timeout=30)
    app.button(key="history_resume_runtime").click().run(timeout=30)
    wait_for_operation(app, project)
    assert not app.exception
    assert len(calls) == 4
    assert len(kernel.list_runs(project)) == 2
    assert {item["kind"] for item in kernel.list_runs(project)} == {"generation"}
    variants = kernel.load_variants(project)
    assert variants.loc[variants.miu.eq(0), "distorted_question"].item() == "What is 2 plus 2?"
    assert variants.loc[variants.miu.eq(1), "distorted_question"].item() == "Compute the sum of 2 and 2."
    assert variants.loc[variants.miu.eq(1), "semantic_review"].item() == "unreviewed"
