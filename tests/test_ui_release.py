"""Release journeys through Streamlit's actual widget/session execution.

Provider calls are controlled here; tests/browser exercises the real HTTP model.
These tests deliberately cover disabled actions and recovery as well as success.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from chameleon.kernel import BenchmarkKernel
from chameleon.models.providers import TargetAdapter


QUESTIONS = pd.DataFrame([{
    "question_id": "q1", "subject": "Arithmetic", "question": "What is 2 plus 2?",
    "answer_options": '{"A":"3","B":"4"}', "correct_answer": "B",
}])
REWRITE = "Calculate the sum of 2 and 2."


def button(app, label):
    return next(item for item in app.button if item.label == label)


def field(app, kind, label):
    return next(item for item in getattr(app, kind) if item.label == label)


def wait_for_operation(app, project):
    """Observe the worker's terminal state before checking UI/report outcomes."""
    from chameleon.operations import operation_status, wait_operation
    current = operation_status(project)
    assert current is not None
    finished = wait_operation(project, current["operation_id"], timeout=30)
    assert not finished["active_worker"], finished
    app.run(timeout=30)
    assert not app.exception


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    import chameleon.ui

    # Native-provider connection probes validate the selected credential before
    # invoking the mocked SDK, just as the real wizard does.
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-native-key")

    kernel = BenchmarkKernel(tmp_path)
    project = kernel.create_project(QUESTIONS, "release", "test-model", [0, 1], 1)
    monkeypatch.setattr(sys, "argv", ["ui.py", "--projects-dir", str(tmp_path)])
    app = AppTest.from_file(str(Path(chameleon.ui.__file__))).run(timeout=30)
    app.selectbox(key="active_project").select("release").run(timeout=30)
    assert not app.exception
    return app, kernel, project


@pytest.fixture
def adapters(monkeypatch):
    import chameleon.distortion.generator
    import chameleon.evaluation.direct
    import chameleon.models.providers

    calls = {"generate": [], "evaluate": [], "connect": []}

    def adapter(kind, response):
        def create(*args, **kwargs):
            def complete(messages):
                calls[kind].append(messages)
                return response
            return TargetAdapter(
                {"adapter": "release-test", "provider": "openai", "generation_settings": "fixture"},
                complete_fn=complete,
            )
        return create

    monkeypatch.setattr(chameleon.distortion.generator, "create_target_adapter", adapter("generate", REWRITE))
    monkeypatch.setattr(chameleon.evaluation.direct, "create_target_adapter", adapter("evaluate", "B"))
    monkeypatch.setattr(chameleon.models.providers, "create_target_adapter", adapter("connect", "OK"))
    return calls


def generate(app, project):
    assert button(app, "Generate missing variants").disabled
    app.checkbox(key="generation_consent_release_openai_None_test-model").check().run(timeout=30)
    button(app, "Generate missing variants").click().run(timeout=30)
    wait_for_operation(app, project)
    assert not app.exception
    assert any("Variants generated" in item.value for item in app.success)
    app.selectbox(key="variant_release_q1").select(1).run(timeout=30)


def review(app, decision="Approve this variant"):
    app.text_input(key="reviewer_release").set_value("Release fixture reviewer").run(timeout=30)
    app.text_area(key="review_reason_release_q1").set_value(
        "The fixture asks for the same sum of 2 and 2; choices and answer B are unchanged."
    ).run(timeout=30)
    button(app, decision).click().run(timeout=30)
    assert not app.exception


def test_complete_ui_journey_reject_edit_approve_connect_evaluate_report(workspace, adapters):
    app, kernel, project = workspace
    assert button(app, "Run benchmark").disabled
    generate(app, project)
    assert len(adapters["generate"]) == 1
    assert button(app, "Approve this variant").disabled
    review(app, "Reject this variant")
    assert kernel.load_variants(project).query("miu > 0").iloc[0].semantic_review == "rejected"
    assert button(app, "Run benchmark").disabled
    review(app)
    assert kernel.load_variants(project).query("miu > 0").iloc[0].semantic_review == "approved"

    field(app, "text_area", "Question presented to the model").set_value("What is the sum of 2 and 2?").run(timeout=30)
    assert button(app, "Approve this variant").disabled
    button(app, "Save wording").click().run(timeout=30)
    assert kernel.load_variants(project).query("miu > 0").iloc[0].semantic_review == "unreviewed"
    review(app)
    app.button(key="test_connection").click().run(timeout=30)
    assert len(adapters["connect"]) == 1
    assert any("Connection verified" in item.value for item in app.success)
    app.checkbox(key="evaluation_consent_release_openai_None_test-model").check().run(timeout=30)
    button(app, "Run benchmark").click().run(timeout=30)
    wait_for_operation(app, project)
    assert not app.exception
    assert len(adapters["evaluate"]) == 2
    summary = json.loads((kernel.latest_report(project) / "score.json").read_text(encoding="utf-8"))
    assert summary["chameleon_score"] == 100
    assert summary["coverage"]["completed"] == 2
    assert any(item.label == "Chameleon Score" and item.value == "100.0 / 100" for item in app.metric)
    assert field(app, "selectbox", "Saved run").options


def test_ui_incomplete_generation_can_be_repaired_without_losing_baseline(workspace, monkeypatch):
    app, kernel, project = workspace
    import chameleon.distortion.generator
    monkeypatch.setattr(chameleon.distortion.generator, "create_target_adapter", lambda **kwargs:
                        TargetAdapter({}, complete_fn=lambda messages: ""))
    app.checkbox(key="generation_consent_release_openai_None_test-model").check().run(timeout=30)
    button(app, "Generate missing variants").click().run(timeout=30)
    wait_for_operation(app, project)
    assert not app.exception
    assert any("Some variants are missing" in item.value for item in app.warning)
    app.selectbox(key="variant_release_q1").select(1).run(timeout=30)
    field(app, "text_area", "Question presented to the model").set_value(REWRITE).run(timeout=30)
    button(app, "Save wording").click().run(timeout=30)
    review(app)
    rows = kernel.load_variants(project)
    assert rows.iloc[0].distorted_question == QUESTIONS.iloc[0].question
    assert rows.iloc[1].distorted_question == REWRITE
    assert rows.iloc[1].semantic_review == "approved"


def test_ui_repairs_multiple_missing_slots_one_at_a_time_then_runs(workspace, adapters, monkeypatch):
    app, kernel, project = workspace
    project = kernel.configure(project, levels=[0, .5, 1])
    import chameleon.distortion.generator
    monkeypatch.setattr(chameleon.distortion.generator, "create_target_adapter", lambda **kwargs:
                        TargetAdapter({}, complete_fn=lambda messages: ""))
    app.run(timeout=30)
    app.checkbox(key="generation_consent_release_openai_None_test-model").check().run(timeout=30)
    button(app, "Generate missing variants").click().run(timeout=30)
    wait_for_operation(app, project)
    assert kernel.load_variants(project).distorted_question.eq("").sum() == 2
    app.selectbox(key="variant_release_q1").select(1).run(timeout=30)
    field(app, "text_area", "Question presented to the model").set_value(REWRITE).run(timeout=30)
    button(app, "Save wording").click().run(timeout=30)
    assert not app.exception
    partial = kernel.load_variants(project)
    assert partial.loc[partial.miu.eq(.5), "distorted_question"].item() == REWRITE
    assert partial.loc[partial.miu.eq(1), "distorted_question"].item() == ""
    assert button(app, "Run benchmark").disabled
    app.selectbox(key="variant_release_q1").select(2).run(timeout=30)
    field(app, "text_area", "Question presented to the model").set_value("Which number is the sum of 2 and 2?").run(timeout=30)
    button(app, "Save wording").click().run(timeout=30)
    review(app)
    app.selectbox(key="variant_release_q1").select(1).run(timeout=30)
    review(app)
    app.checkbox(key="evaluation_consent_release_openai_None_test-model").check().run(timeout=30)
    button(app, "Run benchmark").click().run(timeout=30)
    wait_for_operation(app, project)
    assert not app.exception
    assert len(adapters["evaluate"]) == 3
    summary = json.loads((kernel.latest_report(project) / "score.json").read_text(encoding="utf-8"))
    assert summary["coverage"]["completed"] == summary["coverage"]["expected"] == 3


def test_ui_design_change_requires_archive_and_preserves_saved_results(workspace, adapters):
    app, kernel, project = workspace
    generate(app, project)
    original = (project.distorted_data_dir / "distortions_complete.csv").read_bytes()
    sentinel = project.results_dir / "prior-result.txt"
    sentinel.write_text("retained")
    app.text_input(key="settings_release_mu").set_value("0,0.5,1").run(timeout=30)
    app.button(key="save_settings").click().run(timeout=30)
    assert any("requires resetting generated variants" in item.value for item in app.error)
    assert kernel.get_settings(kernel.load_project("release"))["levels"] == [0, 1]
    app.checkbox(key="settings_release_reset").check().run(timeout=30)
    app.button(key="save_settings").click().run(timeout=30)
    assert not app.exception
    assert kernel.get_settings(kernel.load_project("release"))["levels"] == [0, .5, 1]
    archived = list((project.project_dir / "variant_history").rglob("distortions_complete.csv"))
    assert len(archived) == 1 and archived[0].read_bytes() == original
    assert not (project.distorted_data_dir / "distortions_complete.csv").exists()
    assert sentinel.read_text() == "retained"


def test_ui_connection_failure_is_recoverable_without_starting_benchmark(workspace, monkeypatch):
    app, _, project = workspace
    import chameleon.models.providers
    def fail(**kwargs):
        raise RuntimeError("private-provider-diagnostic")
    monkeypatch.setattr(chameleon.models.providers, "create_target_adapter", fail)
    app.button(key="test_connection").click().run(timeout=30)
    assert not app.exception
    assert any("connection check failed" in item.value.lower() for item in app.error)
    assert not any("private-provider-diagnostic" in item.value for item in app.error)
    assert not list(project.results_dir.rglob("score.json"))
    assert not list((project.project_dir / "connection_checks").glob("*.json"))
    monkeypatch.setattr(chameleon.models.providers, "create_target_adapter", lambda **kwargs:
                        TargetAdapter({}, complete_fn=lambda messages: "OK, fixture connection recovered"))
    app.button(key="test_connection").click().run(timeout=30)
    assert not app.exception
    assert any("Connection verified" in item.value for item in app.success)
    assert any(item.value == "OK, fixture connection recovered" for item in app.code)
    receipts = list((project.project_dir / "connection_checks").glob("*.json"))
    assert len(receipts) == 1
    assert json.loads(receipts[0].read_text())["response"] == "OK, fixture connection recovered"
    assert not list(project.results_dir.rglob("score.json"))


def test_ui_api_failures_save_explainable_report_with_score_withheld(workspace, adapters, monkeypatch):
    app, kernel, project = workspace
    generate(app, project)
    review(app)
    import chameleon.evaluation.direct
    failed_requests = []
    def failed_answer(question, options):
        failed_requests.append(question)
        raise ConnectionError("private-provider-diagnostic")
    monkeypatch.setattr(chameleon.evaluation.direct, "create_target_adapter", lambda **kwargs:
                        TargetAdapter({"adapter": "release-test", "provider": "openai", "generation_settings": "fixture"}, answer_fn=failed_answer))
    app.checkbox(key="evaluation_consent_release_openai_None_test-model").check().run(timeout=30)
    button(app, "Run benchmark").click().run(timeout=30)
    wait_for_operation(app, project)
    assert not app.exception
    assert any(item.label == "Chameleon Score" and item.value == "Withheld" for item in app.metric)
    report = kernel.latest_report(project)
    assert json.loads((report / "score.json").read_text(encoding="utf-8"))["chameleon_score"] is None
    results = pd.read_csv(report / "results.csv")
    assert results.evaluation_status.tolist() == ["api_error", "not_started"]
    assert len(failed_requests) == 1
    run = kernel.list_runs(project)[0]
    assert run["failed"] == 1 and run["pending"] == 1 and run["completed"] == 0
    assert run["can_resume"]
    assert "private-provider-diagnostic" not in (report / "results.csv").read_text(encoding="utf-8")


def test_ui_every_modality_exposes_actual_axis_transform_and_parameter_controls(workspace):
    app, _, _ = workspace
    assert set(app.selectbox(key="new_modality").options) == {
        "Text questions", "Images", "Audio", "Video", "Time series", "Sensor data",
    }
    for modality in ("image", "audio", "video", "time_series", "sensor"):
        app.selectbox(key="new_modality").select(modality).run(timeout=30)
        assert not app.exception
        app.selectbox(key="new_axis").select("joint").run(timeout=30)
        assert not app.selectbox(key="new_transform").disabled
        parameters = field(app, "text_area", "Asset distortion parameters (JSON)")
        assert not parameters.disabled and isinstance(json.loads(parameters.value), dict)
        assert app.number_input(key="new_seed").value == 42
        app.selectbox(key="new_axis").select("question").run(timeout=30)
        assert app.selectbox(key="new_transform").disabled
    app.selectbox(key="new_modality").select("text").run(timeout=30)
    assert not any(item.label == "What changes?" for item in app.selectbox)


def test_ui_invalid_custom_grid_and_csv_do_not_create_project(workspace):
    app, _, project = workspace
    app.radio(key="new_mu_preset").set_value("Custom μ grid").run(timeout=30)
    app.text_input(key="new_mu_values").set_value("0").run(timeout=30)
    assert app.error
    field(app, "radio", "Add questions").set_value("Paste CSV").run(timeout=30)
    app.text_area(key="questions_csv").set_value(QUESTIONS.to_csv(index=False)).run(timeout=30)
    assert app.button(key="create_submit").disabled
    app.text_input(key="new_mu_values").set_value("0,1").run(timeout=30)
    app.text_area(key="questions_csv").set_value("question_id,question\nq1,Missing choices\n").run(timeout=30)
    assert app.error
    assert app.button(key="create_submit").disabled
    from chameleon.core.project import list_projects
    assert [item["name"] for item in list_projects(project.project_dir.parent)] == ["release"]


def test_ui_missing_media_preview_keeps_repair_editor_visible_but_blocks_approval(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from PIL import Image
    from streamlit.testing.v1 import AppTest
    import chameleon.models.providers
    import chameleon.ui

    image = tmp_path / "original.png"
    Image.new("RGB", (24, 24), "red").save(image)
    source = QUESTIONS.assign(asset_path=str(image), invariants="Preserve the red image and unchanged arithmetic question.")
    kernel = BenchmarkKernel(tmp_path / "Projects")
    project = kernel.create_project(source, "media", "test-model", [0, 1], 1, modality="image",
                                    experiment={"axis": "question"})
    monkeypatch.setattr(chameleon.models.providers, "create_target_adapter", lambda **kwargs:
                        TargetAdapter({}, complete_fn=lambda messages: REWRITE))
    kernel.generate_variants(project)
    rows = kernel.load_variants(project)
    rows.loc[rows.miu.gt(0), "asset_path"] = ""
    # Simulate an older interrupted draft with no generated asset reference.
    rows.to_csv(project.distorted_data_dir / "distortions_complete.csv", index=False)
    monkeypatch.setattr(sys, "argv", ["ui.py", "--projects-dir", str(kernel.projects_dir)])
    app = AppTest.from_file(str(Path(chameleon.ui.__file__))).run(timeout=30)
    app.selectbox(key="active_project").select("media").run(timeout=30)
    app.selectbox(key="variant_media_q1").select(1).run(timeout=30)
    assert not app.exception
    assert any("Presented asset unavailable" in item.value for item in app.warning)
    assert not field(app, "text_area", "Question presented to the model").disabled
    app.text_input(key="reviewer_media").set_value("Release fixture reviewer").run(timeout=30)
    app.text_area(key="review_reason_media_q1").set_value("An unavailable asset cannot be approved.").run(timeout=30)
    assert button(app, "Approve this variant").disabled
    assert button(app, "Run benchmark").disabled
