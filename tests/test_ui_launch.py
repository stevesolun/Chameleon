"""Wizard integration: authored questions and checked launch configuration.

Connection replies in this AppTest suite are explicitly simulated. Real HTTP
serialization and the browser pause/continue journey have separate tests.
"""

import json
from pathlib import Path
import sys

import pytest


def start(directory, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    import chameleon.ui

    monkeypatch.setattr(sys, "argv", ["ui.py", "--projects-dir", str(directory)])
    app = AppTest.from_file(str(Path(chameleon.ui.__file__))).run(timeout=30)
    assert not app.exception
    return app


@pytest.fixture
def launch_wizard(tmp_path, monkeypatch):
    return start(tmp_path, monkeypatch), tmp_path


def add_reference(app, identifier="capital"):
    app.radio(key="setup_input_method").set_value("Build questions manually").run(timeout=30)
    app.selectbox(key="builder_type").select("reference_answer").run(timeout=30)
    app.text_input(key="builder_question_id").set_value(identifier)
    app.text_area(key="builder_text").set_value("What is the capital of France?")
    app.text_input(key="builder_reference").set_value("Paris")
    app.button(key="builder_save").click().run(timeout=30)
    assert not app.exception


def choose_local(app, project="authored"):
    app.radio(key="setup_mode").set_value("All settings").run(timeout=30)
    app.text_input(key="new_project_name").set_value(project)
    app.selectbox(key="create_provider").select("openai-compatible").run(timeout=30)
    app.text_input(key="create_model_openai-compatible").set_value("simulated-model")
    app.text_input(key="create_url").set_value("http://localhost:8080/v1")
    app.radio(key="new_mu_preset").set_value("Custom μ grid").run(timeout=30)
    app.text_input(key="new_mu_values").set_value("1")
    app.number_input(key="new_variants").set_value(1).run(timeout=30)


def test_manual_builder_validates_and_saves_mixed_question_types(launch_wizard):
    app, directory = launch_wizard
    app.radio(key="setup_input_method").set_value("Build questions manually").run(timeout=30)
    app.button(key="builder_save").click().run(timeout=30)
    assert app.error
    assert "setup_builder_questions" not in app.session_state or not app.session_state["setup_builder_questions"]
    add_reference(app)
    app.text_input(key="builder_question_id").set_value("arithmetic")
    app.text_area(key="builder_text").set_value("What is 2 plus 2?")
    app.selectbox(key="builder_type").select("multiple_choice").run(timeout=30)
    app.text_input(key="builder_choice_A").set_value("3")
    app.text_input(key="builder_choice_B").set_value("4")
    app.selectbox(key="builder_correct_choice").select("B")
    app.button(key="builder_save").click().run(timeout=30)
    rows = app.session_state["setup_builder_questions"]
    assert len(rows) == 2
    assert rows[0]["question_type"] == "reference_answer"
    assert rows[0]["answer_options"] == {} and rows[0]["correct_answer"] == "Paris"
    assert rows[1]["question_type"] == "multiple_choice"
    assert rows[1]["answer_options"] == {"A": "3", "B": "4"}
    assert rows[1]["correct_answer"] == "B"
    choose_local(app)
    preview = next(item.value for item in app.dataframe if "Answer choices" in item.value.columns)
    assert list(preview["Question ID"]) == ["capital", "arithmetic"]
    assert list(preview["Correct answer"]) == ["Paris", "B. 4"]
    assert list(preview["Type"]) == ["Reference answer", "Multiple choice"]
    app.button(key="create_submit").click().run(timeout=30)
    assert not app.exception
    from chameleon.kernel import BenchmarkKernel
    from chameleon.core.datasets import load_project_questions
    project = BenchmarkKernel(directory).load_project("authored")
    saved = load_project_questions(project).set_index("question_id")
    assert saved.loc["capital", "question_type"] == "reference_answer"
    assert saved.loc["capital", "correct_answer"] == "Paris"
    assert json.loads(saved.loc["capital", "answer_options"]) == {}
    assert saved.loc["arithmetic", "correct_answer"] == "B"
    assert not list(project.results_dir.glob("operations/*/operation.json"))


def test_local_presets_are_editable_and_docker_substitution_is_explicit(launch_wizard):
    app, _ = launch_wizard
    app.radio(key="setup_mode").set_value("All settings").run(timeout=30)
    app.selectbox(key="create_provider").select("openai-compatible").run(timeout=30)
    for preset, port in (("lmstudio", 1234), ("llama_cpp", 9931), ("vllm", 8000), ("ollama", 11434)):
        app.selectbox(key="create_target_preset").select(preset).run(timeout=30)
        assert app.text_input(key="create_url").value == f"http://localhost:{port}/v1"
    app.text_input(key="create_url").set_value("http://127.0.0.1:19001/v1").run(timeout=30)
    assert app.text_input(key="create_url").value == "http://127.0.0.1:19001/v1"
    app.button(key="create_target_docker_host").click().run(timeout=30)
    assert app.text_input(key="create_url").value == "http://host.docker.internal:19001/v1"
    assert not app.exception


def test_media_preset_tracks_modality_and_restores_the_edited_setup(launch_wizard, monkeypatch):
    from chameleon.media.local import MODELS, ENDPOINT

    app, directory = launch_wizard
    app.radio(key="setup_mode").set_value("All settings").run(timeout=30)
    app.selectbox(key="create_provider").select("openai-compatible").run(timeout=30)
    assert app.number_input(key="new_variants").value == 10
    assert "Chameleon local media" not in app.selectbox(key="create_target_preset").options
    app.selectbox(key="new_modality").select("image").run(timeout=30)
    app.selectbox(key="create_target_preset").select("media").run(timeout=30)
    for modality, transform in (("image", "brightness"), ("audio", "gain"), ("video", "brightness")):
        if modality != "image":
            app.selectbox(key="new_modality").select(modality).run(timeout=30)
        assert not app.exception
        assert app.text_input(key="create_url").value == ENDPOINT
        assert app.text_input(key="create_model_openai-compatible").value == MODELS[modality]
        assert any('pip install "chameleon-eval[ui,local-media]"' in item.value for item in app.code)
        assert app.selectbox(key="new_axis").value == "media"
        assert app.selectbox(key="new_transform").value == transform
        assert app.number_input(key="new_variants").value == 1
    app.number_input(key="new_variants").set_value(10).run(timeout=30)
    app.text_input(key="create_url").set_value("http://localhost:9090/v1")
    app.selectbox(key="new_transform").select("blur").run(timeout=30)
    restored = start(directory, monkeypatch)
    assert not restored.error
    assert restored.selectbox(key="create_target_preset").value == "media"
    assert restored.text_input(key="create_url").value == "http://localhost:9090/v1"
    assert restored.selectbox(key="new_transform").value == "blur"
    assert restored.number_input(key="new_variants").value == 10
    restored.selectbox(key="new_axis").select("joint").run(timeout=30)
    assert any("separate text generator" in error.value for error in restored.error)
    assert restored.button(key="launch_submit").disabled


def test_numeric_question_only_accepts_named_index(launch_wizard):
    app, _ = launch_wizard
    app.radio(key="setup_mode").set_value("All settings").run(timeout=30)
    for modality in ("time_series", "sensor"):
        app.selectbox(key="new_modality").select(modality).run(timeout=30)
        app.selectbox(key="new_axis").select("question").run(timeout=30)
        parameters = app.text_area(key=f"new_parameters_{modality}_jitter")
        assert not parameters.disabled
        parameters.set_value('{"time_column":"timestamp"}').run(timeout=30)
        assert "timestamp" in app.text_area(key=f"new_parameters_{modality}_jitter").value
        assert not app.exception


def test_video_setup_without_ffmpeg_remains_editable(tmp_path, monkeypatch):
    from chameleon.storage import DraftStore

    questions = b"question_id,question,correct_answer,asset_path,invariants\nv1,Color?,Red,clip.mp4,Keep the color\n"
    DraftStore(tmp_path).save({"setup_mode": "All settings", "new_modality": "video",
        "new_project_name": "missing-tools", "new_axis": "media", "create_provider": "openai-compatible",
        "create_url": "http://localhost:8080/v1", "create_model_openai-compatible": "vision-model"},
        uploads=[{"slot": "questions", "name": "questions.csv", "data": questions},
                 {"slot": "assets", "name": "clip.mp4", "data": b"test"}])
    monkeypatch.setenv("PATH", "")
    app = start(tmp_path, monkeypatch)
    app.button(key="create_submit").click().run(timeout=30)
    assert not app.exception
    assert any("ffmpeg" in error.value.lower() for error in app.error)
    assert not (tmp_path / "missing-tools").exists()
    assert app.selectbox(key="new_modality").value == "video"
    assert not app.button(key="create_submit").disabled


def test_operation_transition_cleans_unmounted_keys_without_stale_widget_tree(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    import chameleon.operations

    connection = {"provider": "openai-compatible", "model": "fixture", "base_url": "http://localhost:8080/v1", "api_key_env": None}
    record = {"operation_id": "generation", "status": "needs_review", "stage": "generation",
              "configuration": connection, "progress": {}}
    monkeypatch.setattr(chameleon.operations, "operation_status", lambda *args, **kwargs: dict(record))
    script = '''
from pathlib import Path
from types import SimpleNamespace
import streamlit as st
from chameleon.ui import _operation_panel

class Kernel:
    def get_settings(self, project):
        return {"target": {"provider": "openai-compatible", "model": "fixture", "base_url": "http://localhost:8080/v1", "api_key_env": None}}
    def load_variants(self, project):
        raise ValueError("review pending")

project = SimpleNamespace(config=SimpleNamespace(project_name="transition"), project_dir=Path(PROJECT_DIRECTORY))
_operation_panel(st, Kernel(), project)
st.text_input("Outside operation", key="outside")
'''.replace("PROJECT_DIRECTORY", repr(str(tmp_path)))
    app = AppTest.from_string(script).run(timeout=30)
    key_field = next(item for item in app.text_input if item.label == "Operation API key")
    password_key = key_field.key
    assert password_key and password_key.startswith("operation_key_")
    key_field.set_value("fixture-transient-secret").run(timeout=30)
    assert app.session_state[password_key] == "fixture-transient-secret"
    # A fast worker can finish between complete app renders, skipping the active
    # UI state. The old fragment must not retain a now-cleaned password widget.
    record.update(operation_id="evaluation", status="completed", stage="evaluation")
    app.run(timeout=30)
    app.run(timeout=30)
    assert not app.exception
    assert not any(item.label == "Operation API key" for item in app.text_input)
    assert password_key not in app.session_state
    assert app.text_input(key="outside").value == ""


def test_launch_requires_current_probe_estimate_and_reviewed_configuration(launch_wizard, monkeypatch):
    app, directory = launch_wizard
    probes, launches = [], []

    def simulated_probe(connection, **kwargs):
        probes.append({"connection": dict(connection), "modality": kwargs["modality"]})
        return {"status": "connected", "signature": "simulated-receipt", "checked_at": "2026-01-01T00:00:00Z",
                "provider": connection["provider"], "model": connection["model"], "base_url": connection["base_url"],
                "request_message": "Reply with the word OK.", "response": "OK — simulated AppTest response",
                "latency_seconds": 0.01, "usage": {"input_tokens": 6, "output_tokens": 1},
                "usage_source": "provider_response"}

    def simulated_start(kernel, project, **kwargs):
        launches.append({"project": project.config.project_name, **kwargs})
        return {"operation_id": "simulated-operation"}

    monkeypatch.setattr("chameleon.preflight.check_connection", simulated_probe)
    monkeypatch.setattr("chameleon.operations.start_operation", simulated_start)
    add_reference(app)
    choose_local(app, "checked-launch")
    assert app.button(key="launch_submit").disabled
    app.button(key="cost_setup_calculate").click().run(timeout=30)
    assert app.button(key="launch_submit").disabled
    app.button(key="setup_check_target").click().run(timeout=30)
    assert len(probes) == 1
    assert any("OK — simulated AppTest response" in item.value for item in app.code)
    consent = next(item for item in app.checkbox if (item.key or "").startswith("setup_launch_consent_"))
    consent.check().run(timeout=30)
    assert not app.button(key="launch_submit").disabled
    # A changed destination/model must not reuse the old success or cost quote.
    app.text_input(key="create_model_openai-compatible").set_value("different-model").run(timeout=30)
    assert app.button(key="launch_submit").disabled
    assert any("stale" in item.value for item in app.warning)
    assert not (directory / "checked-launch").exists()
    app.button(key="setup_check_target").click().run(timeout=30)
    app.button(key="cost_setup_calculate").click().run(timeout=30)
    next(item for item in app.checkbox if (item.key or "").startswith("setup_launch_consent_")).check().run(timeout=30)
    app.button(key="launch_submit").click().run(timeout=30)
    assert not app.exception
    assert len(probes) == 2 and len(launches) == 1
    assert launches[0]["stage"] == "generation"
    assert launches[0]["model"] == "different-model"
    assert launches[0]["cost_estimate"]["target"]["requests"] == 2
    assert (directory / "checked-launch" / "original_data" / "questions.json").is_file()


def test_image_setup_probe_reads_staged_asset_without_requiring_persisted_hash(tmp_path, monkeypatch):
    import io
    import pandas as pd
    from PIL import Image
    from chameleon.storage import DraftStore

    image = io.BytesIO()
    Image.new("RGB", (12, 12), "red").save(image, format="PNG")
    questions = pd.DataFrame([{"question_id": "color", "question": "What color is this image?",
        "question_type": "reference_answer", "answer_options": "{}", "correct_answer": "red",
        "asset_path": "red.png", "invariants": "The image remains red."}]).to_csv(index=False).encode()
    DraftStore(tmp_path).save({"setup_step": 3, "setup_input_method": "Upload CSV", "new_modality": "image",
        "new_project_name": "image-probe", "create_provider": "openai-compatible", "create_url": "http://localhost:8080/v1",
        "create_model_openai-compatible": "simulated-vision", "create_same_generator": True,
        "new_variants": 1, "new_axis": "media"}, uploads=[
            {"slot": "questions", "name": "questions.csv", "data": questions},
            {"slot": "assets", "name": "red.png", "data": image.getvalue()}])
    observed = []

    class SimulatedVision:
        last_call = {"status": "completed", "usage": {"input_tokens": 13, "output_tokens": 1},
                     "usage_source": "provider_response"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def __call__(self, question, choices, assets):
            path = Path(assets[0]["path"])
            observed.append({"question": question, "choices": choices, "bytes": path.read_bytes(), "path": path})
            return "red"

    monkeypatch.setattr("chameleon.models.multimodal.create_multimodal_adapter", lambda **kwargs: SimulatedVision())
    app = start(tmp_path, monkeypatch)
    app.button(key="setup_check_target").click().run(timeout=30)
    assert not app.exception
    assert len(observed) == 1 and observed[0]["bytes"] == image.getvalue()
    assert observed[0]["choices"] == {}
    assert not observed[0]["path"].exists(), "Probe staging should be cleaned after the request."
    assert app.session_state["setup_receipt_target"]["receipt"]["status"] == "connected"
    assert not (tmp_path / "image-probe").exists()
