"""Guided setup preserves input and validates each stage without model calls."""

import sys
from pathlib import Path

import pandas as pd
import pytest

from chameleon.kernel import BenchmarkKernel


@pytest.fixture
def wizard(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    import chameleon.ui
    monkeypatch.setattr(sys, "argv", ["ui.py", "--projects-dir", str(tmp_path)])
    app = AppTest.from_file(str(Path(chameleon.ui.__file__))).run(timeout=30)
    return app, tmp_path


def question_csv():
    return pd.DataFrame([{"question_id": "q1", "question": "What is 2 plus 2?",
        "answer_options": '{"A":"3","B":"4"}', "correct_answer": "B"}]).to_csv(index=False)


def paste(app, content):
    next(item for item in app.radio if item.label == "Add questions").set_value("Paste CSV").run(timeout=30)
    app.text_area(key="questions_csv").set_value(content).run(timeout=30)


def test_wizard_validates_steps_preserves_back_navigation_and_saves_separate_connections(wizard):
    app, directory = wizard
    assert app.radio(key="setup_mode").value == "Guided setup"
    assert app.button(key="setup_back").disabled
    assert app.button(key="create_submit").disabled
    app.button(key="setup_next").click().run(timeout=30)
    assert any("Upload or paste a valid" in item.value for item in app.error)
    paste(app, question_csv())
    app.text_input(key="new_project_name").set_value("guided").run(timeout=30)
    app.button(key="setup_next").click().run(timeout=30)
    assert app.session_state["setup_step"] == 1
    app.button(key="setup_next").click().run(timeout=30)
    assert app.session_state["setup_step"] == 1
    app.selectbox(key="create_provider").select("openai-compatible").run(timeout=30)
    app.text_input(key="create_url").set_value("http://localhost:8080/v1").run(timeout=30)
    app.text_input(key="create_model_openai-compatible").set_value("my-local-model").run(timeout=30)
    app.checkbox(key="create_same_generator").uncheck().run(timeout=30)
    app.selectbox(key="create_generator_provider").select("anthropic").run(timeout=30)
    app.text_input(key="create_generator_model_anthropic").set_value("my-rewriter").run(timeout=30)
    app.button(key="setup_back").click().run(timeout=30)
    assert app.text_area(key="questions_csv").value == question_csv()
    assert app.text_input(key="new_project_name").value == "guided"
    app.button(key="setup_next").click().run(timeout=30)
    assert app.text_input(key="create_model_openai-compatible").value == "my-local-model"
    assert app.text_input(key="create_generator_model_anthropic").value == "my-rewriter"
    app.button(key="setup_next").click().run(timeout=30)
    assert app.session_state["setup_step"] == 2
    app.radio(key="new_mu_preset").set_value("Custom μ grid").run(timeout=30)
    app.text_input(key="new_mu_values").set_value("0").run(timeout=30)
    app.button(key="setup_next").click().run(timeout=30)
    assert app.session_state["setup_step"] == 2
    app.text_input(key="new_mu_values").set_value("0.5,1").run(timeout=30)
    app.number_input(key="new_variants").set_value(2).run(timeout=30)
    app.button(key="setup_next").click().run(timeout=30)
    assert app.session_state["setup_step"] == 3
    assert any("1 × (1 + 2 × 2) = 5" in item.value for item in app.caption)
    app.button(key="cost_setup_calculate").click().run(timeout=30)
    quote = app.session_state["cost_setup_result"]["estimate"]
    assert quote["target"]["requests"] == 5
    assert quote["generator"]["requests"] == 4
    assert quote["total_estimated_cost"] is None
    assert not (directory / "guided").exists()
    app.button(key="create_submit").click().run(timeout=30)
    assert not app.exception
    assert app.selectbox(key="active_project").value == "guided"
    kernel = BenchmarkKernel(directory)
    saved = kernel.get_settings(kernel.load_project("guided"))
    assert saved["generator"]["provider"] == "anthropic"
    assert saved["generator"]["model"] == "my-rewriter"
    assert saved["target"]["provider"] == "openai-compatible"
    assert saved["target"]["model"] == "my-local-model"
    assert saved["levels"] == [0, .5, 1] and saved["variants"] == 2


def test_wizard_invalid_name_and_unsupported_native_modality_block_creation(wizard):
    app, directory = wizard
    paste(app, question_csv())
    app.text_input(key="new_project_name").set_value("../escape").run(timeout=30)
    app.button(key="setup_next").click().run(timeout=30)
    assert any("Project name must" in item.value for item in app.error)
    app.text_input(key="new_project_name").set_value("media").run(timeout=30)
    app.selectbox(key="new_modality").select("video").run(timeout=30)
    app.selectbox(key="create_provider").select("anthropic").run(timeout=30)
    app.text_input(key="create_model_anthropic").set_value("claude-fixture").run(timeout=30)
    app.radio(key="setup_mode").set_value("All settings").run(timeout=30)
    assert app.button(key="create_submit").disabled
    assert any("video" in item.value.lower() for item in app.warning)
    assert not (directory / "media").exists()
