"""Browser UI smoke tests and offline project/review boundaries."""

import io
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from chameleon.ui import create_benchmark_project, report_archive, validate_reviewed_variants


@pytest.fixture
def questions():
    return pd.DataFrame([{
        "question_id": "q1", "subject": "Math", "question": "What is two plus two?",
        "answer_options": '{"A":"3","B":"4"}', "correct_answer": "B",
    }])


def test_create_project_offline_does_not_store_credentials(tmp_path, questions, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "private-ui-test-value")
    project = create_benchmark_project(questions, "example", "test-model", tmp_path, [0.0, 1.0], 1)
    assert not (project.project_dir / ".env").exists()
    assert "private-ui-test-value" not in (project.project_dir / "config.yaml").read_text()
    assert project.get_user_config()["target_model"]["mode"] == "direct"


def test_variants_cannot_change_original_answers_or_choices(tmp_path, questions):
    project = create_benchmark_project(questions, "example", "test-model", tmp_path, [0.0, 1.0], 1)
    rows = pd.DataFrame([
        {"question_id": "q1", "question_text": "What is two plus two?",
         "distorted_question": text, "options_json": '{"A":"3","B":"4"}',
         "answer": "B", "miu": mu}
        for mu, text in [(0.0, "What is two plus two?"), (1.0, "Which number equals the sum of two and two?")]
    ])
    assert len(validate_reviewed_variants(project, rows)) == 2
    changed_answer = rows.assign(answer="A")
    with pytest.raises(ValueError, match="correct answer must remain unchanged"):
        validate_reviewed_variants(project, changed_answer)
    changed_choices = rows.assign(options_json='{"A":"4","B":"3"}')
    with pytest.raises(ValueError, match="answer choices must remain unchanged"):
        validate_reviewed_variants(project, changed_choices)


def test_report_archive_excludes_keys_and_unrelated_files(tmp_path):
    (tmp_path / "REPORT.md").write_text("Report")
    (tmp_path / "score.json").write_text(json.dumps({"chameleon_score": 75}))
    (tmp_path / ".env").write_text("SECRET=private")
    (tmp_path / "unrelated.txt").write_text("private")
    with zipfile.ZipFile(io.BytesIO(report_archive(tmp_path))) as bundle:
        assert set(bundle.namelist()) == {"REPORT.md", "score.json"}
        assert b"private" not in b"".join(bundle.read(name) for name in bundle.namelist())


def test_browser_startup_without_credentials(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    import chameleon.ui

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    monkeypatch.setattr(sys, "argv", ["ui.py", "--projects-dir", str(tmp_path)])
    app = AppTest.from_file(str(Path(chameleon.ui.__file__))).run(timeout=30)
    assert not app.exception
    assert any("Chameleon" in title.value for title in app.title)
    assert app.selectbox[0].options == ["Create a new project"]


def test_browser_existing_project_and_saved_report(tmp_path, questions, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    import chameleon.ui

    project = create_benchmark_project(questions, "example", "test-model", tmp_path, [0.0, 1.0], 1)
    report_dir = project.results_dir / "saved-run"
    report_dir.mkdir()
    (report_dir / "REPORT.md").write_text("# Saved benchmark\nChameleon Score: 75 / 100")
    monkeypatch.setattr(sys, "argv", ["ui.py", "--projects-dir", str(tmp_path)])
    app = AppTest.from_file(str(Path(chameleon.ui.__file__))).run(timeout=30)
    app.selectbox[0].select("example").run(timeout=30)
    assert not app.exception
    assert any("Saved benchmark" in item.value for item in app.markdown)


def test_browser_create_real_project_selects_it_and_reuses_provider(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    import chameleon.ui

    monkeypatch.setattr(sys, "argv", ["ui.py", "--projects-dir", str(tmp_path)])
    app = AppTest.from_file(str(Path(chameleon.ui.__file__))).run(timeout=30)
    assert not any("demo" in button.label.lower() for button in app.button)
    next(r for r in app.radio if r.label == "Add questions").set_value("Paste CSV").run(timeout=30)
    csv_text = 'question_id,question,answer_options,correct_answer\nq1,What is 2 plus 2?,"{""A"":""3"",""B"":""4""}",B\n'
    app.text_area(key="questions_csv").set_value(csv_text).run(timeout=30)
    app.text_input(key="new_project_name").set_value("real-benchmark")
    app.text_input(key="create_model_openai").set_value("my-target-model")
    app.button(key="create_submit").click().run(timeout=30)
    assert not app.exception
    assert app.selectbox(key="active_project").value == "real-benchmark"
    assert app.selectbox(key="generator_provider_real-benchmark").value == "openai"
    assert app.text_input(key="generator_model_real-benchmark_openai").value == "my-target-model"
    assert any("Generate or import variants" in warning.value for warning in app.warning)
    assert not any("No such file" in warning.value for warning in app.warning)


def test_browser_provider_switch_clears_connection_key_and_consent(tmp_path, questions, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    import chameleon.ui

    create_benchmark_project(questions, "example", "test-model", tmp_path, [0.0, 1.0], 1)
    monkeypatch.setattr(sys, "argv", ["ui.py", "--projects-dir", str(tmp_path)])
    app = AppTest.from_file(str(Path(chameleon.ui.__file__))).run(timeout=30)
    app.selectbox(key="active_project").select("example").run(timeout=30)
    app.text_input(key="target_key_example_openai_None").set_value("test-only-credential")
    app.checkbox(key="evaluation_consent_example_openai_None_test-model").check()
    app.selectbox(key="provider_example").select("anthropic").run(timeout=30)
    assert not app.exception
    assert app.text_input(key="target_key_example_anthropic_None").value == ""
    assert app.text_input(key="target_model_example_anthropic").value == ""
    assert not app.checkbox(key="evaluation_consent_example_anthropic_None_").value
