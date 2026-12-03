"""Regression tests for the bundled offline analysis demo."""

import socket

import pandas as pd
import pytest

from chameleon.core.project import Project
from chameleon.demo import run_demo


def test_demo_builds_paired_synthetic_report_offline(tmp_path, monkeypatch):
    def reject_connection(*args, **kwargs):
        pytest.fail("Demo attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", reject_connection)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    for key in ("MISTRAL_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    report = run_demo("sample", tmp_path)
    project_dir = tmp_path.resolve() / "sample"
    assert report == project_dir / "results" / "analysis" / "EXECUTIVE_REPORT.md"
    report_text = report.read_text(encoding="utf-8")
    assert "Synthetic Demo" in report_text
    assert "3 intensity levels" in report_text
    assert "Chameleon Score" in report_text
    assert Project.load(project_dir).config.distortion_config.miu_values == [0.0, 0.4, 1.0]

    original = pd.read_csv(project_dir / "original_data" / "demo_questions.csv").set_index("question_id")
    distorted = pd.read_csv(project_dir / "distorted_data" / "distortions_complete.csv")
    results = pd.read_csv(project_dir / "results" / "results.csv", keep_default_na=False)
    assert len(original) == 12
    assert len(distorted) == len(results) == 36
    assert results["composite_key"].is_unique
    assert set(results["data_source"]) == {"synthetic_demo"}
    assert set(results["question_id"]) == set(original.index)
    for question_id, rows in results.groupby("question_id"):
        question = original.loc[question_id]
        assert set(rows["miu"]) == {0.0, 0.4, 1.0}
        assert set(rows["question_text"]) == {question["question"]}
        assert set(rows["options_json"]) == {question["answer_options"]}
        assert set(rows["answer"]) == {question["correct_answer"]}
        assert rows.loc[rows["miu"] == 0, "distorted_question"].tolist() == [question["question"]]
        assert rows["distorted_question"].nunique() == 3

    accuracy = pd.read_csv(report.parent / "01_accuracy_by_miu.csv").set_index("miu")
    assert accuracy["n"].to_dict() == {0.0: 12, 0.4: 12, 1.0: 12}
    assert accuracy["accuracy"].to_dict() == pytest.approx({0.0: 10/12, 0.4: 8/12, 1.0: 5/12})
    assert (report.parent / "01_accuracy_by_miu.png").is_file()


def test_demo_refuses_to_overwrite(tmp_path):
    project_dir = tmp_path / "demo"
    project_dir.mkdir()
    existing = project_dir / "keep.txt"
    existing.write_text("existing project", encoding="utf-8")

    with pytest.raises(FileExistsError):
        run_demo(projects_dir=tmp_path)

    assert list(project_dir.iterdir()) == [existing]
    assert existing.read_text(encoding="utf-8") == "existing project"


def test_demo_rejects_path_as_name(tmp_path):
    with pytest.raises(ValueError, match="Project name"):
        run_demo("../demo", tmp_path / "projects")

    assert not (tmp_path / "demo").exists()
