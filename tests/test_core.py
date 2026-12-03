"""Behavioral tests for the current project and configuration API."""

from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from chameleon.core.config import ChameleonConfig
from chameleon.core.project import Project, list_projects
from chameleon.core.schemas import (
    BackendType,
    BatchResult,
    DistortionConfig,
    EvaluationRecord,
    Modality,
    ProjectConfig,
)


@pytest.fixture
def project(tmp_path):
    return Project.create(
        name="example",
        modality=Modality.TEXT,
        model_name="test-model",
        backend_type=BackendType.OPENAI,
        base_dir=tmp_path,
        description="A project used by offline tests",
        distortion_levels=[0.0, 0.4, 0.9],
        distortions_per_question=2,
    )


class TestSchemas:
    def test_project_config_round_trip(self, project):
        data = project.config.model_dump(mode="json")
        assert data["modality"] == "text"
        assert data["backend_type"] == "openai"
        restored = ProjectConfig.model_validate(data)
        assert restored == project.config
        assert restored.distortion_config.miu_values == [0.0, 0.4, 0.9]
        assert restored.distortion_config.distortions_per_question == 2

    def test_distortion_levels_sorted_and_deduplicated(self):
        assert DistortionConfig(miu_values=[0.9, 0.0, 0.4, 0.4]).miu_values == [0.0, 0.4, 0.9]

    @pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf")])
    def test_invalid_distortion_level_rejected(self, value):
        with pytest.raises(ValidationError):
            DistortionConfig(miu_values=[value])

    @pytest.mark.parametrize("count", [0, -1, True, 1.5])
    def test_invalid_variant_count_rejected(self, count):
        with pytest.raises(ValidationError):
            DistortionConfig(distortions_per_question=count)

    def test_large_variant_count_is_not_arbitrarily_capped(self):
        assert DistortionConfig(distortions_per_question=1001).distortions_per_question == 1001

    def test_batch_accuracy_excludes_unanswered_records(self):
        records = [
            EvaluationRecord(
                question_id=f"q{i}",
                miu=miu,
                distortion_index=0,
                original_question="What is 2 + 2?",
                distorted_question="What is 2 + 2?",
                correct_answer="B",
                is_correct=correct,
            )
            for i, (miu, correct) in enumerate([(0.0, True), (0.9, False), (0.9, None)])
        ]
        result = BatchResult(
            project_name="example", model_name="test-model", backend_type="dummy",
            total_questions=3, completed=2, failed=1, records=records,
        )
        assert result.accuracy() == 0.5
        assert result.accuracy_by_miu() == {0.0: 1.0, 0.9: 0.0}


class TestProject:
    def test_create_writes_structure_and_metadata(self, project):
        for subdir in Project.SUBDIRS:
            assert (project.project_dir / subdir).is_dir()
        assert (project.project_dir / Project.CONFIG_FILE).is_file()
        assert (project.project_dir / Project.README_FILE).is_file()
        assert ".env" in (project.project_dir / Project.GITIGNORE_FILE).read_text()
        assert project.config.description == "A project used by offline tests"

    def test_existing_project_is_not_overwritten(self, project):
        marker = project.original_data_dir / "keep.txt"
        marker.write_text("original data")
        with pytest.raises(FileExistsError):
            Project.create(
                name="example", modality=Modality.TEXT, model_name="other-model",
                backend_type=BackendType.OPENAI, base_dir=project.project_dir.parent,
            )
        assert marker.read_text() == "original data"
        assert Project.load(project.project_dir).config.model_name == "test-model"

    def test_load_restores_config(self, project):
        loaded = Project.load(project.project_dir)
        assert loaded.config.project_name == "example"
        assert loaded.config.model_name == "test-model"
        assert loaded.config.distortion_config.miu_values == [0.0, 0.4, 0.9]
        assert loaded.original_data_dir == project.original_data_dir

    def test_status_counts_real_files_only(self, project):
        (project.original_data_dir / "questions.csv").write_text("question\nExample\n")
        status = project.get_status()
        assert status["name"] == "example"
        assert status["exists"] is True
        assert status["files"]["original_data"] == {".csv": 1}
        assert status["files"]["results"] == {}

    def test_list_projects_includes_persisted_settings(self, project):
        projects = list_projects(project.project_dir.parent)
        assert [item["name"] for item in projects] == ["example"]
        assert projects[0]["config"]["model_name"] == "test-model"

    def test_list_missing_directory_is_empty(self, tmp_path):
        assert list_projects(tmp_path / "missing") == []

    @pytest.mark.parametrize("extension", ["csv", "json", "jsonl"])
    def test_results_round_trip(self, project, extension):
        expected = pd.DataFrame({"question_id": ["q1", "q2"], "is_correct": [True, False]})
        output = project.save_results(expected, f"answers.{extension}")
        assert output.is_file()
        pd.testing.assert_frame_equal(project.load_results(output.name), expected)

    def test_missing_input_explains_location(self, project):
        with pytest.raises(FileNotFoundError, match="No data files found"):
            project.load_original_data()

    def test_user_config_update_preserves_nested_values(self, project):
        project.create_user_config({"target_model": {"name": "first", "vendor": "openai"}})
        project.update_user_config({"target_model": {"name": "second"}})
        assert project.get_user_config() == {
            "target_model": {"name": "second", "vendor": "openai"}
        }


class TestConfig:
    def test_default_retry_settings(self):
        config = ChameleonConfig()
        assert config.default_batch_size == 50
        assert config.default_max_retries == 3

    def test_keys_loaded_from_environment_without_serializing_them(self, monkeypatch, tmp_path):
        monkeypatch.setenv("OPENAI_API_KEY", "private-test-openai-value")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "private-test-anthropic-value")
        config = ChameleonConfig(projects_dir=str(tmp_path / "projects"))
        assert isinstance(config.projects_dir, Path)
        assert config.openai_api_key == "private-test-openai-value"
        assert config.to_dict()["has_openai_key"] is True
        assert "private-test" not in repr(config.to_dict())
        destination = tmp_path / "config.yaml"
        config.save(destination)
        assert "private-test" not in destination.read_text()
        loaded = ChameleonConfig.load(destination)
        assert loaded.projects_dir == config.projects_dir
        assert loaded.default_batch_size == config.default_batch_size

    def test_missing_global_config_uses_defaults(self, tmp_path):
        config = ChameleonConfig.load(tmp_path / "missing.yaml")
        assert config.default_max_retries == 3
