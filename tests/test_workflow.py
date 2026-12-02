"""Workflow failures must not be reported as successful benchmark runs."""

import json
from pathlib import Path

import pandas as pd
import pytest

from chameleon.workflow import ChameleonWorkflow, WorkflowConfig


@pytest.fixture
def workflow(tmp_path):
    config = WorkflowConfig(
        project_name="example", project_dir=tmp_path / "example",
        miu_values=[0.0, 0.4], distortions_per_question=1,
        distortion_model="test-distorter", distortion_api_key="",
        target_model="test-target", target_api_key=None,
    )
    return ChameleonWorkflow(config)


def mock_ready_input(workflow, monkeypatch):
    workflow.config.skip_distortion = True
    monkeypatch.setattr(workflow, "_stage_prepare", lambda: {"status": "exists"})
    monkeypatch.setattr(workflow, "_stage_validate", lambda: {"invalid": 0})


def test_prepare_uses_canonical_aliases_and_preserves_ids(workflow):
    workflow.original_data_dir.mkdir()
    pd.DataFrame([{
        "q_id": "0001", "Question_Text": "What is two plus two?",
        "Options_JSON": '{"A":"3","B":"4"}', "Answer": "b",
    }]).to_csv(workflow.original_data_dir / "questions.csv", index=False)
    result = workflow._stage_prepare()
    assert result == {"status": "created", "rows": 2}
    data = pd.read_csv(workflow.distorted_data_dir / "preliminary_distortions.csv", keep_default_na=False, dtype=str)
    assert data["question_id"].tolist() == ["0001", "0001"]
    assert data["answer"].tolist() == ["B", "B"]
    assert data.iloc[0]["distorted_question"] == "What is two plus two?"
    assert data.iloc[1]["distorted_question"] == ""
    assert json.loads(data.iloc[0]["options_json"]) == {"A": "3", "B": "4"}


def test_missing_key_fails_instead_of_silently_skipping(workflow, monkeypatch):
    mock_ready_input(workflow, monkeypatch)
    workflow.config.skip_analysis = True
    result = workflow.run()
    assert result["status"] == "failed"
    assert "API key" in result["error"]


@pytest.mark.parametrize("response", [
    {"status": "error", "message": "Submission failed"},
    {"skipped": True, "reason": "openai_not_installed"},
    {"status": "cancelled", "message": "Cancelled"},
])
def test_failed_evaluation_response_stops_workflow(workflow, monkeypatch, response):
    mock_ready_input(workflow, monkeypatch)
    monkeypatch.setattr(workflow, "_stage_evaluate", lambda: response)
    monkeypatch.setattr(workflow, "_stage_analyze", lambda: pytest.fail("Analysis must not run"))
    result = workflow.run()
    assert result["status"] == "failed"
    assert "Evaluation did not complete" in result["error"]


def test_incomplete_distortion_stops_before_paid_evaluation(workflow, monkeypatch):
    monkeypatch.setattr(workflow, "_stage_prepare", lambda: {"status": "exists"})
    monkeypatch.setattr(workflow, "_stage_distort", lambda: {"status": "complete", "incomplete": 1})
    monkeypatch.setattr(workflow, "_stage_evaluate", lambda: pytest.fail("Must not evaluate"))
    assert workflow.run()["status"] == "failed"


def test_explicit_skip_flags_are_honored(workflow, monkeypatch):
    workflow.config.skip_distortion = True
    workflow.config.skip_evaluation = True
    workflow.config.skip_analysis = True
    for stage in ["prepare", "distort", "validate", "evaluate", "analyze"]:
        monkeypatch.setattr(workflow, f"_stage_{stage}", lambda: pytest.fail("Explicitly skipped"))
    result = workflow.run()
    assert result["status"] == "success"
    assert all(stage["skipped"] for stage in result["stages"].values())


def test_analysis_only_does_not_require_original_data(workflow, monkeypatch):
    workflow.config.skip_distortion = True
    workflow.config.skip_evaluation = True
    monkeypatch.setattr(workflow, "_stage_analyze", lambda: {"status": "complete"})
    assert workflow.run()["status"] == "success"


def test_validate_prefers_complete_data_over_empty_preliminary(workflow):
    data = pd.DataFrame([{
        "question_id": "q1", "question_text": "Which quantity is the sum of two and two?",
        "distorted_question": "Which quantity is the sum of two and two?", "miu": 0.0,
    }])
    data.to_csv(workflow.distorted_data_dir / "distortions_complete.csv", index=False)
    (workflow.distorted_data_dir / "preliminary_distortions.csv").write_text("stale")
    result = workflow._stage_validate()
    assert result["invalid"] == 0
    assert result["total"] == 0


def test_unscored_results_do_not_generate_report(workflow):
    pd.DataFrame([{
        "question_id": "q1", "miu": 0.0,
        "target_model_answer": "", "target_model_name": "test", "is_correct": "",
    }]).to_csv(workflow.results_dir / "results.csv", index=False)
    with pytest.raises(ValueError, match="No scored evaluation results"):
        workflow._stage_analyze()


def test_global_key_is_not_forwarded_to_custom_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "private-cloud-key")
    folder = tmp_path / "example"
    folder.mkdir()
    (folder / "config.yaml").write_text(
        "target_model:\n  name: local-model\n  mode: direct\n  base_url: http://localhost:8000/v1\n"
    )
    config = WorkflowConfig.from_project("example", str(tmp_path))
    assert config.target_api_key is None
    assert config.target_mode == "direct"
    assert config.target_provider == "openai-compatible"
    assert config.target_base_url == "http://localhost:8000/v1"


def test_direct_evaluation_uses_shared_helper_and_score_key(workflow, monkeypatch, tmp_path):
    from chameleon.evaluation import direct

    workflow.config.target_mode = "direct"
    score_file = tmp_path / "score.json"
    score_file.write_text(json.dumps({"chameleon_score": 0.75}))
    seen = {}

    def evaluate(project_dir, model, **kwargs):
        seen.update(project_dir=project_dir, model=model, **kwargs)
        return {"score": score_file}

    monkeypatch.setattr(direct, "run_direct_project", evaluate)
    result = workflow._stage_evaluate()
    assert result["status"] == "complete"
    assert seen["project_dir"] == workflow.config.project_dir
    assert seen["api_key"] is None
    score_file.write_text(json.dumps({"chameleon_score": None}))
    assert workflow._stage_evaluate()["status"] == "error"


@pytest.mark.parametrize("provider, key_name", [
    ("anthropic", "ANTHROPIC_API_KEY"), ("gemini", "GEMINI_API_KEY"),
    ("xai", "XAI_API_KEY"), ("openrouter", "OPENROUTER_API_KEY"),
])
def test_workflow_uses_only_selected_native_provider_key(tmp_path, monkeypatch, provider, key_name):
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-cloud-key")
    monkeypatch.setenv(key_name, "selected-provider-key")
    folder = tmp_path / "example"
    folder.mkdir()
    (folder / "config.yaml").write_text(
        f"target_model:\n  name: test-model\n  mode: direct\n  provider: {provider}\n"
    )
    config = WorkflowConfig.from_project("example", str(tmp_path))
    assert config.target_provider == provider
    assert config.target_api_key == "selected-provider-key"


def test_non_openai_batch_provider_rejected(workflow):
    workflow.config.target_provider = "anthropic"
    workflow.config.target_api_key = "fake-key"
    with pytest.raises(ValueError, match="requires direct mode"):
        workflow._stage_evaluate()


@pytest.mark.parametrize("provider, key_name", [
    ("anthropic", "ANTHROPIC_API_KEY"), ("gemini", "GEMINI_API_KEY"),
    ("xai", "XAI_API_KEY"), ("openrouter", "OPENROUTER_API_KEY"),
])
def test_distortion_config_uses_only_generator_provider_key(tmp_path, monkeypatch, provider, key_name):
    monkeypatch.setenv("MISTRAL_API_KEY", "unrelated-mistral-key")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai-key")
    monkeypatch.setenv(key_name, "generator-specific-key")
    folder = tmp_path / "example"
    folder.mkdir()
    (folder / "config.yaml").write_text(
        f"distortion:\n  engine:\n    provider: {provider}\n    model_name: generator-model\n"
    )
    config = WorkflowConfig.from_project("example", str(tmp_path))
    assert config.distortion_provider == provider
    assert config.distortion_api_key == "generator-specific-key"
    assert config.distortion_model == "generator-model"


def test_custom_distortion_server_never_borrows_cloud_key(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "private-openai-key")
    monkeypatch.setenv("MISTRAL_API_KEY", "private-mistral-key")
    folder = tmp_path / "example"
    folder.mkdir()
    (folder / "config.yaml").write_text(
        "distortion:\n  engine:\n    vendor: openai\n    model_name: local-model\n"
        "    api_base_url: http://localhost:1234/v1\n"
    )
    config = WorkflowConfig.from_project("example", str(tmp_path))
    assert config.distortion_provider == "openai-compatible"
    assert config.distortion_base_url == "http://localhost:1234/v1"
    assert config.distortion_api_key == ""


def test_generic_generator_dispatches_through_kernel_not_mistral(workflow, monkeypatch):
    from chameleon.kernel import BenchmarkKernel
    import chameleon.workflow as module

    workflow.config.distortion_vendor = "anthropic"
    workflow.config.distortion_model = "claude-generator"
    workflow.config.distortion_api_key = "claude-only-key"
    seen = {}

    def generate(self, project, **kwargs):
        seen.update(kwargs)
        seen["levels"] = project.config.distortion_config.miu_values
        return {"status": "complete", "incomplete": 0}

    monkeypatch.setattr(BenchmarkKernel, "generate_variants", generate)
    monkeypatch.setattr(module, "DistortionRunner", lambda *_: pytest.fail("Claude key must never reach Mistral"))
    assert workflow._stage_distort()["status"] == "complete"
    assert seen["provider"] == "anthropic"
    assert seen["api_key"] == "claude-only-key"
    assert seen["model"] == "claude-generator"
    assert seen["levels"] == workflow.config.miu_values
