import csv
import json
import os

import pytest
import yaml

from chameleon.cli.commands import main
from chameleon.core.project import Project
from chameleon.evaluation import direct
from chameleon.kernel import BenchmarkKernel


@pytest.fixture(autouse=True)
def offline_commands(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Onboarding commands must run without input or network connections")

    monkeypatch.setattr("builtins.input", unexpected)
    monkeypatch.setattr("socket.socket.connect", unexpected)


def _questions(path, *, question_id="001", answer="A"):
    with path.open("w", newline="", encoding="utf-8") as source:
        writer = csv.writer(source)
        writer.writerow(["id", "question_text", "options", "answer"])
        writer.writerow([question_id, "Which number is even?", '{"A": "2", "B": "3"}', answer])
    return path


def _init(source, base, *extra):
    return main([
        "init", "--name", "Pilot", "--model", "example-model",
        "--data", str(source), "--yes", "--projects-dir", str(base), *extra,
    ])


def test_scripted_init_normalizes_data_and_prints_custom_project_path(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "shell-test-secret")
    source = _questions(tmp_path / "pilot.csv")
    other = _questions(tmp_path / "other.csv", question_id="002")
    base = tmp_path / "projects with spaces"

    assert _init(source, base, "--data", str(other)) == 0
    project = base / "Pilot"
    config = yaml.safe_load((project / "config.yaml").read_text(encoding="utf-8"))
    assert config["target_model"]["name"] == "example-model"
    assert config["target_model"]["mode"] == "direct"
    assert config["distortion"]["miu_values"] == [index / 10 for index in range(11)]
    assert config["distortion"]["distortions_per_question"] == 10
    with (project / "original_data" / "questions.csv").open(encoding="utf-8") as saved:
        rows = list(csv.DictReader(saved))
    assert [row["question_id"] for row in rows] == ["001", "002"]
    assert rows[0]["correct_answer"] == "A"
    assert not (project / ".env").exists()
    output = capsys.readouterr().out
    assert "shell-test-secret" not in output
    assert "Planned evaluation rows 202" in output
    quote = '"' if os.name == "nt" else "'"
    assert f"chameleon validate --project Pilot --projects-dir {quote}{base}{quote}" in output

    assert main(["--projects-dir", str(base), "validate", "--project", "Pilot"]) == 0
    assert main(["validate", "--project", "Pilot", "--projects-dir", str(base)]) == 0
    assert main(["validate", "--data", str(source), "--data", str(other)]) == 0


def test_invalid_data_and_missing_options_leave_no_project(tmp_path, capsys):
    source = _questions(tmp_path / "invalid.csv", answer="C")
    base = tmp_path / "projects"
    assert main(["validate", "--data", str(source)]) == 1
    assert "Input validation failed" in capsys.readouterr().err
    assert _init(source, base) == 1
    assert not (base / "Pilot").exists()

    assert main(["init", "--yes", "--projects-dir", str(base)]) == 1
    assert "Provide --name, --model, --data with --yes" in capsys.readouterr().err


def test_init_preserves_existing_project_on_collision(tmp_path, capsys):
    source = _questions(tmp_path / "pilot.csv")
    base = tmp_path / "projects"
    assert _init(source, base) == 0
    config = base / "Pilot" / "config.yaml"
    previous = config.read_bytes()

    assert _init(source, base, "--miu", "0.4") == 1
    assert "Choose another --name" in capsys.readouterr().err
    assert config.read_bytes() == previous


def test_failed_config_write_rolls_back_project(tmp_path, monkeypatch, capsys):
    def failed_write(*args, **kwargs):
        raise PermissionError("write denied")

    monkeypatch.setattr(Project, "create_user_config", failed_write)
    source = _questions(tmp_path / "pilot.csv")
    base = tmp_path / "projects"
    assert _init(source, base) == 1
    assert "write denied" in capsys.readouterr().err
    assert not (base / "Pilot").exists()


def test_custom_miu_preserves_baseline_and_rejects_unbounded_range(tmp_path, capsys):
    source = _questions(tmp_path / "pilot.csv")
    base = tmp_path / "projects"
    assert _init(source, base, "--miu", "0-1:1e-20") == 1
    assert "representable list size" in capsys.readouterr().err
    assert _init(source, base, "--miu", "0.0") == 1
    assert "at least one nonzero μ" in capsys.readouterr().err

    assert _init(source, base, "--preset", "full", "--miu", "0.4,1.0", "--distortions-per-question", "3") == 0
    path = base / "Pilot" / "config.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert config["distortion"]["miu_values"] == [0.0, 0.4, 1.0]
    assert config["distortion"]["distortions_per_question"] == 3
    assert "μ=0.0 baseline included once" in capsys.readouterr().out


def test_doctor_reports_credential_presence_without_reading_values_into_environment(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    source = _questions(tmp_path / "pilot.csv")
    base = tmp_path / "projects"
    assert _init(source, base) == 0
    (base / "Pilot" / ".env").write_text("OPENAI_API_KEY=file-test-secret\n", encoding="utf-8")
    capsys.readouterr()

    assert main(["doctor", "--projects-dir", str(base), "--project", "Pilot"]) == 0
    output = capsys.readouterr().out
    assert "OPENAI_API_KEY set" in output
    assert "MISTRAL_API_KEY" not in output
    assert "file-test-secret" not in output
    assert "OPENAI_API_KEY" not in os.environ


def test_direct_evaluation_selects_custom_endpoint_and_routes_credentials(tmp_path, monkeypatch, capsys):
    source = _questions(tmp_path / "pilot.csv")
    base = tmp_path / "projects"
    assert _init(source, base, "--base-url", "http://localhost:11434/v1/") == 0
    project = base / "Pilot"
    evaluation = ["evaluate", "-p", "Pilot", "--projects-dir", str(base)]
    assert main(evaluation) == 1
    assert "Generate and review the paraphrases" in capsys.readouterr().err

    (project / "distorted_data" / "distortions_complete.csv").touch()
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-secret")
    monkeypatch.setenv("LOCAL_MODEL_API_KEY", "local-test-secret")
    calls = []

    def fake_run(self, project, model, base_url, api_key, progress_callback, provider, require_review, **kwargs):
        assert require_review is True
        calls.append((project.project_dir, model, base_url, api_key, provider))
        report = tmp_path / "REPORT.md"
        score = tmp_path / "score.json"
        score.write_text(json.dumps({"chameleon_score": 82.5}), encoding="utf-8")
        progress_callback(1, 1)
        return {"report": report, "score": score}

    monkeypatch.setattr(BenchmarkKernel, "evaluate", fake_run)
    assert main(evaluation) == 0
    assert main([*evaluation, "--model", "other-model", "--api-key-env", "LOCAL_MODEL_API_KEY"]) == 0
    assert calls == [
        (project, "example-model", "http://localhost:11434/v1", None, "openai-compatible"),
        (project, "other-model", "http://localhost:11434/v1", "local-test-secret", "openai-compatible"),
    ]
    output = capsys.readouterr().out
    assert "Chameleon Score 82.50 / 100" in output
    assert "openai-test-secret" not in output
    assert "local-test-secret" not in output


def test_scripted_batch_is_explicit_and_direct_rejects_multi_answer_data(tmp_path, capsys):
    source = _questions(tmp_path / "pilot.csv", answer="A, B")
    base = tmp_path / "projects"
    assert _init(source, base) == 1
    assert "requires one correct choice per question" in capsys.readouterr().err
    assert _init(source, base, "--evaluation-mode", "batch", "--preset", "full") == 0
    config = yaml.safe_load((base / "Pilot" / "config.yaml").read_text(encoding="utf-8"))
    assert config["target_model"]["mode"] == "batch"
    assert config["distortion"]["miu_values"] == [index / 10 for index in range(11)]


def test_native_provider_settings_and_credential_isolation(tmp_path, monkeypatch, capsys):
    source = _questions(tmp_path / "pilot.csv")
    base = tmp_path / "projects"
    assert _init(source, base, "--provider", "anthropic", "--api-key-env", "PILOT_TARGET_KEY") == 0
    project = base / "Pilot"
    target = yaml.safe_load((project / "config.yaml").read_text(encoding="utf-8"))["target_model"]
    assert target["provider"] == "anthropic"
    assert target["api_key_env"] == "PILOT_TARGET_KEY"
    assert not (project / ".env").exists()
    (project / "distorted_data" / "distortions_complete.csv").touch()

    monkeypatch.setenv("PILOT_TARGET_KEY", "project-test-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-secret")
    monkeypatch.setenv("XAI_API_KEY", "grok-test-secret")
    capsys.readouterr()
    assert main(["doctor", "-p", "Pilot", "--projects-dir", str(base)]) == 0
    output = capsys.readouterr().out
    assert "PILOT_TARGET_KEY set" in output
    assert "Anthropic" in output
    assert "OPENAI_API_KEY" not in output
    assert "project-test-secret" not in output

    calls = []

    def fake_run(self, project, model, base_url, api_key, progress_callback, provider, require_review, **kwargs):
        assert require_review is True
        calls.append((provider, model, base_url, api_key))
        report = tmp_path / "REPORT.md"
        score = tmp_path / "score.json"
        score.write_text(json.dumps({"chameleon_score": 90}), encoding="utf-8")
        return {"report": report, "score": score}

    monkeypatch.setattr(BenchmarkKernel, "evaluate", fake_run)
    evaluation = ["evaluate", "-p", "Pilot", "--projects-dir", str(base)]
    assert main(evaluation) == 0
    assert main([*evaluation, "--provider", "gemini", "--model", "gemini-example"]) == 0
    assert main([*evaluation, "--provider", "grok", "--model", "grok-example"]) == 0
    assert main([*evaluation, "--base-url", "http://localhost:11434/v1"]) == 0
    assert calls == [
        ("anthropic", "example-model", None, "project-test-secret"),
        ("gemini", "gemini-example", None, "gemini-test-secret"),
        ("xai", "grok-example", None, "grok-test-secret"),
        ("openai-compatible", "example-model", "http://localhost:11434/v1", None),
    ]
    assert "test-secret" not in capsys.readouterr().out


def test_init_rejects_native_provider_with_custom_endpoint_or_batch(tmp_path, capsys):
    source = _questions(tmp_path / "pilot.csv")
    base = tmp_path / "projects"
    assert _init(source, base, "--provider", "gemini", "--base-url", "https://example.org/v1") == 1
    assert "openai-compatible" in capsys.readouterr().err
    assert _init(source, base, "--provider", "openrouter", "--evaluation-mode", "batch") == 1
    assert "--evaluation-mode direct" in capsys.readouterr().err
    assert not (base / "Pilot").exists()


def test_distort_routes_selected_generation_provider_without_reusing_credentials(tmp_path, monkeypatch, capsys):
    source = _questions(tmp_path / "pilot.csv")
    base = tmp_path / "projects"
    assert _init(source, base, "--provider", "anthropic") == 0
    project = base / "Pilot"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "native-target-secret")
    monkeypatch.setenv("MISTRAL_API_KEY", "previous-generator-secret")
    monkeypatch.setenv("API_FOR_GENERATION", "chosen-generator-secret")

    calls = []

    def fake_generate(self, project, model, api_key, provider, base_url, progress_callback=None, event_callback=None):
        calls.append((model, api_key, provider, base_url))
        assert callable(event_callback)
        event_callback({"event": "run_completed", "kind": "generation", "status": "complete",
                        "run_id": "fixture-generation", "completed": 3, "total": 3, "failed": 0, "pending": 0})
        return {"status": "complete", "run_id": "fixture-generation"}

    monkeypatch.setattr(BenchmarkKernel, "generate_variants", fake_generate)
    distort = ["distort", "-p", "Pilot", "--projects-dir", str(base), "--yes"]
    assert main([*distort, "--provider", "gemini"]) == 1
    assert "Supply --model" in capsys.readouterr().err
    assert main([*distort, "--provider", "gemini", "--model", "gemini-rewriter", "--api-key-env", "API_FOR_GENERATION"]) == 0
    assert main([*distort, "--base-url", "http://localhost:11434/v1", "--model", "local-rewriter"]) == 0
    assert calls == [
        ("gemini-rewriter", "chosen-generator-secret", "gemini", None),
        ("local-rewriter", None, "openai-compatible", "http://localhost:11434/v1"),
    ]
    output = capsys.readouterr().out
    assert output.count("3/3 generated") == 2
    assert "secret" not in output
    settings = BenchmarkKernel(base).get_settings(BenchmarkKernel(base).load_project("Pilot"))
    assert settings["generator"] == {"provider": "openai-compatible", "model": "local-rewriter",
                                     "base_url": "http://localhost:11434/v1", "api_key_env": None}
    assert "secret" not in (project / "config.yaml").read_text(encoding="utf-8")
    assert not (project / ".env").exists()
