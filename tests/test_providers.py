"""Provider routing, dependency isolation, and credentials stay separate from scoring."""

import json
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from chameleon.benchmark import write_benchmark_report
from chameleon.evaluation.direct import evaluate_dataframe
from chameleon.models.providers import (
    PROVIDER_SPECS,
    create_target_adapter,
    get_provider_api_key,
    normalize_provider,
)


def _response(text="B"):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def _variants():
    return pd.DataFrame([
        {"question_id": "q1", "question_text": "What is 1 + 1?",
         "distorted_question": text, "miu": miu,
         "options_json": '{"A":"1","B":"2"}', "answer": "B", "semantic_review": "approved"}
        for text, miu in [("What is 1 + 1?", 0), ("Add one and one. What is the total?", 1)]
    ])


@pytest.mark.parametrize("provider,model,prefixed,env", [
    ("anthropic", "claude-user-model", "anthropic/claude-user-model", "ANTHROPIC_API_KEY"),
    ("mistral", "mistral-user-model", "mistral/mistral-user-model", "MISTRAL_API_KEY"),
    ("gemini", "gemini-user-model", "gemini/gemini-user-model", "GEMINI_API_KEY"),
    ("xai", "grok-user-model", "xai/grok-user-model", "XAI_API_KEY"),
    ("openrouter", "anthropic/claude-user-model", "openrouter/anthropic/claude-user-model", "OPENROUTER_API_KEY"),
])
def test_native_provider_routes_only_its_key_and_uses_identical_questions(monkeypatch, provider, model, prefixed, env):
    calls = []
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=lambda **kwargs: calls.append(kwargs) or _response()))
    monkeypatch.setenv("OPENAI_API_KEY", "wrong-provider-secret")
    monkeypatch.setenv(env, "selected-provider-secret")
    adapter = create_target_adapter(model, provider=provider)
    assert calls == []  # Construction does not discover or call models.
    assert adapter("Question?", {"A": "first", "B": "second"}) == "B"
    call = calls[0]
    assert call["model"] == prefixed
    assert "custom_llm_provider" not in call
    assert call["api_key"] == "selected-provider-secret"
    assert call["num_retries"] == call["max_retries"] == 0
    assert call["fallbacks"] == []
    assert call["caching"] is False
    assert "temperature" not in call
    assert "answer" not in call
    assert call["messages"][1]["content"] == "Question?\n\nA: first\nB: second"
    assert "secret" not in json.dumps(adapter.metadata)


def test_routing_prefix_is_not_duplicated(monkeypatch):
    captured = []
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=lambda **kwargs: captured.append(kwargs) or _response()))
    adapter = create_target_adapter("gemini/custom-model", provider="gemini", api_key="explicit")
    adapter.complete([{"role": "user", "content": "Rewrite this question."}])
    assert captured[0]["model"] == "gemini/custom-model"


def test_missing_native_key_never_falls_back_to_openai(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "never-forward")
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        create_target_adapter("claude-custom", provider="anthropic")


def test_custom_endpoint_and_exact_model_are_passed_to_existing_sdk(monkeypatch):
    captured = {}

    class Client:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            captured["request"] = kwargs
            return _response()

        def close(self):
            captured["closed"] = True

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=Client))
    monkeypatch.setenv("OPENAI_API_KEY", "do-not-forward")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unselected.example/v1")
    with create_target_adapter("owner/local-model:quant", provider="openai-compatible", base_url="http://localhost:1234/v1") as adapter:
        adapter("Q", {"A": "one", "B": "two"})
    assert captured["base_url"] == "http://localhost:1234/v1"
    assert captured["api_key"] == "not-required"
    assert captured["request"]["model"] == "owner/local-model:quant"
    assert captured["closed"]


def test_native_openai_has_explicit_destination(monkeypatch):
    captured = {}

    class Client:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: _response()))

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=Client))
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unselected.example/v1")
    adapter = create_target_adapter("exact-model", api_key="selected")
    assert captured["base_url"] == "https://api.openai.com/v1"
    adapter.close()


@pytest.mark.parametrize("provider", ["anthropic", "mistral", "gemini", "xai", "openrouter", "python"])
def test_native_provider_rejects_unselected_custom_destination(provider):
    with pytest.raises(ValueError, match="Custom base URLs"):
        normalize_provider(provider, "https://custom.example/v1")


def test_provider_selection_and_legacy_compatibility():
    assert normalize_provider("grok") == "xai"
    assert normalize_provider("openai", "http://localhost:8000/v1") == "openai-compatible"
    assert PROVIDER_SPECS["gemini"]["api_key_env"] == "GEMINI_API_KEY"
    with pytest.raises(ValueError, match="base_url"):
        normalize_provider("openai-compatible")
    with pytest.raises(ValueError, match="Unknown provider"):
        normalize_provider("not-a-provider")


def test_python_adapter_does_not_import_network_clients(monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", None)
    monkeypatch.setitem(sys.modules, "litellm", None)
    received = []
    adapter = create_target_adapter("local-python", provider="python", answer_fn=lambda question, options: received.append((question, options)) or "A")
    assert adapter("Q", {"A": "one", "B": "two"}) == "A"
    assert received == [("Q", {"A": "one", "B": "two"})]
    with pytest.raises(ValueError, match="requires answer_fn"):
        create_target_adapter("local-python", provider="python")


def test_provider_dependency_error_is_actionable(monkeypatch):
    monkeypatch.setitem(sys.modules, "litellm", None)
    with pytest.raises(ImportError, match="providers"):
        create_target_adapter("claude-custom", provider="anthropic", api_key="explicit")


def test_native_provider_uses_same_score_and_export_schema(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=lambda **kwargs: _response()))
    results = evaluate_dataframe(_variants(), model="gemini-custom", provider="gemini", api_key="do-not-save")
    assert results["is_correct"].all()
    assert results["target_provider"].eq("gemini").all()
    assert results["routed_model"].eq("gemini/gemini-custom").all()
    paths = write_benchmark_report(results, tmp_path)
    summary = json.loads(paths["score"].read_text())
    assert summary["chameleon_score"] == 100
    assert summary["run_metadata"]["provider"] == "gemini"
    assert "do-not-save" not in paths["results"].read_text()
    assert "do-not-save" not in paths["score"].read_text()
    loaded = pd.read_csv(paths["results"], keep_default_na=False)
    write_benchmark_report(loaded, tmp_path)
    assert json.loads(paths["score"].read_text())["run_metadata"]["provider"] == "gemini"


@pytest.mark.parametrize("provider,model", [
    ("anthropic", "claude-test-model"),
    ("mistral", "mistral-test-model"),
    ("gemini", "gemini-test-model"),
    ("xai", "grok-test-model"),
    ("openrouter", "anthropic/claude-test-model"),
])
def test_installed_litellm_accepts_adapter_call_without_provider_requests(monkeypatch, provider, model):
    """Exercise the real optional dependency's routing/parameter handling in CI."""
    litellm = pytest.importorskip("litellm")
    routed_model = PROVIDER_SPECS[provider]["model_prefix"] + model
    resolved = litellm.get_llm_provider(model=routed_model, api_key="offline-test-key")
    assert resolved[0] == model  # Strip only the routing prefix, preserving nested slugs.
    assert resolved[1] == provider
    original_completion = litellm.completion

    def offline_completion(**kwargs):
        return original_completion(**kwargs, mock_response="B")

    monkeypatch.setattr(litellm, "completion", offline_completion)
    with create_target_adapter(model, provider=provider, api_key="offline-test-key") as adapter:
        assert adapter("Question?", {"A": "first", "B": "second"}) == "B"
