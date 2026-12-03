"""Persistent wizard drafts and explicitly unlocked, scoped API credentials."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from chameleon.kernel import BenchmarkKernel
from chameleon.models.providers import TargetAdapter
from chameleon.storage import CredentialVault, DraftStore


def source():
    return pd.DataFrame([{"question_id": "q1", "question": "What is 2 plus 2?",
        "answer_options": '{"A":"3","B":"4"}', "correct_answer": "B"}])


def start(directory, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    import chameleon.ui
    monkeypatch.setattr(sys, "argv", ["ui.py", "--projects-dir", str(directory)])
    app = AppTest.from_file(str(Path(chameleon.ui.__file__))).run(timeout=30)
    assert not app.exception
    return app


def vault_unlock(app):
    return next(item for item in app.button if item.label in ("Unlock saved keys", "Create encrypted key vault"))


def vault_save(app):
    return next(item for item in app.button if item.label in ("Save API key", "Replace saved API key"))


def test_setup_draft_survives_new_session_and_discard_clears_saved_inputs(tmp_path, monkeypatch):
    app = start(tmp_path, monkeypatch)
    app.radio(key="setup_input_method").set_value("Paste CSV").run(timeout=30)
    app.text_area(key="questions_csv").set_value(source().to_csv(index=False)).run(timeout=30)
    app.text_input(key="new_project_name").set_value("persistent").run(timeout=30)
    app.button(key="setup_next").click().run(timeout=30)
    app.selectbox(key="create_provider").select("openai-compatible").run(timeout=30)
    app.text_input(key="create_model_openai-compatible").set_value("local-model").run(timeout=30)
    app.text_input(key="create_url").set_value("http://localhost:8080/v1").run(timeout=30)
    app.button(key="setup_next").click().run(timeout=30)
    app.radio(key="new_mu_preset").set_value("Random μ grid").run(timeout=30)
    app.number_input(key="new_mu_random_count").set_value(3).run(timeout=30)
    app.text_input(key="new_mu_random_seed").set_value("-17").run(timeout=30)
    app.number_input(key="new_variants").set_value(4).run(timeout=30)
    saved = DraftStore(tmp_path).load()
    assert saved["state"]["setup_step"] == 2
    assert saved["state"]["new_variants"] == 4
    assert saved["state"]["new_mu_random_seed"] == "-17"
    restored = start(tmp_path, monkeypatch)
    assert restored.session_state["setup_step"] == 2
    assert restored.text_area(key="questions_csv").value == source().to_csv(index=False)
    assert restored.text_input(key="create_model_openai-compatible").value == "local-model"
    assert restored.number_input(key="new_variants").value == 4
    assert restored.text_input(key="new_mu_random_seed").value == "-17"
    assert any("draft restored" in item.value.lower() for item in restored.info)
    restored.button(key="draft_discard").click().run(timeout=30)
    assert not restored.exception
    assert DraftStore(tmp_path).load() is None
    assert restored.text_input(key="new_project_name").value == "my_benchmark"
    assert next(item for item in restored.radio if item.label == "Add questions").value == "Upload CSV"


def test_stale_ui_draft_does_not_overwrite_another_session(tmp_path, monkeypatch):
    app = start(tmp_path, monkeypatch)
    app.text_input(key="new_project_name").set_value("first").run(timeout=30)
    store = DraftStore(tmp_path)
    saved = store.load()
    changed = dict(saved["state"], new_project_name="other-session", setup_input_method="Paste CSV", questions_csv=source().to_csv(index=False))
    store.save(changed, expected_revision=saved["revision"])
    app.number_input(key="new_variants").set_value(2).run(timeout=30)
    assert any("another session" in item.value for item in app.error)
    assert store.load()["state"]["new_project_name"] == "other-session"
    app.button(key="draft_reload").click().run(timeout=30)
    assert not app.exception
    assert app.text_input(key="new_project_name").value == "other-session"
    assert next(item for item in app.text_area if item.label == "Paste your questions CSV").value == source().to_csv(index=False)
    assert store.load()["state"]["questions_csv"] == source().to_csv(index=False)


@pytest.mark.parametrize("state", [{"setup_step": "oops"}, {"setup_step": 99}, {"new_variants": 0},
                                    {"new_modality": "unknown"}, {"create_provider": "unknown"}])
def test_invalid_saved_widget_values_leave_discard_reachable(tmp_path, monkeypatch, state):
    store = DraftStore(tmp_path)
    store.save(state)
    app = start(tmp_path, monkeypatch)
    assert any("unsupported value" in item.value for item in app.error)
    assert not app.button(key="draft_discard").disabled
    app.button(key="draft_discard").click().run(timeout=30)
    assert not app.exception
    assert store.load() is None


@pytest.mark.parametrize("damage", ["json", "upload"])
def test_damaged_draft_can_be_discarded_without_restarting_app(tmp_path, monkeypatch, damage):
    store = DraftStore(tmp_path)
    store.save({"new_project_name": "damaged"}, uploads=[{"slot": "questions", "name": "questions.csv", "data": source().to_csv(index=False).encode()}])
    if damage == "json":
        store.path.write_text("{incomplete", encoding="utf-8")
    else:
        next((store.root / "draft_uploads").iterdir()).unlink()
    app = start(tmp_path, monkeypatch)
    assert app.error
    assert not app.button(key="draft_discard").disabled
    app.button(key="draft_discard").click().run(timeout=30)
    assert not app.exception
    assert store.load() is None


def test_restored_uploaded_assets_are_validated_and_cleared_after_create(tmp_path, monkeypatch):
    import io
    from PIL import Image
    image = io.BytesIO()
    Image.new("RGB", (12, 12), "red").save(image, format="PNG")
    questions = source().assign(asset_path="red.png", invariants="Keep the red image visible.").to_csv(index=False).encode()
    store = DraftStore(tmp_path)
    store.save({"setup_step": 3, "setup_mode": "Guided setup", "setup_input_method": "Upload CSV",
        "new_modality": "image", "new_project_name": "restored-assets", "create_provider": "openai-compatible",
        "create_url": "http://localhost:8080/v1", "create_model_openai-compatible": "vision-model",
        "create_same_generator": True, "new_variants": 1, "new_axis": "media"},
        uploads=[{"slot": "questions", "name": "questions.csv", "data": questions},
                 {"slot": "assets", "name": "red.png", "data": image.getvalue()}])
    app = start(tmp_path, monkeypatch)
    assert any("Using saved questions file: questions.csv" in item.value for item in app.caption)
    assert any("Using saved assets: red.png" in item.value for item in app.caption)
    app.button(key="create_submit").click().run(timeout=30)
    assert not app.exception
    assert app.selectbox(key="active_project").value == "restored-assets"
    assert store.load() is None
    project = BenchmarkKernel(tmp_path).load_project("restored-assets")
    assert (project.original_data_dir / "questions.csv").is_file()


def test_vault_ui_confirmation_scope_key_use_lock_replace_and_delete(tmp_path, monkeypatch):
    import chameleon.models.providers
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    kernel = BenchmarkKernel(tmp_path)
    kernel.create_project(source(), "vault-project", "fixture-model", [0, 1], 1)
    calls = []
    def adapter(*args, **kwargs):
        calls.append(kwargs)
        return TargetAdapter({}, complete_fn=lambda messages: "OK")
    monkeypatch.setattr(chameleon.models.providers, "create_target_adapter", adapter)
    app = start(tmp_path, monkeypatch)
    app.selectbox(key="active_project").select("vault-project").run(timeout=30)
    passphrase, secret = "fixture vault passphrase 123", "fixture-saved-api-key"
    # Form values are submitted together, exactly as the browser does. Calling
    # run() on each field would force an unrelated script rerun before submit.
    app.text_input(key="vault_passphrase").set_value(passphrase)
    app.text_input(key="vault_passphrase_confirm").set_value("different phrase 123")
    vault_unlock(app).click().run(timeout=30)
    assert any("do not match" in item.value for item in app.error)
    assert not CredentialVault(tmp_path).exists()
    app.text_input(key="vault_passphrase_confirm").set_value(passphrase)
    vault_unlock(app).click().run(timeout=30)
    assert app.session_state["vault_passphrase"] == ""
    next(item for item in app.text_input if item.label == "API key to save").set_value("unsaved-native-key")
    app.selectbox(key="vault_provider").select("anthropic").run(timeout=30)
    assert next(item for item in app.text_input if item.label == "API key to save").value == ""
    vault_save(app).click().run(timeout=30)
    assert any("nonempty API key" in item.value for item in app.error)
    app.selectbox(key="vault_provider").select("openai").run(timeout=30)
    next(item for item in app.text_input if item.label == "API key to save").set_value(secret)
    vault_save(app).click().run(timeout=30)
    assert next(item for item in app.text_input if item.label == "API key to save").value == ""
    app.button(key="test_connection").click().run(timeout=30)
    assert calls[-1]["api_key"] == secret
    for path in (tmp_path / ".chameleon").rglob("*"):
        if path.is_file():
            assert secret.encode() not in path.read_bytes()
            assert passphrase.encode() not in path.read_bytes()
    app.text_input(key="target_key_vault-project_openai_None").set_value("temporary-typed-key").run(timeout=30)
    app.checkbox(key="evaluation_consent_vault-project_openai_None_fixture-model").check().run(timeout=30)
    app.button(key="vault_lock").click().run(timeout=30)
    assert app.text_input(key="target_key_vault-project_openai_None_reset1").value == ""
    assert not app.checkbox(key="evaluation_consent_vault-project_openai_None_fixture-model_reset1").value
    assert "_vault_session" not in app.session_state
    app = start(tmp_path, monkeypatch)
    assert vault_unlock(app).label == "Unlock saved keys"
    app.text_input(key="vault_passphrase").set_value("wrong passphrase 123")
    vault_unlock(app).click().run(timeout=30)
    assert any("Unable to unlock" in item.value for item in app.error)
    app.text_input(key="vault_passphrase").set_value(passphrase)
    vault_unlock(app).click().run(timeout=30)
    app.selectbox(key="vault_provider").select("anthropic").run(timeout=30)
    assert app.button(key="vault_delete").disabled
    app.selectbox(key="vault_provider").select("openai").run(timeout=30)
    next(item for item in app.text_input if item.label == "API key to save").set_value("replacement-key")
    vault_save(app).click().run(timeout=30)
    app.button(key="vault_delete").click().run(timeout=30)
    assert app.button(key="vault_delete").disabled
    with pytest.raises(KeyError):
        _ = (DraftStore(tmp_path).load() or {"state": {}})["state"]["vault_passphrase"]
