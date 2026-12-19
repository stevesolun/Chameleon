"""Explicit model probes shared by the wizard and terminal.

These are diagnostic requests, outside benchmark scores and token denominators.
Receipts contain the actual reply and measured usage, never credentials or truth.
"""

import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from chameleon.core.experiment import normalize_connection
from chameleon.media.local import ENDPOINT, MODELS, local_modality


LOCAL_SERVER_PRESETS = {
    "custom": {"label": "Custom OpenAI-compatible server", "base_url": ""},
    "lmstudio": {"label": "LM Studio", "base_url": "http://localhost:1234/v1"},
    "llama_cpp": {"label": "llama.cpp", "base_url": "http://localhost:9931/v1"},
    "vllm": {"label": "vLLM", "base_url": "http://localhost:8000/v1"},
    "ollama": {"label": "Ollama", "base_url": "http://localhost:11434/v1"},
    "media": {"label": "Chameleon local media", "base_url": ENDPOINT},
}
PROBE_MESSAGE = "Reply with the word OK."


def media_preset_model(modality, model=None, endpoint=None):
    """The bundled server loads exactly one contrastive model for this input."""
    if modality not in MODELS:
        raise ValueError("Chameleon local media requires image, audio or video. Choose a text model for text or numeric tables.")
    expected = MODELS[modality]
    if model is not None and model.strip() != expected:
        raise ValueError(f"Chameleon local media uses {expected} for {modality}. Choose a custom server for another model ID.")
    if not local_modality("openai-compatible", expected, endpoint or ENDPOINT):
        raise ValueError("Chameleon local media requires a loopback URL. Choose a custom server for a remote endpoint.")
    parsed = urlsplit(endpoint or ENDPOINT)
    if parsed.scheme != "http" or not parsed.port or parsed.path.rstrip("/") != "/v1":
        raise ValueError(f"Use an HTTP loopback URL with a port and /v1 for the bundled server, such as {ENDPOINT}.")
    return expected


def media_server_command(modality, endpoint):
    """Show how to start the selected server in a separate terminal."""
    port = urlsplit(endpoint).port
    command = f"python -m chameleon.media.server --modality {modality}"
    return command if port == urlsplit(ENDPOINT).port else f"{command} --port {port}"


def validate_media_connection(connection, modality, question_types=(), *, project=None):
    """Check all question types before probing a single row or starting a run."""
    from chameleon.models.multimodal import provider_capabilities
    provider = connection.get("provider", "openai")
    if modality != "text" and not provider_capabilities(provider).get(modality, {}).get("supported"):
        raise ValueError(
            f"Chameleon does not support this combination. The {provider} adapter does not implement {modality}."
        )
    if not local_modality(connection.get("provider"), connection.get("model"), connection.get("base_url")):
        return
    if modality == "text":
        raise ValueError("Chameleon local media cannot generate text. Use the asset-only axis (media) or configure a separate text generator.")
    media_preset_model(modality, connection["model"])
    if project is not None:
        from chameleon.core.datasets import load_project_questions
        question_types = load_project_questions(project).question_type
    if any(kind != "multiple_choice" for kind in question_types):
        raise ValueError("Chameleon local media requires multiple-choice questions. For reference answers, choose a generative model that accepts this modality.")


def save_connection_receipt(project, receipt, *, role="target"):
    """Retain a successful diagnostic separately from scored benchmark rows."""
    from chameleon.runs import _atomic_json
    if role not in {"target", "generator"} or not isinstance(receipt, dict) or receipt.get("status") != "connected":
        raise ValueError("Only a successful target or generator connection receipt can be saved.")
    allowed = {"status", "signature", "checked_at", "provider", "model", "base_url", "modality",
               "request_message", "response", "response_truncated", "latency_seconds", "usage", "usage_source", "note"}
    public = {key: value for key, value in receipt.items() if key in allowed}
    public["role"] = role
    directory = project.project_dir / "connection_checks"
    if directory.is_symlink() or directory.resolve().parent != project.project_dir.resolve():
        raise ValueError("Connection receipts must stay inside the project.")
    directory.mkdir(mode=0o700, exist_ok=True)
    path = directory / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8] + ".json")
    _atomic_json(path, public)
    return path


def build_plan(project, *, refresh_prices=False, token_assumptions=None, manual_rates=None, question_limit=5):
    """Show a complete saved experiment without making any model request."""
    from chameleon.core.datasets import load_project_questions, questions_document
    from chameleon.core.experiment import get_experiment_settings
    from chameleon.core.design import benchmark_plan
    from chameleon.models.pricing import estimate_project
    if question_limit is not None and (type(question_limit) is not int or question_limit < 0):
        raise ValueError("question_limit must be a nonnegative integer or None for all questions.")
    settings = get_experiment_settings(project)
    data = load_project_questions(project)
    document = questions_document(data)
    quote = estimate_project(project, refresh_prices=refresh_prices,
                             token_assumptions=token_assumptions, manual_rates=manual_rates)
    count = len(data)
    preview = document["questions"] if question_limit is None else document["questions"][:question_limit]
    return {"schema_version": "chameleon-launch-plan-v1", "project": project.config.project_name,
            "settings": settings, "question_count": count, "questions": preview,
            "questions_shown": len(preview), "question_schema": document["schema_version"],
            "request_plan": benchmark_plan(count, settings["levels"], settings["variants"]),
            "cost_estimate": quote, "validation": {"questions": "valid", "model_connection": "not_checked"},
            "warnings": list(quote.get("warnings", [])),
            "review_policy": "Generated variants require semantic review before target evaluation.",
            "reference_answer_matching": "Unicode NFC, case-insensitive and whitespace-normalized exact matching; punctuation and mathematical symbols are preserved."}


def _key(connection, supplied):
    if supplied is not None:
        if not isinstance(supplied, str):
            raise ValueError("API key must be text.")
        return supplied.strip()
    variable = connection.get("api_key_env")
    return (os.getenv(variable, "") if variable else "").strip()


def _sample_binding(sample, transport):
    if sample is None:
        return None
    if not isinstance(sample, dict):
        raise ValueError("A modality probe needs a structured sample.")
    # The caller may supply a full question record. Ground truth is deliberately
    # excluded from both the probe prompt and this public diagnostic binding.
    question, choices = sample.get("question"), sample.get("choices", {})
    if not isinstance(question, str) or not question.strip() or not isinstance(choices, dict):
        raise ValueError("A modality probe needs question text and a choices object.")
    assets = sample.get("assets", [])
    if isinstance(assets, (str, Path, dict)):
        assets = [assets]
    if not isinstance(assets, (list, tuple)) or len(assets) != 1:
        raise ValueError("A modality probe needs exactly one uploaded asset.")
    entry = assets[0]
    value = entry.get("path") if isinstance(entry, dict) else entry
    if not isinstance(value, (str, Path)) or not str(value).strip() or "://" in str(value):
        raise ValueError("Probe assets must be local files.")
    path = Path(value).expanduser()
    limit = transport["max_asset_bytes"]
    try:
        if not path.is_file() or path.stat().st_size > limit:
            raise ValueError("Probe asset is missing or exceeds the configured media byte limit.")
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as stream:
            while True:
                block = stream.read(min(1024 * 1024, limit + 1 - size))
                if not block:
                    break
                size += len(block)
                if size > limit:
                    raise ValueError("Probe asset exceeds the configured media byte limit.")
                digest.update(block)
        if size == 0:
            raise ValueError("Probe asset is empty.")
    except OSError:
        raise ValueError("Probe asset cannot be read.") from None
    if isinstance(entry, dict) and entry.get("sha256") is not None and entry["sha256"] != digest.hexdigest():
        raise ValueError("Probe asset changed after it was selected.")
    return {"question": question, "choices": choices,
            "asset_sha256": digest.hexdigest(), "asset_bytes": size,
            "asset_type": path.suffix.lower()}


def connection_signature(connection, *, api_key=None, modality="text", sample=None, transport=None):
    """Bind a successful check to its exact destination, key and input content.

    The key contributes only to the opaque digest, never to serialized receipts.
    Rebuilt temporary paths with identical bytes do not invalidate a media check.
    """
    from chameleon.models.multimodal import normalize_transport_settings, provider_capabilities
    connection = normalize_connection(connection)
    capabilities = provider_capabilities(connection["provider"])
    if modality not in capabilities or not capabilities[modality]["supported"]:
        raise ValueError("This provider adapter does not support the selected modality.")
    settings = normalize_transport_settings(transport)
    payload = {"version": 1, "connection": connection, "modality": modality,
               "credential_digest": hashlib.sha256(_key(connection, api_key).encode()).hexdigest(),
               "transport": settings, "sample": _sample_binding(sample, settings) if modality != "text" else None,
               "message": PROBE_MESSAGE if modality == "text" else "uploaded sample"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _safe_usage(telemetry):
    usage = {}
    for key, value in (telemetry.get("usage") or {}).items():
        if key not in {"input_tokens", "output_tokens", "total_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens"}:
            continue
        if not isinstance(value, bool) and isinstance(value, (float, int)) and math.isfinite(value) and value >= 0:
            usage[key] = value
    return usage


def check_connection(connection, *, api_key=None, modality="text", sample=None, transport=None,
                     timeout_seconds=30.0, max_output_tokens=32):
    """Send one real request and return a bounded, credential-free receipt.

    A nonempty reply demonstrates that this endpoint/model answered this request.
    It does not claim correctness or universal modality support. No automatic
    retries, discovery calls, model downloads, or benchmark requests occur here.
    """
    from chameleon.models.providers import create_target_adapter
    from chameleon.models.multimodal import create_multimodal_adapter
    from chameleon.models.usage import call_telemetry, validate_call_options
    connection = normalize_connection(connection)
    timeout_seconds, max_output_tokens = validate_call_options(timeout_seconds, max_output_tokens)
    question_types = ["reference_answer"] if isinstance(sample, dict) and not sample.get("choices") else []
    validate_media_connection(connection, modality, question_types)
    signature = connection_signature(connection, api_key=api_key, modality=modality, sample=sample, transport=transport)
    key = _key(connection, api_key)
    options = {"model": connection["model"], "provider": connection["provider"],
               "base_url": connection["base_url"], "api_key": key or None,
               "timeout_seconds": timeout_seconds, "max_output_tokens": max_output_tokens}
    # An explicitly selected environment name must not fall back to a different
    # provider's/default key merely because that variable is empty.
    if connection.get("api_key_env") and not key:
        raise ValueError("The selected API key environment variable is empty. Add a key before checking the connection.")
    started = time.perf_counter()
    try:
        if modality == "text":
            with create_target_adapter(**options) as adapter:
                response = adapter.complete([{"role": "user", "content": PROBE_MESSAGE}])
                telemetry = call_telemetry(adapter)
        else:
            if sample is None:
                raise ValueError("Add a question with an asset to test this modality.")
            with create_multimodal_adapter(**options, modality=modality, settings=transport) as adapter:
                response = adapter(sample["question"], sample.get("choices", {}), sample["assets"])
                telemetry = call_telemetry(adapter)
        if not isinstance(response, str) or not response.strip():
            raise ValueError("empty_response")
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        if status in (401, 403):
            message = "The provider rejected authentication or access. Check the selected key and model permissions."
        elif status == 429:
            message = "The provider rejected the request because of rate, token, credit or quota limits. Refill or wait for the reset, then check again."
        elif status == 404:
            message = "The selected model or API path was not found. Check the model ID and base URL, including /v1."
        elif local_modality(connection["provider"], connection["model"], connection["base_url"]) and (
                status in (400, 413) or isinstance(exc, ValueError) and str(exc) != "empty_response"):
            message = ("Check the local model, question length and asset format. Use multiple-choice questions "
                       "and files up to 8 MiB. Audio must be PCM WAV up to 10 seconds at 192 kHz or lower. "
                       "Video requires FFmpeg and ffprobe.")
        elif isinstance(exc, (TimeoutError,)) or "timeout" in type(exc).__name__.lower():
            message = "The model did not answer before the connection timeout. Check the server and loaded model, then retry."
        elif isinstance(exc, ImportError):
            message = "The selected provider adapter is not installed. Install Chameleon with its provider dependencies."
        elif isinstance(exc, ValueError) and str(exc) == "empty_response":
            message = "The model returned no text. Check that it supports this request and has enough output tokens."
        else:
            message = "The connection check failed. Check the server, model ID, endpoint and selected credentials."
        # Provider exception strings may contain secrets, URLs or request bodies.
        raise ValueError(message) from None
    # Detect asset or environment changes during the probe rather than issuing a
    # success receipt for a different request than the current setup represents.
    if signature != connection_signature(connection, api_key=api_key, modality=modality, sample=sample, transport=transport):
        raise ValueError("The connection or sample changed during the check. Check it again before launching.")
    safe_response = response.replace(key, "[redacted]") if key else response
    return {"status": "connected", "signature": signature,
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "provider": connection["provider"], "model": connection["model"],
            "base_url": connection["base_url"], "modality": modality,
            "request_message": PROBE_MESSAGE if modality == "text" else sample["question"],
            "response": safe_response[:4000], "response_truncated": len(safe_response) > 4000,
            "latency_seconds": time.perf_counter() - started,
            "usage": _safe_usage(telemetry), "usage_source": telemetry.get("usage_source", "unavailable"),
            "note": "Diagnostic request; excluded from benchmark scores and evaluation token totals. Hosted providers may charge for it."}
