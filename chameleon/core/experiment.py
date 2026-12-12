"""Shared experiment settings and content-bound semantic review decisions."""

import hashlib
import json
import math
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from uuid import uuid4

import pandas as pd


REVIEW_FIELDS = ("semantic_review", "review_fingerprint", "reviewer", "review_reason", "reviewed_at")
INPUT_FIELDS = (
    "question_id", "question_type", "question_text", "distorted_question", "options_json", "answer", "miu",
    "distortion_id", "subject", "modality", "axis", "question_mu", "media_mu",
    "asset_path", "asset_sha256", "original_asset_path", "original_asset_sha256",
    "invariants", "transform", "provenance_json",
    "trial_index",
)


def variant_fingerprint(row):
    """Hash the evaluated input, not status labels that a CSV editor can change."""
    payload = {}
    for key in INPUT_FIELDS:
        if key not in row:
            continue
        value = row[key]
        if value is None or (not isinstance(value, (dict, list)) and pd.isna(value)):
            value = ""
        # Multiple choice was implicit in older checkpoints. Adding its
        # explicit default must not invalidate an otherwise unchanged review.
        # A reference-answer row still binds its distinct grading mode.
        if key == "question_type" and value in ("", "multiple_choice"):
            continue
        if key in ("miu", "question_mu", "media_mu"):
            value = float(value)
        elif key == "trial_index":
            try:
                number = Decimal(str(value))
            except InvalidOperation as exc:
                raise ValueError("trial_index must be a nonnegative integer.") from exc
            if isinstance(value, bool) or not number.is_finite() or number < 0 or number != number.to_integral_value():
                raise ValueError("trial_index must be a nonnegative integer.")
            value = int(number)
        elif key in ("options_json", "provenance_json") and isinstance(value, str) and value:
            value = json.loads(value)
        elif not isinstance(value, (dict, list)):
            value = str(value)
        payload[key] = value
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def validate_review_bindings(data, strict=False):
    """Invalidate approvals when input changes, including content hashes."""
    result = data.copy()
    for field in REVIEW_FIELDS:
        if field not in result:
            result[field] = "unreviewed" if field == "semantic_review" else ""
        result[field] = result[field].fillna("").astype(str)
    for index, row in result.iterrows():
        if float(row.miu) == 0:
            result.at[index, "semantic_review"] = "baseline"
            continue
        if row.semantic_review in ("approved", "rejected"):
            valid = (row.review_fingerprint == variant_fingerprint(row)
                     and bool(row.reviewer.strip()) and bool(row.review_reason.strip()))
            if not valid:
                if strict:
                    raise ValueError("Approve every variant through review: a decision is missing or belongs to changed input.")
                for field in REVIEW_FIELDS:
                    result.at[index, field] = "unreviewed" if field == "semantic_review" else ""
    return result


def write_variants_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        data.to_csv(temporary, index=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def normalize_experiment(modality, experiment=None):
    experiment = dict(experiment or {})
    if modality != "text":
        from chameleon.media.transforms import normalize_experiment as normalize_media
        return normalize_media(modality, experiment)
    allowed = {"axis", "transform", "seed", "parameters"}
    if set(experiment) - allowed:
        raise ValueError("Unknown experiment settings: " + ", ".join(sorted(set(experiment) - allowed)))
    if experiment.get("axis", "question") != "question":
        raise ValueError("Text benchmarks use the question distortion axis.")
    if experiment.get("transform", "paraphrase") != "paraphrase":
        raise ValueError("Text benchmarks use the paraphrase transform.")
    seed = experiment.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an integer between 0 and 2**32 - 1.")
    if experiment.get("parameters", {}) != {}:
        raise ValueError("Text paraphrasing currently uses fixed μ instructions; custom transform parameters are unsupported.")
    return {"axis": "question", "transform": "paraphrase", "seed": seed, "parameters": {}}


def normalize_connection(values, current=None, *, generator=False):
    from chameleon.models.providers import PROVIDER_SPECS, normalize_provider, provider_name, validate_endpoint
    values, current = dict(values or {}), dict(current or {})
    allowed = {"provider", "model", "base_url", "api_key_env"}
    if set(values) - allowed:
        raise ValueError("Connection settings accept provider, model, base_url and api_key_env. Keys belong in the environment or session.")
    selected = values.get("provider", current.get("provider", "openai"))
    selected = "mistral" if generator and selected == "mistral" else provider_name(selected)
    provider_requested_change = selected != current.get("provider", selected)
    url = values.get("base_url", None if provider_requested_change else current.get("base_url")) or None
    url = validate_endpoint(url)
    if selected == "mistral":
        if url:
            raise ValueError("Custom base URLs require the OpenAI-compatible provider. Native Mistral uses its own endpoint.")
        default_env = "MISTRAL_API_KEY"
    else:
        selected = normalize_provider(selected, url)
        default_env = PROVIDER_SPECS[selected]["api_key_env"]
    # Normalize first: openai + a custom URL resolves to openai-compatible.
    # A destination change must not inherit a credential intended for another
    # server, even when the user leaves the provider selector unchanged.
    provider_changed = selected != current.get("provider", selected)
    previous_url = validate_endpoint(current.get("base_url")) if current.get("base_url") else None
    destination_changed = provider_changed or url != previous_url
    model = values.get("model", "" if provider_changed else current.get("model", ""))
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Provide the exact model ID for each connection.")
    key_env = values.get("api_key_env", default_env if destination_changed else current.get("api_key_env", default_env)) or None
    if key_env is not None and (not isinstance(key_env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key_env)):
        raise ValueError("api_key_env is an environment variable name, never the secret value.")
    return {"provider": selected, "model": model.strip(), "base_url": url, "api_key_env": key_env}


def get_experiment_settings(project):
    config = project.get_user_config()
    distortion = config.get("distortion", {})
    levels = distortion.get("miu_values", project.config.distortion_config.miu_values)
    variants = distortion.get("distortions_per_question", project.config.distortion_config.distortions_per_question)
    levels, variants = validate_design(levels, variants)
    modality = getattr(project.config.modality, "value", project.config.modality)
    experiment = normalize_experiment(modality, config.get("experiment", {}))
    target = config.get("target_model", {})
    target = normalize_connection({
        "provider": target.get("provider", target.get("vendor", "openai")),
        "model": target.get("name", project.config.model_name),
        "base_url": target.get("base_url"),
        **({"api_key_env": target["api_key_env"]} if "api_key_env" in target else {}),
    })
    engine = distortion.get("engine", {})
    generator = normalize_connection({
        "provider": engine.get("provider", engine.get("vendor", project.config.distortion_config.engine.vendor)),
        "model": engine.get("model_name", project.config.distortion_config.engine.model_name),
        "base_url": engine.get("api_base_url", engine.get("base_url")),
        **({"api_key_env": engine["api_key_env_var"]} if "api_key_env_var" in engine else {}),
    }, generator=True)
    from chameleon.models.multimodal import normalize_transport_settings
    from chameleon.core.design import normalize_mu_generation, normalize_scoring
    transport = normalize_transport_settings(config.get("transport", {}))
    return {"modality": modality, "levels": levels, "variants": variants, **experiment,
            "generator": generator, "target": target, "transport": transport,
            "mu_generation": normalize_mu_generation(distortion.get("miu_generation"), levels=levels),
            "scoring": normalize_scoring(config.get("scoring"))}


def validate_design(levels, variants):
    if not isinstance(levels, (list, tuple)) or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1 for v in levels):
        raise ValueError("μ levels must be finite numbers between 0 and 1.")
    levels = sorted(set(float(v) for v in levels))
    if len(levels) < 2 or levels[0] != 0:
        raise ValueError("Include baseline μ=0 and at least one nonzero μ level.")
    if isinstance(variants, bool) or not isinstance(variants, int) or variants < 1:
        raise ValueError("Variants per nonzero μ must be an integer of at least 1.")
    return levels, variants
