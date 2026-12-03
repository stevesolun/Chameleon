"""Explicit live catalog refresh and assumption-based pre-run estimates.

OpenRouter prices come from its public model catalog. Native-provider prices
come from LiteLLM's maintained catalog, which is identified as a third-party
source, not a provider quote or an invoice. No fuzzy model matching is used.
"""

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
import urllib.request

from chameleon.models.providers import provider_name


CATALOGS = {
    "openrouter": "https://openrouter.ai/api/v1/models",
    "litellm": "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json",
}
DEFAULT_TOKEN_ASSUMPTIONS = {
    "target": {"input_tokens": 512, "output_tokens": 32},
    "generator": {"input_tokens": 512, "output_tokens": 128},
}
MAX_CACHE_AGE_SECONDS = 86400
MAX_CATALOG_BYTES = 20 * 1024 * 1024


def _nonnegative(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite nonnegative number.")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite nonnegative number.") from exc
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f"{name} must be a finite nonnegative number.")
    return parsed


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(payload, stream, ensure_ascii=False, allow_nan=False)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_catalog(name, cache_dir, *, refresh=False):
    """Read a dated cache; only an explicit refresh makes a network request."""
    if name not in CATALOGS:
        raise ValueError("Unknown pricing catalog.")
    path = Path(cache_dir) / (name + ".json") if cache_dir is not None else None
    cached = None
    try:
        cached = json.loads(path.read_text(encoding="utf-8")) if path is not None else None
        if cached.get("source_url") != CATALOGS[name] or not isinstance(cached.get("data"), dict):
            cached = None
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    error = None
    if refresh:
        try:
            request = urllib.request.Request(CATALOGS[name], headers={"User-Agent": "chameleon-eval-pricing"})
            with urllib.request.urlopen(request, timeout=12) as response:
                raw = response.read(MAX_CATALOG_BYTES + 1)
            if len(raw) > MAX_CATALOG_BYTES:
                raise ValueError("Pricing catalog exceeded its download limit.")
            data = json.loads(raw)
            if not isinstance(data, dict) or (name == "openrouter" and not isinstance(data.get("data"), list)):
                raise ValueError("Pricing catalog has an unsupported schema.")
            cached = {"source_url": CATALOGS[name], "retrieved_at": datetime.now(timezone.utc).isoformat(),
                      "currency": "USD", "data": data}
            if path is not None:
                _write_json(path, cached)
        except (OSError, ValueError, TimeoutError) as exc:
            # A URL/SDK diagnostic can contain credentials. Only a safe class
            # name is surfaced; the fixed public source is supplied separately.
            error = type(exc).__name__
    result = dict(cached or {"source_url": CATALOGS[name], "retrieved_at": None, "currency": "USD", "data": {}})
    try:
        age = max(0.0, (datetime.now(timezone.utc) - datetime.fromisoformat(result["retrieved_at"])).total_seconds())
    except (ValueError, TypeError):
        age = None
    result.update(catalog=name, age_seconds=age, stale=age is None or age > MAX_CACHE_AGE_SECONDS,
                  refresh_requested=bool(refresh), refresh_error=error)
    return result


def lookup_price(provider, model, catalog=None, *, manual=None):
    """Return unknown rather than substituting a different model or provider."""
    provider = "mistral" if provider == "mistral" else provider_name(provider)
    result = {"status": "unknown", "provider": provider, "model": model, "currency": "USD",
              "input_per_million": None, "output_per_million": None, "request_cost": 0.0,
              "source_url": None, "retrieved_at": None, "age_seconds": None, "stale": False,
              "refresh_error": None, "note": "No matched price. Unknown cost is not zero."}
    if manual is not None:
        if not isinstance(manual, dict) or set(manual) - {"input_per_million", "output_per_million", "currency"}:
            raise ValueError("Manual rates need input_per_million, output_per_million, and optional USD currency.")
        if manual.get("currency", "USD") != "USD":
            raise ValueError("Manual pricing currently requires USD; no implicit exchange rate is used.")
        result.update(status="manual", input_per_million=_nonnegative(manual.get("input_per_million"), "Input rate"),
                      output_per_million=_nonnegative(manual.get("output_per_million"), "Output rate"),
                      source_url="manual override", retrieved_at=datetime.now(timezone.utc).isoformat(),
                      note="User-supplied rates. A zero API rate does not estimate electricity or hardware costs.")
        return result
    if provider in {"python", "openai-compatible"}:
        result["note"] = "Local/custom endpoint API pricing is unknown. Set explicit manual rates, including zero if appropriate; hardware and electricity are excluded."
        return result
    if not catalog:
        return result
    result.update({name: catalog.get(name) for name in ("source_url", "retrieved_at", "age_seconds", "stale", "refresh_error")})
    entry = None
    if provider == "openrouter" and catalog.get("catalog") == "openrouter":
        slug = model[len("openrouter/"):] if model.startswith("openrouter/") else model
        matches = [item for item in catalog.get("data", {}).get("data", []) if item.get("id") == slug]
        if len(matches) == 1:
            entry = matches[0].get("pricing", {})
            rates = (entry.get("prompt"), entry.get("completion"))
            result["note"] = "OpenRouter public catalog base token prices. Provider routing, context tiers and media-specific charges may change actual cost."
            result["catalog_model"] = slug
    elif provider != "openrouter" and catalog.get("catalog") == "litellm":
        prefix = provider + "/"
        bare = model[len(prefix):] if model.startswith(prefix) else model
        candidates = (model, bare, prefix + bare)
        data = catalog.get("data", {})
        for key in dict.fromkeys(candidates):
            candidate = data.get(key)
            if isinstance(candidate, dict) and candidate.get("litellm_provider") == provider:
                entry = candidate
                rates = (entry.get("input_cost_per_token"), entry.get("output_cost_per_token"))
                result["catalog_model"] = key
                result["note"] = "LiteLLM maintained third-party catalog, not an official provider quote. Base token prices exclude context tiers, caching, batch discounts and other charges."
                break
    if entry is not None:
        try:
            incoming = _nonnegative(rates[0], "Catalog input rate") * 1_000_000
            outgoing = _nonnegative(rates[1], "Catalog output rate") * 1_000_000
            request_cost = _nonnegative(entry.get("request", 0), "Catalog request rate") if provider == "openrouter" else 0.0
        except ValueError:
            result["note"] = "The exact model was found but its rates are missing or unsupported; no price was guessed."
        else:
            result.update(status="cached_stale" if result["stale"] else "catalog", input_per_million=incoming,
                          output_per_million=outgoing, request_cost=request_cost)
    return result


def estimate_project(project, *, refresh_prices=False, token_assumptions=None, manual_rates=None, connection_overrides=None):
    """Estimate target and generator separately; token counts are assumptions.

    No model request is made. Public catalog fetches happen only when explicitly
    requested. Multimodal tokens cannot be inferred reliably from asset bytes.
    """
    from chameleon.core.experiment import get_experiment_settings
    from chameleon.core.datasets import load_original_files

    originals = load_original_files(sorted(project.original_data_dir.glob("*.csv")))
    return estimate_design(len(originals), get_experiment_settings(project), refresh_prices=refresh_prices,
                           token_assumptions=token_assumptions, manual_rates=manual_rates,
                           connection_overrides=connection_overrides, cache_dir=project.project_dir / "pricing")


def estimate_design(question_count, settings, *, refresh_prices=False, token_assumptions=None,
                    manual_rates=None, cache_dir=None, connection_overrides=None):
    """Quote an unsaved experiment without creating a project or model requests.

    With no cache directory, an explicitly requested public catalog refresh is
    kept in memory only. Settings use the same shape as kernel.get_settings().
    """
    from chameleon.core.experiment import normalize_connection
    from chameleon.core.design import benchmark_plan
    from chameleon.distortion.generator import MAX_ATTEMPTS

    required = {"levels", "variants", "modality", "axis", "target", "generator"}
    if not isinstance(settings, dict) or required - settings.keys():
        raise ValueError("Estimate settings require levels, variants, modality, axis, target and generator.")
    if settings["modality"] not in {"text", "image", "audio", "video", "time_series", "sensor"}:
        raise ValueError("Choose a supported modality before calculating costs.")
    if settings["axis"] not in {"question", "media", "joint"} or (settings["modality"] == "text" and settings["axis"] != "question"):
        raise ValueError("Choose a valid distortion axis for the selected modality.")
    assumptions, overrides, manual_rates = token_assumptions or {}, connection_overrides or {}, manual_rates or {}
    for value, label in ((assumptions, "Token assumptions"), (overrides, "Connection overrides"), (manual_rates, "Manual rates")):
        if not isinstance(value, dict) or set(value) - {"target", "generator"}:
            raise ValueError(f"{label} accepts target and generator entries.")
    plan = benchmark_plan(question_count, settings["levels"], settings["variants"])
    generator_requests = plan["distorted_requests"] if settings["modality"] == "text" or settings["axis"] in {"question", "joint"} else 0
    connections = {}
    for role in ("target", "generator"):
        change = overrides.get(role, {})
        if not isinstance(change, dict) or set(change) - {"provider", "model", "base_url"}:
            raise ValueError("Connection overrides accept provider, model and base_url only.")
        connections[role] = normalize_connection(change, settings[role], generator=role == "generator")
    catalogs = {}
    for role, connection in connections.items():
        provider = connection["provider"]
        if provider not in {"openai-compatible", "python"} and role not in manual_rates:
            catalog_name = "openrouter" if provider == "openrouter" else "litellm"
            if catalog_name not in catalogs:
                catalogs[catalog_name] = load_catalog(catalog_name, cache_dir, refresh=refresh_prices)
    result = {"estimated": True, "currency": "USD", "total_estimated_cost": None, "warnings": [], "request_plan": plan}
    for role, requests in (("target", plan["target_requests"]), ("generator", generator_requests)):
        supplied = assumptions.get(role, {})
        if not isinstance(supplied, dict) or set(supplied) - {"input_tokens", "output_tokens"}:
            raise ValueError("Token assumptions accept input_tokens and output_tokens for each role.")
        tokens = {key: _nonnegative(supplied.get(key, default), f"{role} {key}") for key, default in DEFAULT_TOKEN_ASSUMPTIONS[role].items()}
        connection = connections[role]
        provider = connection["provider"]
        catalog = catalogs.get("openrouter" if provider == "openrouter" else "litellm")
        price = lookup_price(provider, connection["model"], catalog, manual=manual_rates.get(role))
        input_tokens, output_tokens = requests * tokens["input_tokens"], requests * tokens["output_tokens"]
        _nonnegative(input_tokens, "Estimated input total")
        _nonnegative(output_tokens, "Estimated output total")
        quoted = price["input_per_million"] is not None and price["output_per_million"] is not None
        cost = ((input_tokens * price["input_per_million"] + output_tokens * price["output_per_million"]) / 1_000_000
                + requests * price["request_cost"]) if quoted else (0.0 if requests == 0 else None)
        if cost is not None:
            _nonnegative(cost, "Estimated cost total")
        result[role] = {"requests": requests, "model": connection["model"], "provider": provider,
                        "base_url": connection.get("base_url"),
                        "token_assumptions": tokens, "estimated_input_tokens": input_tokens,
                        "estimated_output_tokens": output_tokens, "estimated_cost": cost, "pricing": price}
        if role == "generator":
            result[role]["max_attempt_requests"] = requests * MAX_ATTEMPTS
            result[role]["max_attempt_estimated_cost"] = cost * MAX_ATTEMPTS if cost is not None else None
        if price.get("refresh_error"):
            result["warnings"].append(f"{role}: pricing refresh failed ({price['refresh_error']}); cached date is shown if available.")
        if price.get("stale"):
            result["warnings"].append(f"{role}: pricing is missing or more than 24 hours old. Refresh explicitly before relying on it.")
    costs = [result[role]["estimated_cost"] for role in ("target", "generator")]
    if all(value is not None for value in costs):
        result["total_estimated_cost"] = sum(costs)
    result["warnings"].append("Estimates use assumed tokens per request, not measured tokens or a provider invoice. Generator retries can make up to three attempts per slot; diagnostics are additional requests.")
    if settings["modality"] != "text":
        result["warnings"].append("Multimodal tokenization and media-specific fees are not inferred from file size. Supply relevant token assumptions; this may understate the actual charge.")
    return result


def validate_estimate(project, quote, *, connection_overrides=None):
    """Bind an imported estimate to this design/destination and check its math.

    This does not refetch prices or certify an imported catalog's claims. The
    checked estimate is clearly marked as imported and rates remain estimates.
    """
    if not isinstance(quote, dict) or quote.get("estimated") is not True or quote.get("currency") != "USD":
        raise ValueError("Provide a Chameleon USD estimate JSON object.")
    assumptions = {}
    for role in ("target", "generator"):
        entry = quote.get(role)
        if not isinstance(entry, dict) or not isinstance(entry.get("token_assumptions"), dict):
            raise ValueError("Estimate needs target and generator token assumptions.")
        assumptions[role] = entry["token_assumptions"]
    expected = estimate_project(project, token_assumptions=assumptions, connection_overrides=connection_overrides)
    if quote.get("request_plan") != expected["request_plan"]:
        raise ValueError("Estimate request plan does not match this project's question count, μ grid and N.")
    result = json.loads(json.dumps(quote, allow_nan=False))
    costs = []
    for role in ("target", "generator"):
        supplied, required = result[role], expected[role]
        for key in ("requests", "provider", "model", "base_url", "estimated_input_tokens", "estimated_output_tokens"):
            if supplied.get(key) != required.get(key):
                raise ValueError(f"Estimate {role} {key} does not match this run.")
        price = supplied.get("pricing")
        if not isinstance(price, dict) or price.get("currency") != "USD":
            raise ValueError("Estimate pricing must state USD explicitly.")
        if price.get("source_url") not in {None, "manual override", *CATALOGS.values()}:
            raise ValueError("Estimate pricing source is not a recognized catalog or manual override.")
        incoming, outgoing = price.get("input_per_million"), price.get("output_per_million")
        if (incoming is None) != (outgoing is None):
            raise ValueError("Estimate needs both input and output rates, or both unknown.")
        if incoming is None:
            computed = 0.0 if supplied["requests"] == 0 else None
        else:
            incoming = _nonnegative(incoming, "Input rate")
            outgoing = _nonnegative(outgoing, "Output rate")
            request_rate = _nonnegative(price.get("request_cost", 0), "Per-request rate")
            computed = _nonnegative((supplied["estimated_input_tokens"] * incoming + supplied["estimated_output_tokens"] * outgoing) / 1_000_000
                                    + supplied["requests"] * request_rate, "Estimated total")
        declared = supplied.get("estimated_cost")
        if (computed is None) != (declared is None) or (computed is not None and not math.isclose(_nonnegative(declared, "Estimated cost"), computed, rel_tol=1e-10, abs_tol=1e-12)):
            raise ValueError("Estimate cost arithmetic does not match its token assumptions and rates.")
        supplied["estimated_cost"] = computed
        if role == "generator":
            if supplied.get("max_attempt_requests") != required["max_attempt_requests"]:
                raise ValueError("Estimate generator retry count does not match this version.")
            retry_cost = None if computed is None else computed * (required["max_attempt_requests"] / supplied["requests"] if supplied["requests"] else 0)
            supplied["max_attempt_estimated_cost"] = retry_cost
        costs.append(computed)
    total = sum(costs) if all(value is not None for value in costs) else None
    declared = result.get("total_estimated_cost")
    if (total is None) != (declared is None) or (total is not None and not math.isclose(_nonnegative(declared, "Total estimate"), total, rel_tol=1e-10, abs_tol=1e-12)):
        raise ValueError("Estimate total does not equal its target and generator costs.")
    result["total_estimated_cost"] = total
    result["quote_source"] = "imported_estimate"
    result["validation_note"] = "Destination, request counts, assumptions and arithmetic checked; imported rate-source metadata was not independently refetched."
    return result


def estimate_measured_usage(quote, telemetry, role="target"):
    """Apply saved quoted rates to reported tokens, never assumed token counts."""
    if role not in ("target", "generator"):
        raise ValueError("Cost estimation role must be target or generator.")
    if not isinstance(quote, dict) or not isinstance(telemetry, dict) or telemetry.get("cost") or telemetry.get("cost_estimate"):
        return None
    price = quote.get(role, {}).get("pricing", {})
    usage = telemetry.get("usage", {})
    if price.get("currency") != "USD" or any(value is None for value in (
        price.get("input_per_million"), price.get("output_per_million"), usage.get("input_tokens"), usage.get("output_tokens"),
    )):
        return None
    incoming = _nonnegative(usage["input_tokens"], "Reported input tokens")
    outgoing = _nonnegative(usage["output_tokens"], "Reported output tokens")
    amount = _nonnegative((incoming * _nonnegative(price["input_per_million"], "Input rate")
                           + outgoing * _nonnegative(price["output_per_million"], "Output rate")) / 1_000_000
                          + _nonnegative(price.get("request_cost", 0), "Request rate"), "Usage-derived estimated cost")
    return {"amount": amount, "currency": "USD", "source": "measured_usage_times_quoted_rates",
            "rate_source_url": price.get("source_url"), "rates_retrieved_at": price.get("retrieved_at"),
            "input_tokens": incoming, "output_tokens": outgoing,
            "note": "Reported tokens multiplied by saved base rates. This is not billed cost; caching, tier changes, batch discounts and media-specific fees can differ."}
