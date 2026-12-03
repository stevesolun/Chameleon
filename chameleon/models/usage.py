"""Allowlisted response telemetry; never persist headers or SDK diagnostics."""

import math
import re
from collections.abc import Mapping


def call_telemetry(adapter):
    """Adapters without optional telemetry, including old plugins, stay usable."""
    value = getattr(adapter, "last_call", None)
    return dict(value) if isinstance(value, Mapping) else {}


def _field(value, name, default=None):
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def _number(value, *, integer=False):
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(result) or result < 0 or (integer and not result.is_integer()):
        return None
    return int(result) if integer else result


def _identifier(value):
    if isinstance(value, str) and len(value) <= 256 and re.fullmatch(r"[A-Za-z0-9_./:-]+", value):
        return value
    return None


def response_telemetry(response, *, source="provider_response", currency=None):
    """Normalize known SDK usage fields, keeping calculated costs separate.

    LiteLLM's response_cost is calculated from its catalog; it is never labeled
    as provider-billed cost. Missing fields remain absent rather than zero.
    """
    raw = _field(response, "usage")
    usage = {}
    aliases = {
        "input_tokens": ("input_tokens", "prompt_tokens"),
        "output_tokens": ("output_tokens", "completion_tokens"),
        "total_tokens": ("total_tokens",),
        "cache_read_tokens": ("cache_read_input_tokens", "cached_tokens"),
        "cache_write_tokens": ("cache_creation_input_tokens",),
        "reasoning_tokens": ("reasoning_tokens",),
    }
    for name, fields in aliases.items():
        for field in fields:
            value = _number(_field(raw, field), integer=True)
            if value is not None:
                usage[name] = value
                break
    details = _field(raw, "prompt_tokens_details", _field(raw, "input_tokens_details"))
    cached = _number(_field(details, "cached_tokens"), integer=True)
    if cached is not None:
        usage["cache_read_tokens"] = cached
    cache_write = _number(_field(details, "cache_write_tokens"), integer=True)
    if cache_write is not None:
        usage["cache_write_tokens"] = cache_write
    details = _field(raw, "completion_tokens_details", _field(raw, "output_tokens_details"))
    reasoning = _number(_field(details, "reasoning_tokens"), integer=True)
    if reasoning is not None:
        usage["reasoning_tokens"] = reasoning
    result = {"usage": usage, "usage_source": source if usage else "unavailable",
              "request_id": _identifier(_field(response, "_request_id", _field(response, "request_id"))),
              "response_id": _identifier(_field(response, "id")), "cost": None, "cost_estimate": None}
    billed = _number(_field(raw, "cost"))
    if billed is not None:
        reported_currency = _field(raw, "cost_currency", _field(raw, "currency", currency))
        if not isinstance(reported_currency, str) or not re.fullmatch(r"[A-Z]{3}", reported_currency):
            reported_currency = None
        result["cost"] = {"amount": billed, "currency": reported_currency, "source": "provider"}
    hidden = _field(response, "_hidden_params", {})
    calculated = _number(_field(hidden, "response_cost"))
    if calculated is not None:
        result["cost_estimate"] = {"amount": calculated, "currency": "USD", "source": "litellm_calculated"}
    return result


def validate_call_options(timeout_seconds=60.0, max_output_tokens=None):
    timeout = _number(timeout_seconds)
    if timeout is None or timeout <= 0:
        raise ValueError("timeout_seconds must be a finite positive number.")
    if max_output_tokens is not None:
        count = _number(max_output_tokens, integer=True)
        if count is None or count < 1:
            raise ValueError("max_output_tokens must be a positive integer.")
        max_output_tokens = count
    return timeout, max_output_tokens
