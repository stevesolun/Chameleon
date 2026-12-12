"""Allowlisted response telemetry; never persist headers or SDK diagnostics."""

import math
import re
from collections.abc import Mapping


OUTPUT_LIMIT_REASONS = frozenset({"length", "max_output_tokens", "max_tokens"})
FINISH_REASONS = OUTPUT_LIMIT_REASONS | {"stop", "content_filter", "tool_calls", "function_call"}


def finish_reason(telemetry):
    """Unknown or provider-specific diagnostics must not enter the public CSV."""
    reason = telemetry.get("finish_reason") if isinstance(telemetry, Mapping) else None
    return reason if isinstance(reason, str) and reason in FINISH_REASONS else ""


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
    # Some LiteLLM versions manufacture Usage(0, 0, 0) when the provider
    # omitted usage. Without raw provenance, these are indistinguishable from
    # explicitly reported zero counts; conservatively leave them unavailable.
    unverified_sdk_zero = source == "sdk_normalized_response" and bool(usage) and not any(usage.values())
    if unverified_sdk_zero:
        usage = {}
    hidden = _field(response, "_hidden_params", {})
    request_id = _identifier(_field(response, "_request_id", _field(response, "request_id")))
    if request_id is None:
        # LiteLLM retains upstream headers privately. Read only the named ID;
        # neither headers nor any unrelated metadata enters public telemetry.
        headers = _field(response, "_response_headers", _field(hidden, "headers", {}))
        if isinstance(headers, Mapping):
            for key in ("x-request-id", "request-id", "x-goog-request-id"):
                request_id = _identifier(headers.get(key))
                if request_id is not None:
                    break
    result = {"usage": usage, "usage_source": source if usage else "unavailable",
              "request_id": request_id,
              "response_id": _identifier(_field(response, "id")), "cost": None, "cost_estimate": None}
    # Token counts alone cannot distinguish a complete answer from a cutoff.
    # Never record arbitrary provider diagnostics in a public event journal.
    choices = _field(response, "choices")
    reason = _field(choices[0], "finish_reason") if isinstance(choices, (list, tuple)) and choices else None
    if reason is None:
        reason = _field(_field(response, "incomplete_details"), "reason")
    if isinstance(reason, str) and reason in FINISH_REASONS:
        result["finish_reason"] = reason
    if unverified_sdk_zero:
        result["usage_note"] = "SDK supplied only zero counters without upstream provenance; measured usage is unavailable."
    billed = _number(_field(raw, "cost"))
    if billed is not None:
        reported_currency = _field(raw, "cost_currency", _field(raw, "currency", currency))
        if not isinstance(reported_currency, str) or not re.fullmatch(r"[A-Z]{3}", reported_currency):
            reported_currency = None
        result["cost"] = {"amount": billed, "currency": reported_currency, "source": "provider"}
    calculated = _number(_field(hidden, "response_cost"))
    if calculated is not None and not (source == "sdk_normalized_response" and not usage and calculated == 0):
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
