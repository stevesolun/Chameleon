"""One real request per explicitly configured provider/modality; otherwise skip.

Enable CHAMELEON_LIVE_PROVIDER_TESTS=1 and supply the selected provider's key
plus CHAMELEON_LIVE_<PROVIDER>_MODEL for text, or
CHAMELEON_LIVE_<PROVIDER>_<MODALITY>_MODEL for another modality. No model is
guessed. Optional CHAMELEON_LIVE_MEDIA_MODELS_JSON maps provider -> modality ->
exact model ID, for CI repository variables. No discovery or fallback calls.
"""

import contextlib
from datetime import datetime, timezone
import io
import json
import logging
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest
import wave

from chameleon.models.answers import parse_choice
from chameleon.models.multimodal import create_multimodal_adapter, provider_capabilities
from chameleon.models.providers import PROVIDER_SPECS, create_target_adapter


PROVIDERS = ("openai", "anthropic", "gemini", "xai", "openrouter", "mistral")
MODALITIES = ("text", "image", "audio", "video", "time_series", "sensor")
OUTPUT_TOKEN_LIMIT = 64
TIMEOUT_SECONDS = 30.0


def selected_model(provider, modality, environment):
    suffix = "MODEL" if modality == "text" else modality.upper() + "_MODEL"
    direct = environment.get("CHAMELEON_LIVE_" + provider.upper() + "_" + suffix, "").strip()
    if direct or modality == "text":
        return direct
    configured = json.loads(environment.get("CHAMELEON_LIVE_MEDIA_MODELS_JSON", "") or "{}")
    if not isinstance(configured, dict):
        raise ValueError("Live media model settings must be an object.")
    entry = configured.get(provider, {})
    if not isinstance(entry, dict) or not isinstance(entry.get(modality, ""), str):
        raise ValueError("Live media model settings must map provider and modality to exact model IDs.")
    return entry.get(modality, "").strip()


def skip_reason(provider, modality, environment):
    if environment.get("CHAMELEON_LIVE_PROVIDER_TESTS") != "1":
        return "opt_in_disabled: set CHAMELEON_LIVE_PROVIDER_TESTS=1"
    if not provider_capabilities(provider)[modality]["supported"]:
        return "transport_not_implemented: " + provider + "/" + modality
    if not selected_model(provider, modality, environment):
        return "exact_model_not_configured"
    if not environment.get(PROVIDER_SPECS[provider]["api_key_env"], "").strip():
        return "selected_provider_key_not_configured"
    return None


def public_call_record(record):
    """Do not export arbitrary provider fields, headers, prompts or diagnostics."""
    if not isinstance(record, dict):
        return {"usage_source": "unavailable", "usage": {}}
    result = {}
    for key in ("status", "request_id", "latency_seconds", "usage_source"):
        value = record.get(key)
        if value is None or isinstance(value, (str, int, float)):
            result[key] = value
    result["usage"] = {
        key: value for key, value in (record.get("usage") or {}).items()
        if key in {"input_tokens", "output_tokens", "total_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens"}
        and isinstance(value, int) and not isinstance(value, bool) and value >= 0
    }
    cost = record.get("cost")
    if isinstance(cost, dict) and isinstance(cost.get("amount"), (int, float)) and math.isfinite(cost["amount"]) and cost["amount"] >= 0:
        if cost.get("currency") == "USD" and cost.get("source") == "provider":
            result["cost"] = {"amount": cost["amount"], "currency": "USD", "source": "provider"}
    return result


def fixture(root, modality):
    if modality == "text":
        return "What is 2 plus 2?", {"A": "4", "B": "5"}, []
    if modality == "image":
        from PIL import Image
        path = root / "red.png"
        Image.new("RGB", (64, 64), (255, 0, 0)).save(path)
        return "What is the single solid color of this image?", {"A": "Red", "B": "Blue"}, [path]
    if modality == "audio":
        path = root / "tone.wav"
        with wave.open(str(path), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(8000)
            audio.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / 8000))) for i in range(4000)))
        return "Does this recording contain a steady tone or spoken words?", {"A": "A steady tone", "B": "Spoken words"}, [path]
    if modality == "video":
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise unittest.SkipTest("fixture_dependency_missing: ffmpeg is needed for a genuine video fixture")
        path = root / "red.mp4"
        subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=red:s=64x64:r=2:d=1",
                        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-y", str(path)], check=True, timeout=20,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return "What solid color fills the frames throughout this video?", {"A": "Red", "B": "Blue"}, [path]
    path = root / "samples.csv"
    path.write_text("time,value\n0,10\n1,20\n", encoding="utf-8")
    return "How many data rows, excluding the header, are in the supplied CSV?", {"A": "Two", "B": "Three"}, [path]


class LiveProviderSmokeTests(unittest.TestCase):
    records = []

    @classmethod
    def setUpClass(cls):
        cls.records = []

    @classmethod
    def tearDownClass(cls):
        report = {
            "schema_version": "chameleon-live-provider-smoke-v1",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "kind": "actual external provider requests when opted in; skipped entries are not validation",
            "limits": {"requests_per_configured_route": 1, "max_output_tokens": OUTPUT_TOKEN_LIMIT,
                       "timeout_seconds": TIMEOUT_SECONDS, "automatic_retries": 0},
            "counts": {status: sum(row["status"] == status for row in cls.records) for status in ("passed", "failed", "skipped")},
            "routes": cls.records,
        }
        path = Path(os.getenv("CHAMELEON_LIVE_PROVIDER_REPORT", ".release-test/providers/provider-matrix.json"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        if os.getenv("CHAMELEON_LIVE_PROVIDER_TESTS") == "1" and not report["counts"]["failed"]:
            skipped = [
                f"{row['provider']}/{row['modality']}" for row in cls.records
                if row["status"] == "skipped" and selected_model(row["provider"], row["modality"], os.environ)
            ]
            if skipped:
                raise AssertionError("Configured live routes were skipped. Check keys and transport support for "
                                     + ", ".join(skipped) + " in the provider matrix.")
            if not report["counts"]["passed"]:
                raise AssertionError("Live provider checks enabled but no routes ran. Set an exact model ID and its provider key.")

    def check_route(self, provider, modality):
        record = {"provider": provider, "modality": modality, "status": "skipped", "requests": 0}
        self.records.append(record)
        try:
            reason = skip_reason(provider, modality, os.environ)
            if reason:
                record["reason"] = reason
                self.skipTest(reason)
            model = selected_model(provider, modality, os.environ)
            record["model"] = model
            with tempfile.TemporaryDirectory() as directory:
                question, choices, assets = fixture(Path(directory), modality)
                arguments = {"model": model, "provider": provider, "timeout_seconds": TIMEOUT_SECONDS,
                             "max_output_tokens": OUTPUT_TOKEN_LIMIT}
                # SDK diagnostics can contain request headers. Persist only our
                # allowlisted telemetry and sanitized error types, never logs.
                previous_logging = logging.root.manager.disable
                logging.disable(logging.CRITICAL)
                try:
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        adapter = create_target_adapter(**arguments) if modality == "text" else create_multimodal_adapter(**arguments, modality=modality)
                        with adapter:
                            record["requests"] = 1
                            try:
                                raw = adapter(question, choices) if modality == "text" else adapter(question, choices, assets)
                            finally:
                                record["call"] = public_call_record(getattr(adapter, "last_call", None))
                finally:
                    logging.disable(previous_logging)
                parsed = parse_choice(raw, choices, "choice")
                record.update({"choice_recognized": bool(parsed.label), "correct": parsed.label == "A",
                               "format_compliant": parsed.format_compliant})
                if parsed.label != "A":
                    record.update({"status": "failed", "reason": "simple_fixture_answer_incorrect_or_unrecognized"})
                    raise AssertionError("The provider returned an incorrect or unrecognized answer for the public smoke fixture.")
                record["status"] = "passed"
        except unittest.SkipTest as exc:
            record["reason"] = str(exc)
            raise
        except Exception as exc:
            record.update({"status": "failed", "error_type": type(exc).__name__})
            record.setdefault("reason", "request_or_configuration_failed; provider diagnostics omitted")
            raise AssertionError(f"{provider}/{modality} live smoke failed ({type(exc).__name__}); see sanitized provider-matrix.json.") from None


def _test_route(provider, modality):
    def test(self):
        self.check_route(provider, modality)
    test.__doc__ = f"Actual {provider}/{modality} request only when explicitly configured."
    return test


for _provider in PROVIDERS:
    for _modality in MODALITIES:
        setattr(LiveProviderSmokeTests, f"test_{_provider}_{_modality}", _test_route(_provider, _modality))


if __name__ == "__main__":
    unittest.main()
