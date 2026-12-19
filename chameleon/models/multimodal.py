"""Local asset transport through existing OpenAI and LiteLLM clients.

The capability table describes implemented transports, not the capabilities of
every model sold by a provider. There is no transcription, frame extraction,
cropping, summarization, or silent truncation fallback. A provider may perform
its own video sampling; that limitation is retained in report metadata.

Payload references:
https://docs.litellm.ai/docs/providers/gemini
https://openrouter.ai/docs/guides/overview/multimodal/audio
https://openrouter.ai/docs/guides/overview/multimodal/videos
https://developers.openai.com/api/docs/guides/audio-chat-completions
https://docs.vllm.ai/en/latest/examples/generate/multimodal/
"""

import base64
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import time
import wave

from chameleon.media.local import PROTOCOL, VIDEO_SAMPLING, local_modality, settings_for
from chameleon.models.providers import (
    PROMPT_VERSION, answer_prompt, create_target_adapter, get_provider_api_key,
    normalize_provider, provider_name,
)
from chameleon.models.usage import response_telemetry, validate_call_options


MODALITIES = ("text", "image", "audio", "video", "time_series", "sensor")
DEFAULT_MAX_ASSET_BYTES = 8 * 1024 * 1024
DEFAULT_MAX_TABLE_CHARS = 100_000
_IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
_VIDEO_TYPES = {".mp4": "video/mp4", ".mov": "video/quicktime", ".webm": "video/webm"}


def provider_capabilities(provider="openai"):
    """Describe implemented routes without pretending to discover model support."""
    provider = provider_name(provider)
    result = {}
    for modality in MODALITIES:
        supported = modality in ("text", "image", "time_series", "sensor")
        transport = "text" if modality != "image" else "image-url"
        note = "The exact selected model must support this input and its context size."
        if modality == "audio":
            supported = provider in ("openai", "gemini", "openrouter", "openai-compatible", "python")
            transport = {"gemini": "litellm-file-data", "openrouter": "openai-responses-input-audio"}.get(provider, "chat-input-audio")
        elif modality == "video":
            supported = provider in ("gemini", "openrouter", "openai-compatible", "python")
            transport = {"gemini": "litellm-file-data", "openrouter": "openai-responses-input-video"}.get(provider, "chat-video-url")
            note += " Complete video bytes are sent; the provider controls internal frame sampling."
        if provider == "python":
            supported, transport = True, "python-callable"
            note = "The supplied Python callable must implement this modality."
        elif provider == "mistral" and modality in ("image", "audio", "video"):
            supported = False
            note = "The shared Mistral adapter currently supports text and numeric CSV inputs only."
        elif provider == "openai-compatible" and modality in ("audio", "video"):
            note += " The server must implement this content type; OpenAI compatibility alone is insufficient."
        if not supported:
            transport = "unsupported"
            note = f"This adapter does not implement {modality} for {provider}. Choose a supported route or a Python callable."
        result[modality] = {"supported": supported, "transport": transport, "note": note}
    return result


def _settings(settings):
    value = dict(settings or {})
    accepted = {"max_asset_bytes", "max_table_chars", "video_fps", "units"}
    unknown = set(value) - accepted
    if unknown:
        raise ValueError("Unknown multimodal transport settings: " + ", ".join(sorted(unknown)))
    for key, default in (("max_asset_bytes", DEFAULT_MAX_ASSET_BYTES), ("max_table_chars", DEFAULT_MAX_TABLE_CHARS)):
        number = value.get(key, default)
        if isinstance(number, bool) or not isinstance(number, int) or number <= 0:
            raise ValueError(f"{key} must be a positive integer.")
        value[key] = number
    fps = value.get("video_fps")
    if fps is not None and (isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or not 0 < fps <= 30):
        raise ValueError("video_fps must be a finite number in (0, 30].")
    units = value.get("units", {})
    if not isinstance(units, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in units.items()):
        raise ValueError("units must map column names to unit strings.")
    value["units"] = dict(units)
    return value


def normalize_transport_settings(settings=None):
    """Validate shared UI/CLI transport options and include explicit defaults."""
    return _settings(settings)


def _read_asset(assets, modality, limit):
    if isinstance(assets, (str, Path, dict)):
        assets = [assets]
    assets = list(assets or [])
    if len(assets) != 1:
        raise ValueError("Each multimodal question currently requires exactly one local asset.")
    entry = assets[0]
    expected_hash = entry.get("sha256") if isinstance(entry, dict) else None
    source = entry.get("path") if isinstance(entry, dict) else entry
    if not isinstance(source, (str, Path)) or not str(source).strip():
        raise ValueError("An asset needs a local filesystem path.")
    if isinstance(source, str) and "://" in source:
        raise ValueError("Assets must be local files; remote URLs are not fetched.")
    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise ValueError("The selected media asset does not exist or is not a file.")
    if path.stat().st_size > limit:
        raise ValueError(f"Asset exceeds the configured max_asset_bytes={limit}. No request was sent; increase the explicit limit or use a smaller source asset.")
    with path.open("rb") as handle:
        data = handle.read(limit + 1)
    if not data or len(data) > limit:
        raise ValueError("Asset is empty or exceeds the configured byte limit. No request was sent.")
    if expected_hash is not None:
        if not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
            raise ValueError("An asset sha256 must be a lowercase SHA-256 digest.")
        if hashlib.sha256(data).hexdigest() != expected_hash:
            raise ValueError("Asset bytes changed after validation. Review this variant again before evaluation.")
    suffix = path.suffix.lower()
    if modality == "image":
        mime = _IMAGE_TYPES.get(suffix)
        valid = (data.startswith(b"\x89PNG\r\n\x1a\n") if mime == "image/png" else
                 data.startswith(b"\xff\xd8\xff") if mime == "image/jpeg" else
                 data[:4] == b"RIFF" and data[8:12] == b"WEBP" if mime == "image/webp" else False)
        if not valid:
            raise ValueError("Image transport requires a PNG, JPEG, or WebP file with matching contents.")
    elif modality == "audio":
        if suffix != ".wav":
            raise ValueError("Audio transport currently accepts PCM WAV files.")
        try:
            with wave.open(io.BytesIO(data), "rb") as recording:
                if recording.getcomptype() != "NONE" or not recording.getnframes():
                    raise ValueError("Audio must contain uncompressed PCM samples.")
                if recording.getframerate() <= 0:
                    raise ValueError("Audio must have a positive sample rate.")
                expected = recording.getnframes() * recording.getnchannels() * recording.getsampwidth()
                if len(recording.readframes(recording.getnframes())) != expected:
                    raise ValueError("The WAV asset is truncated.")
        except (wave.Error, EOFError) as exc:
            raise ValueError("Audio transport requires a valid PCM WAV file.") from exc
        mime = "audio/wav"
    elif modality == "video":
        mime = _VIDEO_TYPES.get(suffix)
        valid = data[4:8] == b"ftyp" if suffix in (".mp4", ".mov") else data.startswith(b"\x1aE\xdf\xa3")
        if suffix == ".mov" and not valid:
            from chameleon.media.decoding import validate_legacy_mov

            validate_legacy_mov(data)
            valid = True
        if not mime or not valid:
            raise ValueError("Video transport requires an MP4, MOV, or WebM file with matching contents.")
    else:
        if suffix != ".csv":
            raise ValueError("Time-series and sensor transport currently require UTF-8 CSV files.")
        mime = "text/csv"
    return path, data, mime


def _table_text(data, settings):
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Numeric CSV assets must use UTF-8 encoding.") from exc
    if len(text) > settings["max_table_chars"]:
        raise ValueError(f"CSV exceeds max_table_chars={settings['max_table_chars']}. No rows were truncated and no request was sent.")
    try:
        rows = list(csv.reader(io.StringIO(text), strict=True))
    except csv.Error as exc:
        raise ValueError("Invalid CSV asset.") from exc
    if len(rows) < 2 or len(rows[0]) < 2 or any(not cell.strip() for cell in rows[0]) or len(set(rows[0])) != len(rows[0]):
        raise ValueError("Numeric CSV needs unique headers, an index/time column, and at least one value column and row.")
    for row in rows[1:]:
        if len(row) != len(rows[0]) or not row[0].strip():
            raise ValueError("Numeric CSV rows must preserve the header shape and contain an index/time value.")
        try:
            if any(not math.isfinite(float(value)) for value in row[1:]):
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise ValueError("All CSV value columns after the index/time column must contain finite numbers.") from exc
    unknown = set(settings["units"]) - set(rows[0])
    if unknown:
        raise ValueError("Unit metadata references unknown CSV columns.")
    description = f"Complete CSV data: {len(rows) - 1} rows. First column is the supplied index/time; preserve the stated units."
    if settings["units"]:
        description += "\nUnits: " + json.dumps(settings["units"], sort_keys=True)
    return description + "\n<csv_data>\n" + text + "\n</csv_data>"


def _response_text(response):
    if isinstance(response, dict):
        if response.get("error") or response.get("status") in ("failed", "incomplete", "cancelled"):
            raise RuntimeError("The provider did not complete the response.")
        direct = response.get("output_text")
        output = response.get("output", [])
    else:
        if getattr(response, "error", None) or getattr(response, "status", None) in ("failed", "incomplete", "cancelled"):
            raise RuntimeError("The provider did not complete the response.")
        direct = getattr(response, "output_text", None)
        output = getattr(response, "output", [])
    if isinstance(direct, str):
        return direct
    texts = []
    for item in output:
        content = item.get("content", []) if isinstance(item, dict) else getattr(item, "content", [])
        for part in content:
            kind = part.get("type") if isinstance(part, dict) else getattr(part, "type", None)
            value = part.get("text") if isinstance(part, dict) else getattr(part, "text", None)
            if kind == "output_text" and isinstance(value, str):
                texts.append(value)
    return "".join(texts)


class MultimodalAdapter:
    def __init__(self, model, provider, modality, settings, delegate=None, client=None, answer_fn=None, call_options=None):
        self.model, self.provider, self.modality = model, provider, modality
        self.settings, self.delegate, self.client, self.answer_fn = settings, delegate, client, answer_fn
        self.call_options = call_options or {"timeout_seconds": 60.0, "max_output_tokens": None}
        self.last_call = None
        self._response_telemetry = {}
        self.metadata = dict(delegate.metadata if delegate else {"model": model, "provider": provider})
        self.metadata.update({
            "modality": modality, "prompt_version": PROMPT_VERSION,
            "transport": provider_capabilities(provider)[modality]["transport"],
            "input_representation": {"video": "complete-video-file", "audio": "complete-pcm-wav", "image": "complete-image-file", "time_series": "complete-csv-text", "sensor": "complete-csv-text"}.get(modality, "text"),
            "max_asset_bytes": settings["max_asset_bytes"], "max_table_chars": settings["max_table_chars"],
            "runtime": self.call_options,
        })
        if client is not None:
            self.metadata.update({"adapter": "openai-responses", "endpoint": "https://openrouter.ai/api/v1", "max_retries": 0})
        if provider == "python":
            self.metadata["adapter"] = "python-callable"
        if modality == "video":
            self.metadata["video_sampling"] = "Complete source file; no local frame sampling. The provider controls internal sampling and may miss brief events."
            self.metadata["video_fps"] = settings.get("video_fps")

        self.local = local_modality(provider, model, self.metadata.get("endpoint"))
        if self.local:
            if self.local != modality:
                raise ValueError(f"Select the local {modality} model for this project.")
            self.metadata.update(prompt_version=PROTOCOL, generation_settings=settings_for(modality))
            if modality == "video":
                self.metadata["video_sampling"] = VIDEO_SAMPLING

    def _asset(self, assets):
        limit = self.settings["max_asset_bytes"]
        if self.local:
            from chameleon.media.decoding import MAX_BYTES
            limit = min(limit, MAX_BYTES)
        path, data, mime = _read_asset(assets, self.modality, limit)
        if self.local == "audio":
            with wave.open(io.BytesIO(data), "rb") as audio:
                if audio.getsampwidth() not in (1, 2, 4):
                    raise ValueError("Local CLAP requires an 8-, 16- or 32-bit PCM WAV.")
                if audio.getnframes() > 10 * audio.getframerate() or audio.getframerate() > 192000:
                    raise ValueError("Local CLAP accepts up to 10 seconds of WAV at up to 192 kHz.")
        return path, data, mime

    def validate_assets(self, assets):
        """Check an asset before beginning a batch of potentially paid requests."""
        if self.modality == "text":
            if assets:
                raise ValueError("Text questions cannot include media assets.")
            return []
        path, data, _ = self._asset(assets)
        if self.modality in ("time_series", "sensor"):
            _table_text(data, self.settings)
        return [path]

    def __call__(self, question, choices, assets=None):
        started = time.perf_counter()
        previous = getattr(self.delegate, "last_call", None)
        self._response_telemetry = {}
        self.last_call = {"status": "running", "usage": {}, "usage_source": "unavailable",
                          "request_id": None, "response_id": None, "cost": None, "cost_estimate": None}
        try:
            result = self._answer(question, choices, assets)
            self.last_call["status"] = "completed"
            return result
        except BaseException as exc:
            self.last_call.update(status="interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "error",
                                  error_type=type(exc).__name__)
            raise
        finally:
            observed = getattr(self.delegate, "last_call", None)
            if isinstance(observed, dict) and observed is not previous:
                status = self.last_call["status"]
                self.last_call.update(observed)
                if status != "completed":
                    self.last_call["status"] = status
            self.last_call.update(self._response_telemetry)
            self.last_call["latency_seconds"] = time.perf_counter() - started

    def _answer(self, question, choices, assets=None):
        if not isinstance(question, str) or not question.strip() or not isinstance(choices, dict) or (choices and not 2 <= len(choices) <= 8):
            raise ValueError("Provide a question with 2 to 8 answer choices, or no choices for a reference-answer question.")
        if any(not re.fullmatch(r"[A-H]", str(key)) or not isinstance(value, str) or not value.strip() for key, value in choices.items()):
            raise ValueError("Choices need labels A-H and nonempty text.")
        if self.modality == "text":
            if assets:
                raise ValueError("Text questions cannot include media assets.")
            return self.answer_fn(question, dict(choices), []) if self.answer_fn else self.delegate(question, choices)
        path, data, mime = self._asset(assets)
        table = _table_text(data, self.settings) if self.modality in ("time_series", "sensor") else None
        if self.answer_fn is not None:
            return self.answer_fn(question, dict(choices), [path])
        system, prompt = answer_prompt(question, choices)
        if self.modality in ("time_series", "sensor"):
            prompt += "\n\n" + table
            return self.delegate.complete([{"role": "system", "content": system}, {"role": "user", "content": prompt}])
        if self.local:
            if not choices:
                raise ValueError("The local contrastive model requires multiple-choice questions.")
            # A line in a question or an option can itself look like a label.
            # Preserve the exact text and order, including embedded newlines.
            prompt = json.dumps({"question": question, "choices": choices}, ensure_ascii=False)
        encoded = base64.b64encode(data).decode("ascii")
        data_url = f"data:{mime};base64,{encoded}"
        if self.client is not None:
            media = ({"type": "input_audio", "input_audio": {"data": encoded, "format": "wav"}} if self.modality == "audio" else
                     {"type": "input_video", "video_url": data_url})
            options = {"max_output_tokens": self.call_options["max_output_tokens"]} if self.call_options["max_output_tokens"] is not None else {}
            response = self.client.responses.create(
                model=self.model.removeprefix("openrouter/"), instructions=system,
                input=[{"role": "user", "content": [{"type": "input_text", "text": prompt}, media]}],
                stream=False, store=False,
                **options,
            )
            self._response_telemetry = response_telemetry(response, currency="USD")
            return _response_text(response)
        if self.modality == "image":
            media = {"type": "image_url", "image_url": {"url": data_url}}
        elif self.provider == "gemini":
            file_data = {"file_data": data_url, "format": mime}
            if self.modality == "video" and self.settings.get("video_fps") is not None:
                file_data["video_metadata"] = {"fps": self.settings["video_fps"]}
            media = {"type": "file", "file": file_data}
        elif self.modality == "audio":
            media = {"type": "input_audio", "input_audio": {"data": encoded, "format": "wav"}}
        else:
            media = {"type": "video_url", "video_url": {"url": data_url}}
        answer = self.delegate.complete([
            {"role": "system", "content": system},
            {"role": "user", "content": [{"type": "text", "text": prompt}, media]},
        ])
        if self.local and answer not in choices:
            raise ValueError("The local media server did not return one of the supplied labels.")
        return answer

    def close(self):
        if self.delegate is not None:
            self.delegate.close()
        if self.client is not None:
            self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def create_multimodal_adapter(model, provider="openai", modality="image", base_url=None, api_key=None, answer_fn=None, settings=None,
                              timeout_seconds=60.0, max_output_tokens=None):
    """Create a destination-specific adapter without issuing discovery/inference."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Provide the exact target model ID.")
    timeout_seconds, max_output_tokens = validate_call_options(timeout_seconds, max_output_tokens)
    call_options = {"timeout_seconds": timeout_seconds, "max_output_tokens": max_output_tokens}
    modality = getattr(modality, "value", modality)
    if modality not in MODALITIES:
        raise ValueError("Unknown modality: " + str(modality))
    provider = provider_name(provider)
    if answer_fn is not None:
        if provider not in ("openai", "python") or base_url is not None or not callable(answer_fn):
            raise ValueError("Use provider='python' with answer_fn(question, choices, assets) and no base URL.")
        provider = "python"
    if provider == "python" and answer_fn is None:
        raise ValueError("provider='python' requires answer_fn(question, choices, assets).")
    provider = normalize_provider(provider, base_url)
    capabilities = provider_capabilities(provider)[modality]
    if not capabilities["supported"]:
        raise ValueError(capabilities["note"])
    settings = _settings(settings)
    if settings.get("video_fps") is not None and (modality != "video" or provider != "gemini"):
        raise ValueError("video_fps is supported only by the native Gemini video route; it is never silently ignored.")
    model = model.strip()
    if provider == "python":
        return MultimodalAdapter(model, provider, modality, settings, answer_fn=answer_fn, call_options=call_options)
    if provider == "openrouter" and modality in ("audio", "video"):
        key = get_provider_api_key(provider, api_key)
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("Install the OpenAI-compatible client with chameleon-eval[openai].") from exc
        client = OpenAI(api_key=key, base_url="https://openrouter.ai/api/v1", timeout=timeout_seconds, max_retries=0)
        if not hasattr(client, "responses"):
            client.close()
            raise ImportError("OpenRouter audio/video requires openai>=1.66. Update the client before evaluation.")
        return MultimodalAdapter(model, provider, modality, settings, client=client, call_options=call_options)
    delegate = create_target_adapter(model, provider=provider, base_url=base_url, api_key=api_key,
                                     timeout_seconds=timeout_seconds, max_output_tokens=max_output_tokens)
    return MultimodalAdapter(model, provider, modality, settings, delegate=delegate, call_options=call_options)
