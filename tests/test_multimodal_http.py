"""Real SDK media serialization with simulated HTTP responses and credentials.

These contracts prove the implemented request/response paths, not that any
particular hosted model is currently available or understands the fixture.
Only the HTTP transport is replaced; adapters and SDK translations remain real.
"""

import base64
from contextlib import ExitStack
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs
import wave
import zlib

from chameleon.models.multimodal import create_multimodal_adapter


HAS_OPENAI = importlib.util.find_spec("openai") is not None
HAS_LITELLM = importlib.util.find_spec("litellm") is not None
SELECTED_KEY = "simulated-media-contract-key"
QUESTION = "Which option describes the supplied asset?"
CHOICES = {"A": "First description", "B": "Second description"}


def _chat_response(model):
    return {
        "id": "chatcmpl-media-contract", "object": "chat.completion", "created": 1,
        "model": model, "choices": [{"index": 0, "message": {"role": "assistant", "content": "B"},
                                       "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 13, "completion_tokens": 2, "total_tokens": 15},
    }


def _native_response(provider, model):
    if provider == "anthropic":
        return {"id": "msg-media-contract", "type": "message", "role": "assistant", "model": model,
                "content": [{"type": "text", "text": "B"}], "stop_reason": "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": 13, "output_tokens": 2}}
    if provider == "gemini":
        return {"candidates": [{"content": {"role": "model", "parts": [{"text": "B"}]},
                                 "finishReason": "STOP", "index": 0}],
                "usageMetadata": {"promptTokenCount": 13, "candidatesTokenCount": 2, "totalTokenCount": 15},
                "modelVersion": model, "responseId": "gemini-media-contract"}
    return _chat_response(model)


class MediaHTTPFixture(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.image = self.root / "red.png"

        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

        # A complete, valid 2x2 RGB PNG generated here, not a header-only stub.
        self.image.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", 2, 2, 8, 2, 0, 0, 0))
                               + chunk(b"IDAT", zlib.compress((b"\x00" + b"\xff\x00\x00" * 2) * 2)) + chunk(b"IEND", b""))
        self.audio = self.root / "tone.wav"
        with wave.open(str(self.audio), "wb") as recording:
            recording.setnchannels(1)
            recording.setsampwidth(2)
            recording.setframerate(8000)
            recording.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * n / 8000)))
                                           for n in range(800)))

    def video(self):
        if not shutil.which("ffmpeg"):
            self.skipTest("FFmpeg is required to generate the complete video HTTP fixture.")
        path = self.root / "red.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                        "color=c=red:s=32x32:r=2:d=1", "-an", "-c:v", "mpeg4", "-pix_fmt", "yuv420p", str(path)],
                       check=True, capture_output=True, timeout=20)
        self.assertGreater(path.stat().st_size, 100)
        return path

    def request(self, provider, model, modality, path, host, response, *, settings=None):
        import httpx
        calls = []

        def send(client, request, **kwargs):
            calls.append(request)
            self.assertEqual(request.url.host, host)
            return httpx.Response(200, request=request, json=response, headers={"x-request-id": "req-media-contract"})

        # No SDK background discovery, fallback route, retry, or media fetch may
        # escape the simulated transport. Credentials are deliberately fake.
        with ExitStack() as context:
            context.enter_context(patch.dict(os.environ, {"LITELLM_LOCAL_MODEL_COST_MAP": "True",
                "LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS": "True",
                "LITELLM_TELEMETRY": "False", "DO_NOT_TRACK": "1", "OPENAI_API_KEY": "unselected-hosted-key",
                "OPENAI_BASE_URL": "https://unselected.example/v1"}))
            context.enter_context(patch.object(httpx.Client, "send", send))
            context.enter_context(patch("socket.socket.connect", side_effect=AssertionError("HTTP contract must not access the network")))
            if provider not in ("openai", "openrouter") or (provider == "openrouter" and modality == "image"):
                import litellm
                context.enter_context(patch.object(litellm, "suppress_debug_info", True))
            with create_multimodal_adapter(model, provider=provider, modality=modality, api_key=SELECTED_KEY,
                                           settings=settings, max_output_tokens=16, timeout_seconds=5) as adapter:
                self.assertEqual(adapter(QUESTION, CHOICES, [path]), "B")
                telemetry = dict(adapter.last_call)
                metadata = dict(adapter.metadata)
        self.assertEqual(len(calls), 1)
        self.assertEqual(telemetry["status"], "completed")
        self.assertEqual(telemetry["usage"]["input_tokens"], 13)
        self.assertEqual(telemetry["usage"]["output_tokens"], 2)
        self.assertEqual(telemetry["usage"]["total_tokens"], 15)
        self.assertIn(telemetry["usage_source"], ("provider_response", "sdk_normalized_response"))
        self.assertNotIn(SELECTED_KEY, json.dumps({"telemetry": telemetry, "metadata": metadata}))
        request = calls[0]
        self.assertNotIn("unselected-hosted-key", str(request.headers) + str(request.url))
        body = json.loads(request.content)
        self.assertNotIn("correct_answer", json.dumps(body))
        if provider == "anthropic":
            self.assertEqual(request.headers["x-api-key"], SELECTED_KEY)
        elif provider == "gemini":
            key = request.headers.get("x-goog-api-key") or parse_qs(request.url.query.decode()).get("key", [None])[0]
            self.assertEqual(key, SELECTED_KEY)
            self.assertIn(model, request.url.path)
            generation = body["generationConfig"]
            self.assertEqual(generation.get("maxOutputTokens", generation.get("max_output_tokens")), 16)
        else:
            self.assertEqual(request.headers["authorization"], "Bearer " + SELECTED_KEY)
        if provider != "gemini":
            self.assertEqual(body["model"], model.removeprefix("openrouter/"))
            self.assertEqual(body.get("max_output_tokens", body.get("max_completion_tokens", body.get("max_tokens"))), 16)
        return request, body, telemetry

    def assert_data_url(self, value, mime, source):
        prefix, encoded = value.split(",", 1)
        self.assertEqual(prefix, "data:" + mime + ";base64")
        self.assertEqual(base64.b64decode(encoded, validate=True), source.read_bytes())

    def assert_gemini_asset(self, body, mime, source):
        parts = [part for content in body["contents"] if content["role"] == "user" for part in content["parts"]]
        self.assertTrue(any(QUESTION in part.get("text", "") and "A: First description" in part["text"] for part in parts))
        media = [part.get("inlineData", part.get("inline_data")) for part in parts
                 if "inlineData" in part or "inline_data" in part]
        self.assertEqual(len(media), 1)
        self.assertEqual(media[0].get("mimeType", media[0].get("mime_type")), mime)
        self.assertEqual(base64.b64decode(media[0]["data"], validate=True), source.read_bytes())


@unittest.skipUnless(HAS_OPENAI, "Real OpenAI SDK media HTTP contracts run in UI/provider CI")
class OpenAIMediaHTTPContracts(MediaHTTPFixture):
    def test_native_image_and_pcm_audio_preserve_complete_bytes(self):
        for modality, source, model in (("image", self.image, "gpt-4o-mini"), ("audio", self.audio, "gpt-audio")):
            with self.subTest(modality=modality):
                request, body, _ = self.request("openai", model, modality, source, "api.openai.com", _chat_response(model))
                self.assertEqual(str(request.url), "https://api.openai.com/v1/chat/completions")
                content = body["messages"][1]["content"]
                self.assertIn(QUESTION, content[0]["text"])
                self.assertIn("A: First description\nB: Second description", content[0]["text"])
                if modality == "image":
                    self.assert_data_url(content[1]["image_url"]["url"], "image/png", source)
                else:
                    self.assertEqual(content[1]["input_audio"]["format"], "wav")
                    self.assertEqual(base64.b64decode(content[1]["input_audio"]["data"], validate=True), source.read_bytes())

    def check_router_response(self, modality, source):
        model = "google/gemini-2.0-flash-001"
        response = {"id": "resp-media-contract", "object": "response", "created_at": 1, "status": "completed",
                    "error": None, "incomplete_details": None, "model": model,
                    "output": [{"id": "msg-media-contract", "type": "message", "role": "assistant", "status": "completed",
                                "content": [{"type": "output_text", "text": "B", "annotations": []}]}],
                    "usage": {"input_tokens": 13, "output_tokens": 2, "total_tokens": 15, "cost": 0.000042}}
        request, body, telemetry = self.request("openrouter", "openrouter/" + model, modality, source,
                                                "openrouter.ai", response)
        self.assertEqual(str(request.url), "https://openrouter.ai/api/v1/responses")
        self.assertFalse(body["store"])
        self.assertFalse(body["stream"])
        content = body["input"][0]["content"]
        self.assertEqual(content[0]["type"], "input_text")
        self.assertIn(QUESTION, content[0]["text"])
        self.assertEqual(content[1]["type"], "input_" + modality)
        if modality == "audio":
            self.assertEqual(content[1]["input_audio"]["format"], "wav")
            self.assertEqual(base64.b64decode(content[1]["input_audio"]["data"], validate=True), source.read_bytes())
        else:
            self.assert_data_url(content[1]["video_url"], "video/mp4", source)
        self.assertEqual(telemetry["cost"], {"amount": 0.000042, "currency": "USD", "source": "provider"})

    def test_openrouter_responses_audio_preserves_bytes_usage_and_reported_cost(self):
        self.check_router_response("audio", self.audio)

    def test_openrouter_responses_video_preserves_complete_file(self):
        self.check_router_response("video", self.video())

    def test_openrouter_responses_error_does_not_retry_or_record_private_diagnostics(self):
        import httpx
        calls = []

        def send(client, request, **kwargs):
            calls.append(request)
            self.assertEqual(request.url.host, "openrouter.ai")
            return httpx.Response(429, request=request, headers={"retry-after": "0"},
                                  json={"error": {"message": "private-media-diagnostic", "type": "rate_limit", "code": 429}})

        with patch.object(httpx.Client, "send", send), patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")):
            with create_multimodal_adapter("google/gemini-2.0-flash-001", provider="openrouter", modality="audio",
                                           api_key=SELECTED_KEY, max_output_tokens=16, timeout_seconds=5) as adapter:
                with self.assertRaises(Exception):
                    adapter(QUESTION, CHOICES, [self.audio])
                self.assertEqual(adapter.last_call["status"], "error")
                self.assertEqual(adapter.last_call["usage"], {})
                self.assertEqual(adapter.last_call["usage_source"], "unavailable")
                self.assertNotIn("private-media-diagnostic", json.dumps(adapter.last_call))
                self.assertNotIn(SELECTED_KEY, json.dumps(adapter.last_call))
        self.assertEqual(len(calls), 1)


@unittest.skipUnless(HAS_LITELLM, "Real LiteLLM media HTTP translations run in provider-enabled CI")
class NativeMediaHTTPContracts(MediaHTTPFixture):
    def test_native_images_reach_selected_provider_with_complete_png(self):
        cases = [("anthropic", "claude-3-5-haiku-20241022", "api.anthropic.com"),
                 ("gemini", "gemini-2.0-flash", "generativelanguage.googleapis.com"),
                 ("xai", "grok-2-vision-1212", "api.x.ai"),
                 ("openrouter", "google/gemini-2.0-flash-001", "openrouter.ai")]
        for provider, model, host in cases:
            with self.subTest(provider=provider):
                request, body, _ = self.request(provider, model, "image", self.image, host, _native_response(provider, model))
                if provider == "gemini":
                    self.assert_gemini_asset(body, "image/png", self.image)
                else:
                    content = body["messages"][-1]["content"]
                    self.assertTrue(any(QUESTION in part.get("text", "") for part in content))
                    if provider == "anthropic":
                        self.assertEqual(request.url.path, "/v1/messages")
                        media = next(part for part in content if part["type"] == "image")["source"]
                        self.assertEqual(media["type"], "base64")
                        self.assertEqual(media["media_type"], "image/png")
                        self.assertEqual(base64.b64decode(media["data"], validate=True), self.image.read_bytes())
                    else:
                        media = next(part for part in content if part["type"] == "image_url")
                        self.assert_data_url(media["image_url"]["url"], "image/png", self.image)

    def test_gemini_audio_uses_complete_pcm_file(self):
        model = "gemini-2.0-flash"
        _, body, _ = self.request("gemini", model, "audio", self.audio, "generativelanguage.googleapis.com",
                                  _native_response("gemini", model))
        self.assert_gemini_asset(body, "audio/wav", self.audio)

    def test_gemini_video_uses_complete_file_and_explicit_frame_sampling_setting(self):
        model, source = "gemini-2.0-flash", self.video()
        _, body, _ = self.request("gemini", model, "video", source, "generativelanguage.googleapis.com",
                                  _native_response("gemini", model), settings={"video_fps": 2})
        self.assert_gemini_asset(body, "video/mp4", source)
        parts = [part for content in body["contents"] for part in content["parts"]]
        video_settings = [part.get("videoMetadata", part.get("video_metadata")) for part in parts
                          if "videoMetadata" in part or "video_metadata" in part]
        self.assertEqual(len(video_settings), 1)
        self.assertEqual(video_settings[0]["fps"], 2)


if __name__ == "__main__":
    unittest.main()
