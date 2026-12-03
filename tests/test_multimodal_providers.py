"""Offline payload tests: media must reach the selected model unchanged."""

import base64
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

from chameleon.models.multimodal import create_multimodal_adapter, provider_capabilities


class MultimodalProviderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.options = {"A": "One", "B": "Two"}
        self.png = self.root / "asset.png"
        self.png.write_bytes(base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/l9sAAAAASUVORK5CYII="))
        self.wav = self.root / "asset.wav"
        with wave.open(str(self.wav), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(8000)
            audio.writeframes(struct.pack("<4h", 10, 30, 20, 0))
        self.video = self.root / "asset.mp4"
        # Header fixture only; media module tests use FFmpeg to validate real files.
        self.video.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 16)
        self.csv = self.root / "asset.csv"
        self.csv.write_text("time,temperature\n2026-01-01T00:00:00Z,12.125\n2026-01-01T00:00:01Z,14.5\n")

    def tearDown(self):
        self.temp.cleanup()

    def delegate(self):
        delegate = Mock()
        delegate.metadata = {"provider": "test", "model": "test"}
        delegate.complete.return_value = "B"
        return delegate

    def test_image_bytes_and_choices_reach_model_with_no_answer_key(self):
        delegate = self.delegate()
        with patch("chameleon.models.multimodal.create_target_adapter", return_value=delegate):
            with create_multimodal_adapter("vision-model", provider="anthropic", modality="image", api_key="private") as adapter:
                self.assertEqual(adapter("How many cats?", self.options, [self.png]), "B")
        messages = delegate.complete.call_args.args[0]
        content = messages[1]["content"]
        self.assertIn("A: One\nB: Two", content[0]["text"])
        encoded = content[1]["image_url"]["url"].split(",", 1)[1]
        self.assertEqual(base64.b64decode(encoded), self.png.read_bytes())
        self.assertNotIn("correct_answer", json.dumps(messages))
        self.assertNotIn("private", json.dumps(adapter.metadata))
        delegate.close.assert_called_once()

    def test_openai_and_compatible_audio_use_input_audio_without_transcription(self):
        for provider in ("openai", "openai-compatible"):
            delegate = self.delegate()
            with self.subTest(provider=provider), patch("chameleon.models.multimodal.create_target_adapter", return_value=delegate):
                adapter = create_multimodal_adapter("audio-model", provider=provider, modality="audio", base_url="http://localhost:8000/v1" if provider.endswith("compatible") else None)
                adapter("How many bells?", self.options, [self.wav])
            content = delegate.complete.call_args.args[0][1]["content"][1]
            self.assertEqual(content["type"], "input_audio")
            self.assertEqual(content["input_audio"]["format"], "wav")
            self.assertEqual(base64.b64decode(content["input_audio"]["data"]), self.wav.read_bytes())

    def test_gemini_audio_and_video_use_native_file_data(self):
        for modality, source, mime in (("audio", self.wav, "audio/wav"), ("video", self.video, "video/mp4")):
            delegate = self.delegate()
            with self.subTest(modality=modality), patch("chameleon.models.multimodal.create_target_adapter", return_value=delegate):
                settings = {"video_fps": 5} if modality == "video" else None
                adapter = create_multimodal_adapter("gemini-model", provider="gemini", modality=modality, settings=settings)
                adapter("Count the events.", self.options, [source])
            content = delegate.complete.call_args.args[0][1]["content"][1]
            self.assertEqual(content["type"], "file")
            self.assertEqual(content["file"]["format"], mime)
            self.assertEqual(base64.b64decode(content["file"]["file_data"].split(",", 1)[1]), source.read_bytes())
            if modality == "video":
                self.assertEqual(content["file"]["video_metadata"], {"fps": 5})
                self.assertIn("provider controls", adapter.metadata["video_sampling"])

    def test_compatible_video_uses_whole_video_url(self):
        delegate = self.delegate()
        with patch("chameleon.models.multimodal.create_target_adapter", return_value=delegate):
            adapter = create_multimodal_adapter("local-video", provider="openai-compatible", modality="video", base_url="http://localhost:8000/v1")
            adapter("Count the dogs.", self.options, [self.video])
        part = delegate.complete.call_args.args[0][1]["content"][1]
        self.assertEqual(part["type"], "video_url")
        self.assertEqual(base64.b64decode(part["video_url"]["url"].split(",", 1)[1]), self.video.read_bytes())

    def test_openrouter_audio_and_video_use_responses_with_only_router_key(self):
        for modality, path in (("audio", self.wav), ("video", self.video)):
            client = Mock()
            client.responses.create.return_value = {"status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": "B"}]}]}
            constructor = Mock(return_value=client)
            with self.subTest(modality=modality), patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=constructor)}), patch.dict("os.environ", {"OPENAI_API_KEY": "wrong-provider-key", "OPENROUTER_API_KEY": "router-key"}, clear=True):
                with create_multimodal_adapter("openrouter/google/model", provider="openrouter", modality=modality) as adapter:
                    self.assertEqual(adapter("Count events.", self.options, [path]), "B")
            self.assertEqual(constructor.call_args.kwargs["api_key"], "router-key")
            self.assertEqual(constructor.call_args.kwargs["base_url"], "https://openrouter.ai/api/v1")
            payload = client.responses.create.call_args.kwargs
            self.assertEqual(payload["model"], "google/model")
            self.assertFalse(payload["stream"])
            self.assertFalse(payload["store"])
            content = payload["input"][0]["content"][1]
            self.assertEqual(content["type"], "input_" + modality)
            encoded = content["input_audio"]["data"] if modality == "audio" else content["video_url"].split(",", 1)[1]
            self.assertEqual(base64.b64decode(encoded), path.read_bytes())
            client.close.assert_called_once()

    def test_unknown_native_media_routes_fail_before_client_creation(self):
        for provider, modality in (("anthropic", "audio"), ("anthropic", "video"), ("xai", "audio"), ("xai", "video"), ("openai", "video")):
            with self.subTest(provider=provider, modality=modality), patch("chameleon.models.multimodal.create_target_adapter") as factory:
                with self.assertRaisesRegex(ValueError, "does not implement"):
                    create_multimodal_adapter("model", provider=provider, modality=modality)
                factory.assert_not_called()

    def test_csv_preserves_all_rows_numbers_and_unit_metadata(self):
        for modality in ("time_series", "sensor"):
            delegate = self.delegate()
            with self.subTest(modality=modality), patch("chameleon.models.multimodal.create_target_adapter", return_value=delegate):
                adapter = create_multimodal_adapter("model", modality=modality, settings={"units": {"temperature": "C"}})
                adapter("Which is warmer?", self.options, [self.csv])
            prompt = delegate.complete.call_args.args[0][1]["content"]
            self.assertIn(self.csv.read_bytes().decode("utf-8"), prompt)
            self.assertIn('"temperature": "C"', prompt)
            self.assertIn("2 rows", prompt)

    def test_oversize_assets_or_tables_fail_without_sending_or_truncating(self):
        for modality, path, settings in (("image", self.png, {"max_asset_bytes": 4}), ("time_series", self.csv, {"max_table_chars": 10})):
            delegate = self.delegate()
            with self.subTest(modality=modality), patch("chameleon.models.multimodal.create_target_adapter", return_value=delegate):
                adapter = create_multimodal_adapter("model", modality=modality, settings=settings)
                with self.assertRaisesRegex(ValueError, "exceeds"):
                    adapter("Question?", self.options, [path])
                delegate.complete.assert_not_called()

    def test_hash_mismatch_and_invalid_bytes_never_reach_model(self):
        delegate = self.delegate()
        with patch("chameleon.models.multimodal.create_target_adapter", return_value=delegate):
            adapter = create_multimodal_adapter("model", modality="image")
            with self.assertRaisesRegex(ValueError, "changed after validation"):
                adapter("Question?", self.options, [{"path": self.png, "sha256": "0" * 64}])
            self.png.write_text("not an image")
            with self.assertRaisesRegex(ValueError, "matching contents"):
                adapter("Question?", self.options, [self.png])
            delegate.complete.assert_not_called()

    def test_python_adapter_gets_only_prompt_choices_and_local_assets(self):
        answer = Mock(return_value="A")
        with create_multimodal_adapter("custom", provider="python", modality="image", answer_fn=answer) as adapter:
            self.assertEqual(adapter("Count objects.", self.options, [{"path": self.png, "sha256": hashlib.sha256(self.png.read_bytes()).hexdigest()}]), "A")
        answer.assert_called_once_with("Count objects.", self.options, [self.png.resolve()])
        self.assertEqual(adapter.metadata["transport"], "python-callable")

    def test_capabilities_do_not_claim_every_model_supports_a_modality(self):
        self.assertFalse(provider_capabilities("claude")["audio"]["supported"])
        self.assertTrue(provider_capabilities("grok")["image"]["supported"])
        self.assertIn("exact selected model", provider_capabilities("openai")["image"]["note"])
        self.assertIn("compatibility alone is insufficient", provider_capabilities("local")["video"]["note"])

    def test_video_fps_never_silently_dropped_on_wrong_route(self):
        with self.assertRaisesRegex(ValueError, "only by the native Gemini"):
            create_multimodal_adapter("local", provider="openai-compatible", modality="video", base_url="http://localhost:8000/v1", settings={"video_fps": 5})

    def test_openrouter_video_serializes_through_real_openai_sdk_without_network(self):
        try:
            import httpx
            from openai import OpenAI
        except ImportError:
            self.skipTest("OpenAI SDK integration runs in CI with the API extra installed.")
        requests = []

        def respond(request):
            requests.append(request)
            return httpx.Response(200, json={
                "id": "resp_test", "object": "response", "created_at": 0,
                "status": "completed", "error": None, "incomplete_details": None,
                "model": "google/test", "output": [{
                    "id": "msg_test", "type": "message", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": "B", "annotations": []}],
                }],
            })

        def client(**kwargs):
            return OpenAI(http_client=httpx.Client(transport=httpx.MockTransport(respond)), **kwargs)

        with patch("openai.OpenAI", side_effect=client):
            with create_multimodal_adapter("google/test", provider="openrouter", modality="video", api_key="test-key") as adapter:
                self.assertEqual(adapter("How many dogs?", self.options, [self.video]), "B")
        self.assertEqual(len(requests), 1)
        self.assertEqual(str(requests[0].url), "https://openrouter.ai/api/v1/responses")
        payload = json.loads(requests[0].content)
        part = payload["input"][0]["content"][1]
        self.assertEqual(part["type"], "input_video")
        self.assertEqual(base64.b64decode(part["video_url"].split(",", 1)[1]), self.video.read_bytes())

    def test_reject_invalid_csv_values_unknown_units_and_remote_urls(self):
        delegate = self.delegate()
        with patch("chameleon.models.multimodal.create_target_adapter", return_value=delegate):
            adapter = create_multimodal_adapter("model", modality="sensor")
            self.csv.write_text("time,value\n0,nan\n")
            with self.assertRaisesRegex(ValueError, "finite numbers"):
                adapter("Question?", self.options, [self.csv])
            with self.assertRaisesRegex(ValueError, "local files"):
                adapter("Question?", self.options, ["https://example.org/secret.csv"])
            delegate.complete.assert_not_called()


if __name__ == "__main__":
    unittest.main()
