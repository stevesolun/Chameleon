"""Real SDK serialization at the HTTP boundary, without paid provider requests.

The transport is replaced, not Chameleon's adapter or LiteLLM's completion.
Live provider acceptance is separately exercised by the opt-in live suite.
"""

import importlib.util
import json
import os
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs

from chameleon.models.providers import create_target_adapter


HAS_OPENAI = importlib.util.find_spec("openai") is not None
HAS_LITELLM = importlib.util.find_spec("litellm") is not None


def chat_response(model="contract-model", *, cost=False):
    usage = {"prompt_tokens": 13, "completion_tokens": 1, "total_tokens": 14,
             "prompt_tokens_details": {"cached_tokens": 3},
             "completion_tokens_details": {"reasoning_tokens": 0}}
    if cost:
        usage["cost"] = 0.000042
    return {"id": "chatcmpl-contract", "object": "chat.completion", "created": 1,
            "model": model, "choices": [{"index": 0, "message": {"role": "assistant", "content": "B"},
                                           "finish_reason": "stop"}], "usage": usage}


@unittest.skipUnless(HAS_OPENAI, "Installed OpenAI SDK HTTP contracts run in UI/provider CI")
class OpenAIHTTPContracts(unittest.TestCase):
    def test_real_sdk_serializes_exact_destination_and_extracts_usage(self):
        import httpx
        calls = []

        def send(client, request, **kwargs):
            calls.append(request)
            return httpx.Response(200, json=chat_response(), headers={"x-request-id": "req-contract"}, request=request)

        with patch.object(httpx.Client, "send", send), patch.dict(os.environ, {"OPENAI_BASE_URL": "https://unselected.example/v1"}):
            with create_target_adapter("contract-model", api_key="selected-contract-key", max_output_tokens=16) as adapter:
                self.assertEqual(adapter("Which option is second?", {"A": "first", "B": "second"}), "B")
                self.assertEqual(adapter.last_call["usage"]["input_tokens"], 13)
                self.assertEqual(adapter.last_call["usage"]["output_tokens"], 1)
                self.assertEqual(adapter.last_call["usage"]["cache_read_tokens"], 3)
                self.assertEqual(adapter.last_call["request_id"], "req-contract")
                self.assertIsNone(adapter.last_call["cost"])
                self.assertNotIn("selected-contract-key", json.dumps(adapter.last_call))
        self.assertEqual(len(calls), 1)
        request = calls[0]
        self.assertEqual(str(request.url), "https://api.openai.com/v1/chat/completions")
        self.assertEqual(request.headers["authorization"], "Bearer selected-contract-key")
        body = json.loads(request.content)
        self.assertEqual(body["model"], "contract-model")
        self.assertEqual(body["max_completion_tokens"], 16)
        self.assertEqual(body["messages"][1]["content"], "Which option is second?\n\nA: first\nB: second")
        self.assertNotIn("answer", body)

    def test_provider_429_has_no_sdk_retry_and_no_diagnostic_in_telemetry(self):
        import httpx
        calls = []

        def send(client, request, **kwargs):
            calls.append(request)
            return httpx.Response(429, request=request, headers={"retry-after": "0"},
                                  json={"error": {"message": "private-provider-diagnostic", "type": "rate_limit", "code": "rate_limit"}})

        with patch.object(httpx.Client, "send", send):
            with create_target_adapter("contract-model", api_key="selected-contract-key") as adapter:
                with self.assertRaises(Exception):
                    adapter("Question?", {"A": "first", "B": "second"})
                self.assertEqual(adapter.last_call["status"], "error")
                self.assertEqual(adapter.last_call["usage_source"], "unavailable")
                self.assertNotIn("private-provider-diagnostic", json.dumps(adapter.last_call))
                self.assertNotIn("selected-contract-key", json.dumps(adapter.last_call))
        self.assertEqual(len(calls), 1)

    def test_custom_server_does_not_borrow_hosted_key_and_uses_compatible_token_cap(self):
        import httpx
        calls = []

        def send(client, request, **kwargs):
            calls.append(request)
            return httpx.Response(200, request=request, json=chat_response())

        with patch.object(httpx.Client, "send", send), patch.dict(os.environ, {"OPENAI_API_KEY": "never-forward"}):
            with create_target_adapter("local/quantized", provider="openai-compatible", base_url="http://localhost:8080/v1", max_output_tokens=12) as adapter:
                self.assertEqual(adapter("Question?", {"A": "first", "B": "second"}), "B")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].headers["authorization"], "Bearer not-required")
        self.assertEqual(json.loads(calls[0].content)["max_tokens"], 12)


@unittest.skipUnless(HAS_LITELLM, "Installed native provider SDK contracts run in provider-enabled CI")
class NativeHTTPContracts(unittest.TestCase):
    def setUp(self):
        # Some SDK metadata loads lazily on the first Anthropic request.
        # Keep the bundled files selected through both import and inference.
        local_metadata = patch.dict(os.environ, {
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS": "True",
            "LITELLM_TELEMETRY": "False",
            "DO_NOT_TRACK": "1",
        })
        local_metadata.start()
        self.addCleanup(local_metadata.stop)

    def test_missing_upstream_usage_stays_unknown_after_sdk_normalization(self):
        import httpx
        import litellm
        calls = []

        def send(client, request, **kwargs):
            calls.append(request)
            self.assertEqual(request.url.host, "openrouter.ai")
            payload = chat_response("anthropic/claude-3.5-haiku")
            payload.pop("usage")
            return httpx.Response(200, request=request, json=payload)

        with patch.object(httpx.Client, "send", send), patch.object(litellm, "suppress_debug_info", True):
            with create_target_adapter("anthropic/claude-3.5-haiku", provider="openrouter", api_key="contract-key", max_output_tokens=16) as adapter:
                self.assertEqual(adapter("Question?", {"A": "first", "B": "second"}), "B")
                self.assertEqual(adapter.last_call["usage"], {})
                self.assertEqual(adapter.last_call["usage_source"], "unavailable")
        self.assertEqual(len(calls), 1)

    def test_native_translations_use_selected_host_key_model_and_reported_usage(self):
        import httpx
        import litellm
        cases = [
            ("anthropic", "claude-3-5-haiku-20241022", "api.anthropic.com"),
            ("gemini", "gemini-2.0-flash", "generativelanguage.googleapis.com"),
            ("xai", "grok-3-mini", "api.x.ai"),
            ("openrouter", "anthropic/claude-3.5-haiku", "openrouter.ai"),
            ("mistral", "mistral-small-latest", "api.mistral.ai"),
        ]
        for provider, model, host in cases:
            with self.subTest(provider=provider):
                calls = []

                def send(client, request, **kwargs):
                    calls.append(request)
                    if request.url.host != host:
                        raise AssertionError("Unexpected HTTP destination: " + request.url.host)
                    if provider == "anthropic":
                        payload = {"id": "msg-contract", "type": "message", "role": "assistant", "model": model,
                                   "content": [{"type": "text", "text": "B"}], "stop_reason": "end_turn",
                                   "stop_sequence": None, "usage": {"input_tokens": 13, "output_tokens": 1}}
                    elif provider == "gemini":
                        payload = {"candidates": [{"content": {"role": "model", "parts": [{"text": "B"}]},
                                                   "finishReason": "STOP", "index": 0}],
                                   "usageMetadata": {"promptTokenCount": 13, "candidatesTokenCount": 1, "totalTokenCount": 14},
                                   "modelVersion": model, "responseId": "gemini-contract"}
                    else:
                        payload = chat_response(model, cost=provider == "openrouter")
                    return httpx.Response(200, request=request, headers={"x-request-id": "req-contract"}, json=payload)

                with patch.object(httpx.Client, "send", send), patch("socket.socket.connect", side_effect=AssertionError("Network is forbidden in an HTTP contract test")), patch.object(litellm, "suppress_debug_info", True), patch.dict(os.environ, {"OPENAI_API_KEY": "wrong-hosted-key"}):
                    with create_target_adapter(model, provider=provider, api_key="selected-native-key", max_output_tokens=16, timeout_seconds=5) as adapter:
                        self.assertEqual(adapter("Select the second option.", {"A": "first", "B": "second"}), "B")
                        self.assertEqual(adapter.last_call["usage"]["input_tokens"], 13)
                        self.assertEqual(adapter.last_call["usage"]["output_tokens"], 1)
                        self.assertNotIn("selected-native-key", json.dumps(adapter.last_call))
                self.assertEqual(len(calls), 1)
                request = calls[0]
                body = json.loads(request.content)
                self.assertNotIn("wrong-hosted-key", str(request.headers) + str(request.url))
                if provider == "anthropic":
                    self.assertEqual(request.headers["x-api-key"], "selected-native-key")
                    self.assertEqual(body["model"], model)
                    self.assertEqual(body["max_tokens"], 16)
                    self.assertEqual(body["messages"][0]["role"], "user")
                elif provider == "gemini":
                    key = request.headers.get("x-goog-api-key") or parse_qs(request.url.query.decode()).get("key", [None])[0]
                    self.assertEqual(key, "selected-native-key")
                    self.assertIn(model, request.url.path)
                    # LiteLLM 1.112 uses the original proto field name. Google
                    # ProtoJSON accepts both it and its lowerCamelCase alias:
                    # https://protobuf.dev/programming-guides/json/#field-names-as-json-keys
                    generation = body["generationConfig"]
                    self.assertEqual(generation.get("maxOutputTokens", generation.get("max_output_tokens")), 16)
                else:
                    self.assertEqual(request.headers["authorization"], "Bearer selected-native-key")
                    self.assertEqual(body["model"], model)
                    self.assertEqual(body.get("max_tokens", body.get("max_completion_tokens")), 16)


if __name__ == "__main__":
    unittest.main()
