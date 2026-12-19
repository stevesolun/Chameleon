"""Small provider adapters around existing inference clients.

No server, model downloader, or provider-specific scoring lives here. Native
Claude, Gemini, Grok, and OpenRouter calls are translated by optional LiteLLM.
Local serving tools use their existing OpenAI-compatible HTTP interfaces.
"""

import os
import time
from typing import Callable, Dict, Optional
from urllib.parse import urlsplit
from chameleon.models.usage import response_telemetry, validate_call_options

PROMPT_VERSION = "chameleon-answer-v2"
SYSTEM_PROMPT = (
    "Answer the multiple-choice question. Select exactly one of the supplied "
    "option labels. Return only that label, without explanation."
)
REFERENCE_SYSTEM_PROMPT = "Answer the question. Return only the concise answer, without explanation or commentary."


def answer_prompt(question, options):
    """Build target messages from question/choices only, never a reference."""
    if options:
        return SYSTEM_PROMPT, question + "\n\n" + "\n".join(f"{key}: {value}" for key, value in options.items())
    return REFERENCE_SYSTEM_PROMPT, question

PROVIDER_SPECS = {
    "openai": {"label": "OpenAI", "api_key_env": "OPENAI_API_KEY", "model_prefix": "", "adapter": "openai-compatible"},
    "anthropic": {"label": "Anthropic / Claude", "api_key_env": "ANTHROPIC_API_KEY", "model_prefix": "anthropic/", "adapter": "litellm"},
    "mistral": {"label": "Mistral", "api_key_env": "MISTRAL_API_KEY", "model_prefix": "mistral/", "adapter": "litellm"},
    "gemini": {"label": "Google / Gemini", "api_key_env": "GEMINI_API_KEY", "model_prefix": "gemini/", "adapter": "litellm"},
    "xai": {"label": "xAI / Grok", "api_key_env": "XAI_API_KEY", "model_prefix": "xai/", "adapter": "litellm"},
    "openrouter": {"label": "OpenRouter", "api_key_env": "OPENROUTER_API_KEY", "model_prefix": "openrouter/", "adapter": "litellm"},
    "openai-compatible": {"label": "Local / OpenAI-compatible", "api_key_env": None, "model_prefix": "", "adapter": "openai-compatible"},
    "python": {"label": "Python callable", "api_key_env": None, "model_prefix": "", "adapter": "python-callable"},
}

_ALIASES = {"grok": "xai", "claude": "anthropic", "google": "gemini", "local": "openai-compatible", "openai_compatible": "openai-compatible"}


def validate_endpoint(base_url: Optional[str]) -> Optional[str]:
    """Validate a user-selected endpoint without retaining credentials in URLs."""
    if base_url is None:
        return None
    if not isinstance(base_url, str):
        raise ValueError("base_url must be an http(s) URL.")
    base_url = base_url.strip().rstrip("/")
    parsed = urlsplit(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("base_url must be an http(s) URL, such as http://localhost:1234/v1.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Do not put credentials, query strings, or fragments in base_url.")
    try:
        parsed.port
    except ValueError as exc:
        raise ValueError("base_url contains an invalid port.") from exc
    return base_url


def provider_name(provider: str = "openai") -> str:
    """Normalize a provider ID or documented alias without resolving an endpoint."""
    if not isinstance(provider, str):
        raise ValueError("Choose a provider: " + ", ".join(PROVIDER_SPECS))
    provider = provider.strip().lower()
    provider = _ALIASES.get(provider, provider)
    if provider not in PROVIDER_SPECS:
        raise ValueError("Unknown provider. Choose one of: " + ", ".join(PROVIDER_SPECS))
    return provider


def normalize_provider(provider: str = "openai", base_url: Optional[str] = None) -> str:
    """Return the canonical provider and validate destination compatibility."""
    provider = provider_name(provider)
    base_url = validate_endpoint(base_url)
    # Compatibility with the original base_url-only public API.
    if provider == "openai" and base_url:
        provider = "openai-compatible"
    if base_url and provider != "openai-compatible":
        raise ValueError("Custom base URLs require provider='openai-compatible'; native provider routes use their own endpoints.")
    if provider == "openai-compatible" and not base_url:
        raise ValueError("Provide base_url for the OpenAI-compatible server you already run.")
    return provider


def get_provider_api_key(provider: str, api_key: Optional[str] = None) -> Optional[str]:
    """Resolve only the selected provider's key; never borrow another key."""
    if provider not in PROVIDER_SPECS:
        raise ValueError("Unknown provider: " + str(provider))
    if provider == "python":
        return None
    env_name = PROVIDER_SPECS[provider]["api_key_env"]
    key = api_key if api_key is not None else (os.getenv(env_name) if env_name else None)
    if key is not None and not isinstance(key, str):
        raise ValueError("api_key must be a string.")
    key = key.strip() if key else ""
    if provider == "openai-compatible":
        return key or "not-required"
    if not key:
        raise ValueError(f"Set {env_name} or pass api_key for {PROVIDER_SPECS[provider]['label']}.")
    return key


def _response_text(response) -> str:
    """Read normalized chat completions without including provider diagnostics."""
    if isinstance(response, dict):
        content = response["choices"][0]["message"].get("content")
    else:
        content = response.choices[0].message.content
    if content is None:
        return ""
    if not isinstance(content, str):
        raise TypeError("The target adapter returned nontext content for a text benchmark.")
    return content


class TargetAdapter:
    """Callable inference connection whose public metadata contains no keys."""

    def __init__(self, metadata, complete_fn=None, answer_fn=None, close_fn=None, telemetry_fn=None):
        self.metadata = dict(metadata)
        self._complete_fn = complete_fn
        self._answer_fn = answer_fn
        self._close_fn = close_fn
        self._telemetry_fn = telemetry_fn
        self.last_call = None

    def _invoke(self, function, *args):
        started = time.perf_counter()
        self.last_call = {"status": "running", "usage": {}, "usage_source": "unavailable",
                          "request_id": None, "response_id": None, "cost": None, "cost_estimate": None}
        try:
            result = function(*args)
            self.last_call["status"] = "completed"
            return result
        except BaseException as exc:
            self.last_call.update(status="interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "error",
                                  error_type=type(exc).__name__)
            raise
        finally:
            if self._telemetry_fn is not None:
                self.last_call.update(self._telemetry_fn() or {})
            self.last_call["latency_seconds"] = time.perf_counter() - started

    def __call__(self, question: str, options: Dict[str, str]) -> str:
        if self._answer_fn is not None:
            return self._invoke(self._answer_fn, question, dict(options))
        system, prompt = answer_prompt(question, options)
        return self.complete([
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ])

    def complete(self, messages) -> str:
        """Complete explicit messages for modules using the same connection."""
        if self._complete_fn is None:
            raise ValueError("A question/options Python callable does not implement generic chat completion.")
        return self._invoke(self._complete_fn, messages)

    def close(self):
        if self._close_fn is not None:
            self._close_fn()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def create_target_adapter(
    model: str,
    provider: str = "openai",
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    answer_fn: Optional[Callable[[str, Dict[str, str]], str]] = None,
    timeout_seconds: float = 60.0,
    max_output_tokens: Optional[int] = None,
) -> TargetAdapter:
    """Create an adapter without model discovery or inference calls.

    The model ID is supplied by the user. LiteLLM receives only the provider's
    routing prefix plus that ID. No default temperature is forced. Retry and
    fallback behavior is disabled so missing responses remain visible.
    """
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Provide the exact target model ID.")
    model = model.strip()
    timeout_seconds, max_output_tokens = validate_call_options(timeout_seconds, max_output_tokens)
    provider = provider_name(provider)
    if answer_fn is not None:
        if provider not in ("openai", "python") or base_url:
            raise ValueError("Use provider='python' with answer_fn and no base_url.")
        if not callable(answer_fn):
            raise ValueError("answer_fn must be callable.")
        provider = "python"
    provider = normalize_provider(provider, base_url)
    base_url = validate_endpoint(base_url)
    spec = PROVIDER_SPECS[provider]
    metadata = {
        "model": model, "provider": provider, "adapter": spec["adapter"],
        "prompt_version": PROMPT_VERSION, "max_retries": 0,
        "generation_settings": "SDK/provider defaults; independent request for every row; no forced temperature",
        "runtime": {"timeout_seconds": timeout_seconds, "max_output_tokens": max_output_tokens},
    }
    if provider == "python":
        if answer_fn is None:
            raise ValueError("provider='python' requires answer_fn(question, options).")
        metadata["generation_settings"] = "Python callable controls generation; independent call for every row"
        return TargetAdapter(metadata, answer_fn=answer_fn)

    key = get_provider_api_key(provider, api_key)
    if spec["adapter"] == "openai-compatible":
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("Install the API client with: pip install 'chameleon-eval[openai]'") from exc
        # Passing the official base explicitly also avoids an ambient URL
        # changing the destination while reusing an OpenAI credential.
        from chameleon.media.local import local_modality, PROTOCOL, REVISIONS
        endpoint = base_url or "https://api.openai.com/v1"
        media = local_modality(provider, model, endpoint)
        client = OpenAI(api_key=key, base_url=endpoint, timeout=timeout_seconds, max_retries=0)
        metadata["endpoint"] = endpoint
        observed = {}

        def complete(messages):
            observed.clear()
            options = {}
            if max_output_tokens is not None:
                options["max_completion_tokens" if provider == "openai" else "max_tokens"] = max_output_tokens
            response = client.chat.completions.create(model=model, messages=messages, **options)
            if media:
                item = response if isinstance(response, dict) else response.model_dump()
                if item.get("model") != model or item.get("system_fingerprint") != PROTOCOL + ":" + REVISIONS[media]:
                    raise ValueError("The response does not match the requested local media model revision.")
                predictions = item.get("choices")
                facts = response_telemetry(item)
                if (not isinstance(predictions, list) or len(predictions) != 1
                        or facts.get("finish_reason") != "stop" or not facts["response_id"]):
                    raise ValueError("Expected exactly one complete and identified local media prediction.")
            observed.update(response_telemetry(response))
            return _response_text(response)

        return TargetAdapter(metadata, complete_fn=complete, close_fn=client.close, telemetry_fn=lambda: dict(observed))

    try:
        from litellm import completion
    except ImportError as exc:
        raise ImportError("Install provider adapters with: pip install 'chameleon-eval[providers]'") from exc
    prefix = spec["model_prefix"]
    routed_model = model if model.startswith(prefix) else prefix + model
    metadata["routed_model"] = routed_model
    observed = {}

    def complete(messages):
        observed.clear()
        options = {"max_tokens": max_output_tokens} if max_output_tokens is not None else {}
        response = completion(
            # Follow LiteLLM's documented prefix-only routing. Supplying both
            # a prefixed model and custom_llm_provider can bypass prefix
            # stripping in some versions and send an invalid upstream ID.
            model=routed_model,
            messages=messages, api_key=key,
            num_retries=0, max_retries=0, timeout=timeout_seconds,
            fallbacks=[], caching=False,
            **options,
        )
        observed.update(response_telemetry(response, source="sdk_normalized_response", currency="USD" if provider == "openrouter" else None))
        return _response_text(response)

    return TargetAdapter(metadata, complete_fn=complete, telemetry_fn=lambda: dict(observed))
