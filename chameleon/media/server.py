"""Serve a pinned local multiple-choice model on loopback, with no text fallback."""

import argparse
import asyncio
import base64
import binascii
import hashlib
import json
import math
from pathlib import Path
import time
import uuid

from chameleon.media.decoding import decode_asset, MAX_BYTES
from chameleon.media.local import MODELS, PROTOCOL, REVISIONS
from chameleon.models.providers import SYSTEM_PROMPT


def _unpack(content, modality):
    part = content[1]
    if modality == "audio":
        if part["type"] != "input_audio" or part["input_audio"]["format"] != "wav":
            raise ValueError("Expected a WAV upload")
        encoded = part["input_audio"]["data"]
    else:
        field = modality + "_url"
        if part["type"] != field:
            raise ValueError("Wrong media type for this server")
        prefix, _, encoded = part[field]["url"].partition(",")
        formats = {"image": ("png", "jpeg", "webp"), "video": ("mp4", "quicktime", "webm")}
        if prefix not in {f"data:{modality}/{ext};base64" for ext in formats[modality]}:
            raise ValueError("Only inline media is supported")
    data = base64.b64decode(encoded, validate=True)
    if not 0 < len(data) <= MAX_BYTES:
        raise ValueError("Empty or oversized media input")
    return data


def parse_request(body, modality):
    """Accept only Chameleon's structured prompts. Never infer labels from prose."""
    try:
        if body["model"] != MODELS[modality] or body.get("stream"):
            raise ValueError("Wrong model or streaming request")
        system, user = body["messages"]
        if (system != {"role": "system", "content": SYSTEM_PROMPT} or user["role"] != "user"
                or len(user["content"]) != 2 or user["content"][0]["type"] != "text"):
            raise ValueError("Expected one multiple-choice prompt and one asset")
        payload = json.loads(user["content"][0]["text"])
        question, choices = payload["question"], payload["choices"]
        if (set(payload) != {"question", "choices"} or not isinstance(question, str) or not question.strip()
                or not isinstance(choices, dict) or not 2 <= len(choices) <= 8
                or any(k not in tuple("ABCDEFGH") or not isinstance(v, str) or not v.strip() for k, v in choices.items())
                or len(question) + sum(map(len, choices.values())) > 32768):
            raise ValueError("Invalid local multiple-choice prompt")
        return question, choices, _unpack(user["content"], modality)
    except (KeyError, TypeError, IndexError, AttributeError, binascii.Error, RecursionError) as exc:
        raise ValueError("Invalid Chameleon media request") from exc


class LocalModel:
    """Score complete question/choice pairs, in their supplied order, on CPU."""

    def __init__(self, modality, offline=False):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import (
            AutoTokenizer, CLIPImageProcessor, CLIPModel, ClapFeatureExtractor,
            ClapModel, VideoMAEImageProcessor, XCLIPModel,
        )

        self.modality = modality
        self.torch = torch
        torch.set_num_threads(min(4, torch.get_num_threads()))
        safe = modality == "video"
        files = ["config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
                 "merges.txt", "vocab.json", "special_tokens_map.json",
                 "model.safetensors" if safe else "pytorch_model.bin"]
        directory = snapshot_download(MODELS[modality], revision=REVISIONS[modality], token=False,
                                      allow_patterns=files, local_files_only=offline)
        model_cls, processor_cls = {
            "image": (CLIPModel, CLIPImageProcessor),
            "audio": (ClapModel, ClapFeatureExtractor),
            "video": (XCLIPModel, VideoMAEImageProcessor),
        }[modality]
        self.processor = processor_cls.from_pretrained(directory, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        self.model = model_cls.from_pretrained(directory, use_safetensors=safe, weights_only=True,
                                               local_files_only=True).eval()
        # CLAP uses RoBERTa position IDs, offset by its padding index.
        self.limit = self.model.config.text_config.max_position_embeddings - (2 if modality == "audio" else 0)

    def predict(self, question, choices, data):
        inputs = self.tokenizer([question + " " + value for value in choices.values()],
                                padding=True, truncation=False, return_tensors="pt")
        if inputs["input_ids"].shape[-1] > self.limit:
            raise ValueError(f"A question/choice pair exceeds {self.limit} tokens. Shorten it and retry.")
        asset, samples = decode_asset(self.modality, data)
        if self.modality == "audio":
            media = self.processor(asset, sampling_rate=48000, return_tensors="pt")
        else:
            media = self.processor(asset, return_tensors="pt")
        with self.torch.inference_mode():
            output = self.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], **media)
            scores = getattr(output, "logits_per_" + self.modality)
            if tuple(scores.shape) != (1, len(choices)):
                raise RuntimeError("Unexpected media model output shape")
            return dict(zip(choices, scores[0].tolist())), samples


def complete(body, model, audit=None):
    modality = model.modality
    question, choices, data = parse_request(body, modality)
    logits, samples = model.predict(question, choices, data)
    if list(logits) != list(choices) or not all(math.isfinite(x) for x in logits.values()):
        raise RuntimeError("Missing or non-finite similarity scores")
    prediction = max(logits, key=logits.get)
    identifier = "chatcmpl-" + uuid.uuid4().hex
    if audit is not None:
        record = {"response_id": identifier, "asset_sha256": hashlib.sha256(data).hexdigest(),
                  "modality": modality, "model": MODELS[modality], "revision": REVISIONS[modality],
                  "logits": logits, "prediction": prediction, "samples": samples}
        with audit.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    return {"object": "chat.completion", "id": identifier, "created": int(time.time()),
            "model": MODELS[modality], "system_fingerprint": PROTOCOL + ":" + REVISIONS[modality],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": prediction},
                         "finish_reason": "stop"}]}


def application(model, audit):
    from aiohttp import web

    app = web.Application(client_max_size=12 * 1024 * 1024)
    busy = asyncio.Lock()

    async def describe(request):
        return web.json_response({"object": "list", "data": [{"object": "model", "id": MODELS[model.modality],
                                  "revision": REVISIONS[model.modality], "modality": model.modality}]})

    async def chat(request):
        if request.content_type != "application/json" or request.headers.get("Origin"):
            raise web.HTTPForbidden()
        if busy.locked():
            raise web.HTTPTooManyRequests(text="Local model busy. Retry after the current prediction.")
        async with busy:
            try:
                result = await asyncio.to_thread(complete, await request.json(), model, audit)
            except (ValueError, OSError, ImportError) as exc:
                print(f"Media input rejected ({type(exc).__name__}).", flush=True)
                return web.json_response({"error": {"message": "Check the media, question length and model selection."}},
                                         status=400)
            return web.json_response(result)

    app.router.add_get("/v1/models", describe)
    app.router.add_post("/v1/chat/completions", chat)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modality", choices=MODELS, required=True)
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--offline", action="store_true", help="Require cached weights, with no download")
    parser.add_argument("--audit", type=Path, help="Append local input hashes, sample indices and scores as JSON lines")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Use a port between 1 and 65535.")
    if args.audit:
        args.audit.parent.mkdir(parents=True, exist_ok=True)
    try:
        from aiohttp import web
        print(f"Loading {MODELS[args.modality]} at {REVISIONS[args.modality]} on CPU.", flush=True)
        model = LocalModel(args.modality, args.offline)
    except ImportError as exc:
        parser.error(f'{exc}\nWith Python 3.11 or 3.12, run python -m pip install "chameleon-eval[ui,local-media]"')
    web.run_app(application(model, args.audit), host="127.0.0.1", port=args.port, access_log=None)


if __name__ == "__main__":
    main()
