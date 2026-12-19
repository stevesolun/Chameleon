"""Protect the loopback classifier contract without loading model weights."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from chameleon.kernel import BenchmarkKernel
from chameleon.media.local import ENDPOINT, MODELS, PROTOCOL
from chameleon.media.server import complete, parse_request
from chameleon.models.multimodal import create_multimodal_adapter
from chameleon.verification import _check_provenance
from scripts import release_media


class LocalMediaProtocolTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.asset = Path(release_media.fixture_rows(self.root, "image")[0]["asset_path"])
        client = MagicMock()
        sdk = patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=lambda **kwargs: client)})
        sdk.start()
        self.addCleanup(sdk.stop)
        self.create = client.chat.completions.create
        self.model = SimpleNamespace(modality="image", predict=lambda *args: ({"A": 2.0, "B": 1.0}, None))
        self.create.side_effect = lambda **body: complete(body, self.model)

    def _ask(self, endpoint=ENDPOINT, question="Which color?", choices=None):
        with create_multimodal_adapter(MODELS["image"], provider="openai-compatible",
                                        base_url=endpoint, modality="image") as adapter:
            return adapter(question, choices or {"A": "red", "B": "blue"}, [self.asset])

    def test_structured_prompt_preserves_embedded_labels_and_rejects_invalid_inputs(self):
        question = "Which color?\nA: literal question text"
        choices = {"A": "red\nB: still option A", "B": "blue"}
        self.assertEqual(self._ask(question=question, choices=choices), "A")
        body = self.create.call_args.kwargs
        self.assertEqual(parse_request(body, "image"), (question, choices, self.asset.read_bytes()))
        self.model.predict = lambda *args: ({"A": float("nan"), "B": 1}, None)
        with self.assertRaises(RuntimeError):
            complete(body, self.model)
        for invalid in ("https://example.org/media.png", "data:image/png;base64,!"):
            bad = deepcopy(body)
            bad["messages"][1]["content"][1]["image_url"]["url"] = invalid
            with self.subTest(url=invalid), self.assertRaises(ValueError):
                parse_request(bad, "image")
        for payload in ({}, {"question": "q", "choices": choices, "answer": "A"},
                        {"question": "q" * 32768, "choices": choices}):
            bad = deepcopy(body)
            bad["messages"][1]["content"][0]["text"] = json.dumps(payload)
            with self.subTest(fields=list(payload)), self.assertRaises(ValueError):
                parse_request(bad, "image")

    def test_invalid_or_incomplete_classifier_replies_cannot_be_scored(self):
        self.assertEqual(self._ask(), "A")
        reply = complete(self.create.call_args.kwargs, self.model)
        choice, = reply["choices"]
        self.create.side_effect = None
        for name, changes in (
            ("model", {"model": "other"}), ("revision", {"system_fingerprint": PROTOCOL + ":" + "f" * 40}),
            ("empty ID", {"id": ""}), ("missing ID", {}), ("multiple", {"choices": [choice, choice]}),
            ("cutoff", {"choices": [dict(choice, finish_reason="length")]}),
            ("unknown label", {"choices": [dict(choice, message={"content": "C"})]}),
            ("prose", {"choices": [dict(choice, message={"content": "A: red"})]}),
        ):
            self.create.return_value = dict(reply, **changes)
            if name == "missing ID":
                del self.create.return_value["id"]
            with self.subTest(case=name), self.assertRaises(ValueError):
                self._ask()
        self.create.return_value = {"choices": [{"message": {"content": "A: red"}}]}
        self.assertEqual(self._ask("https://example.org/v1"), "A: red")
        prompt = self.create.call_args.kwargs["messages"][1]["content"][0]["text"]
        self.assertEqual(prompt, "Which color?\n\nA: red\nB: blue")

    def test_matching_edits_in_adapter_and_report_conflict_with_configured_sampling(self):
        kernel = BenchmarkKernel(self.root / "projects")
        project = release_media._prepare(kernel, self.root, ENDPOINT, "image", MODELS["image"])
        directory = kernel.evaluate(project)["score"].parent
        manifest = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        summary = json.loads((directory / "score.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["configuration"]["prompt_version"], PROTOCOL)
        _check_provenance(manifest, summary)
        for metadata in (manifest["adapter_metadata"], summary["run_metadata"]):
            metadata["generation_settings"] = "different model revision"
        with self.assertRaises(ValueError):
            _check_provenance(manifest, summary)
