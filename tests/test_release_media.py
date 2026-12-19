"""Offline regression tests for the public image, audio and video release exercises."""

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from chameleon.media.decoding import decode_asset
from chameleon.media.local import ENDPOINT, MODELS
from chameleon.media.server import complete
from scripts import release_media as media


class ReleaseMediaTests(unittest.TestCase):
    def _exercise(self, modality):
        model = MODELS[modality]
        client = MagicMock()
        calls = []
        labels = media.FIXTURES[modality]["options"]
        question = media.FIXTURES[modality]["question"]

        def predict(question_text, choices, data):
            self.assertEqual((question_text, choices), (question, labels))
            calls.append(hashlib.sha256(data).hexdigest())
            _, samples = decode_asset(modality, data)
            # A repeated choice is a valid low-accuracy model. Distinct logits
            # reflect differences in the media even if rankings are unchanged.
            return {"A": float(len(calls)), "B": -1.5}, samples

        target = SimpleNamespace(modality=modality, predict=predict)

        def respond(**request):
            return complete(request, target, audit_path)

        client.chat.completions.create.side_effect = respond
        with tempfile.TemporaryDirectory() as temp, patch.dict(
                sys.modules, {"openai": SimpleNamespace(OpenAI=lambda **kwargs: client)}):
            root = Path(temp)
            audit_path = root / "inference.jsonl"
            stream = io.StringIO()
            with redirect_stdout(stream):
                result = media.journey(root, ENDPOINT, modality, model, audit=audit_path)
            folder = root / "evidence" / modality
            self.assertEqual(json.loads((folder / "journey.json").read_text(encoding="utf-8")), result)
            self.assertEqual(json.loads(stream.getvalue().split("REAL_MEDIA_JOURNEY=")[-1]), result)
            self.assertEqual(result["target_responses"], 6)
            self.assertEqual(result["correct"], 3)
            self.assertEqual(result["score"], 50.0)
            self.assertEqual(result["resume_count"], 1)
            self.assertTrue(result["verified"])
            self.assertEqual(result["audit"]["verified_responses"], 6)
            self.assertEqual(result["audit"]["distinct_baseline_predictions"], 1)
            self.assertGreater(result["reports"]["pdf_pages"], 0)
            self.assertEqual(len(set(calls)), 6)
            self.assertCountEqual(calls, [r["asset_sha256"] for r in result["responses"]])
            with self.assertRaisesRegex(FileExistsError, "fresh directory"):
                media.journey(root, ENDPOINT, modality, model)
            if modality == "image":
                with redirect_stdout(io.StringIO()):
                    rerun = media.journey(root / "second", ENDPOINT, modality, model, audit=audit_path)
                self.assertEqual(rerun["correct"], result["correct"])
                self.assertNotEqual(rerun["run_id"], result["run_id"])
            for qid, key in media.KEYS.items():
                path = folder / (qid + media.FIXTURES[modality]["extension"])
                with self.assertRaises(AssertionError):
                    media.inspect_fixture(path, modality, "B" if key == "A" else "A")
            return result, [json.loads(line) for line in audit_path.read_text().splitlines()[:media.COUNT]]

    def test_image(self):
        result, records = self._exercise("image")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "audit.jsonl"
            for name, entries in (
                    ("missing", records[:-1]),
                    ("duplicate", records + records[:1]),
                    ("asset replaced", [dict(records[0], asset_sha256="f" * 64)] + records[1:]),
                    ("wrong label", [dict(records[0], prediction="B")] + records[1:]),
                    ("incorrect argmax", [dict(records[0], logits={"A": 1, "B": 2})] + records[1:]),
                    ("model changed", [dict(records[0], revision="b" * 40)] + records[1:]),
                    ("no media dependence", [dict(entry, logits={"A": 3, "B": 2}) for entry in records]),
            ):
                with self.subTest(name=name), self.assertRaises(AssertionError):
                    path.write_text("\n".join(map(json.dumps, entries)), encoding="utf-8")
                    media.check_audit(path, result)

    def test_audio(self):
        self._exercise("audio")

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "Requires FFmpeg")
    def test_video(self):
        result, records = self._exercise("video")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "audit.jsonl"
            for samples in ([0] * 8, list(range(8)), [0, 15]):
                records[0]["samples"] = samples
                path.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
                with self.subTest(samples=samples), self.assertRaises(AssertionError):
                    media.check_audit(path, result)
