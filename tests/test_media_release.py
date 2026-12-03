"""Release journeys with real media and asset-derived, explicitly non-LLM targets.

The callable checks the fixture's actual structural answer on every request.
This exercises media execution, review and reporting, not live vision/audio AI.
Only question rewriting is mocked in the question/joint protocol tests.
"""

import contextlib
import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
import wave
import zipfile

import numpy as np
import pandas as pd

from chameleon.cli.commands import main
from chameleon.kernel import BenchmarkKernel
from chameleon.media.assets import sha256_file
from chameleon.media.transforms import available_transforms, validate_asset
from chameleon.ui import create_benchmark_project, report_archive


HAS_VIDEO = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


class MediaReleaseJourneys(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.projects = self.root / "projects"
        self.kernel = BenchmarkKernel(self.projects)

    def invoke(self, *args):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = main([*args, "--projects-dir", str(self.projects)])
        self.assertEqual(code, 0, errors.getvalue())
        return output.getvalue()

    def fixture(self, modality):
        if modality == "image":
            from PIL import Image
            path = self.root / "picture.png"
            Image.fromarray(np.arange(24 * 32 * 3, dtype=np.uint8).reshape(24, 32, 3)).save(path)
            question = "How many columns of pixels does this image contain?"
            rewrite = "What is the count of pixel columns in the supplied image?"
            count, invariant = 32, "Preserve the image width of thirty-two pixels."
        elif modality == "audio":
            path = self.root / "recording.wav"
            samples = (np.sin(np.arange(800) / 11) * 8000).astype("<i2")
            with wave.open(str(path), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(8000)
                stream.writeframes(samples.tobytes())
            question = "How many audio channels does this recording contain?"
            rewrite = "What is the channel count of the supplied audio recording?"
            count, invariant = 1, "Preserve the single audio channel."
        elif modality == "video":
            path = self.root / "clip.mp4"
            subprocess.run([
                "ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                "testsrc2=size=32x32:rate=5:duration=1", "-f", "lavfi", "-i",
                "sine=frequency=440:duration=1", "-c:v", "libx264", "-c:a", "aac",
                "-shortest", str(path),
            ], check=True, capture_output=True, timeout=30)
            question = "How many video frames does this clip contain?"
            rewrite = "What is the total frame count in the supplied video clip?"
            count, invariant = 5, "Preserve all five video frames and their timing."
        else:
            path = self.root / (modality + ".csv")
            path.write_text("time,value\n0,2\n1,5\n2,3\n", encoding="utf-8")
            question = "How many sample rows does this table contain?"
            rewrite = "What is the number of sample rows in the supplied table?"
            count, invariant = 3, "Preserve every sample row and the time column."
        frame = pd.DataFrame([{
            "question_id": "001", "subject": "Structural calibration", "question": question,
            "answer_options": json.dumps({"A": str(count), "B": str(count + 1)}),
            "correct_answer": "A", "asset_path": str(path), "invariants": invariant,
        }])
        return frame, path, rewrite, count

    def count_asset(self, modality, path):
        if modality == "image":
            from PIL import Image
            with Image.open(path) as image:
                return image.width
        if modality == "audio":
            with wave.open(str(path)) as audio:
                return audio.getnchannels()
        if modality == "video":
            return validate_asset(path, modality)["frames"]
        return len(pd.read_csv(path))

    def exercise(self, modality, transform, axis="media"):
        frame, source, rewrite, count = self.fixture(modality)
        name = "_".join((modality, transform, axis))
        # This is the same creation helper invoked by the dashboard.
        project = create_benchmark_project(
            frame, name, "structural-calibration", self.projects, [0, .5, 1], 1,
            provider="python", modality=modality,
            experiment={"axis": axis, "transform": transform, "seed": 31},
        )
        original_hash = sha256_file(source)
        if axis == "media":
            with patch("chameleon.models.providers.create_target_adapter") as generator:
                generated = self.kernel.generate_variants(project)
            generator.assert_not_called()
        else:
            adapter = Mock()
            adapter.__enter__ = Mock(return_value=adapter)
            adapter.__exit__ = Mock(return_value=False)
            adapter.complete.return_value = rewrite
            with patch("chameleon.models.providers.create_target_adapter", return_value=adapter):
                generated = self.kernel.generate_variants(project, model="fixture-rewriter", provider="openai")
            self.assertEqual(adapter.complete.call_count, 2)
        self.assertEqual(generated["status"], "complete", generated)
        rows = self.kernel.load_variants(project)
        self.assertEqual(rows.question_id.tolist(), ["001"] * 3)
        self.assertEqual(rows.miu.tolist(), [0, .5, 1])
        self.assertEqual(sha256_file(source), original_hash)
        self.assertEqual(rows.asset_sha256.iloc[0], original_hash)
        self.assertEqual(rows.distorted_question.iloc[0], frame.question.iloc[0])
        self.assertTrue(rows.loc[rows.miu.gt(0), "semantic_review"].eq("unreviewed").all())
        for row in rows.itertuples():
            asset = project.project_dir / row.asset_path
            self.assertEqual(self.count_asset(modality, asset), count)
            self.assertEqual(row.question_mu, row.miu if axis != "media" else 0)
            self.assertEqual(row.media_mu, row.miu if axis != "question" else 0)
        if axis == "question":
            self.assertEqual(rows.asset_sha256.nunique(), 1)
        else:
            self.assertTrue(rows.loc[rows.miu.gt(0), "asset_sha256"].ne(original_hash).all())

        target = Mock(side_effect=lambda question, choices, assets: next(
            key for key, value in choices.items() if value == str(self.count_asset(modality, assets[0]))
        ))
        with self.assertRaisesRegex(ValueError, "Approve"):
            self.kernel.evaluate(project, answer_fn=target)
        target.assert_not_called()
        # The fixture's answer is checked from decoded assets before approval.
        self.invoke("review", "-p", name, "--approve", "--all", "--reviewer", "Structural fixture test",
                    "--reason", "Decoded every asset and confirmed the unchanged structural answer and paraphrase.")
        reloaded = BenchmarkKernel(self.projects).load_project(name)
        reviewed = self.kernel.load_variants(reloaded)
        self.assertTrue(reviewed.loc[reviewed.miu.gt(0), "review_fingerprint"].str.len().eq(64).all())
        output = self.kernel.evaluate(reloaded, answer_fn=target)
        self.assertEqual(target.call_count, 3)
        summary = json.loads(output["score"].read_text(encoding="utf-8"))
        self.assertEqual(summary["chameleon_score"], 100)
        self.assertEqual(summary["coverage"]["completed"], 3)
        self.assertEqual(summary["experimental_design"]["modality"], modality)
        self.assertEqual(summary["experimental_design"]["axis"], axis)
        # CLI and dashboard download exactly the saved kernel result.
        terminal = self.invoke("report", "-p", name)
        self.assertIn("Chameleon Score 100.00 / 100", terminal)
        self.assertIn("Modality: " + modality, terminal)
        cli = json.loads(self.invoke("report", "-p", name, "--json"))
        self.assertEqual(cli["summary"], summary)
        settings = json.loads(self.invoke("settings", "-p", name, "--json"))
        self.assertEqual(settings["levels"], [0, .5, 1])
        self.assertEqual(settings["axis"], axis)
        self.assertEqual(settings["transform"], transform)
        with zipfile.ZipFile(io.BytesIO(report_archive(output["report"].parent))) as bundle:
            self.assertEqual(set(bundle.namelist()), {"REPORT.md", "score.json", "results.csv", "failures.csv"})
            self.assertEqual(json.loads(bundle.read("score.json")), summary)

        before = reviewed.to_dict("records")
        with patch("chameleon.models.providers.create_target_adapter") as no_repeat_generator:
            self.assertEqual(self.kernel.generate_variants(reloaded)["status"], "complete")
        no_repeat_generator.assert_not_called()
        self.assertEqual(self.kernel.load_variants(reloaded).to_dict("records"), before)

    def test_every_image_audio_and_table_transform_across_ui_kernel_cli(self):
        for modality in ("image", "audio", "time_series", "sensor"):
            for transform in available_transforms(modality):
                with self.subTest(modality=modality, transform=transform):
                    self.exercise(modality, transform)

    @unittest.skipUnless(HAS_VIDEO, "FFmpeg required for full video release journeys")
    def test_every_video_transform_across_ui_kernel_cli(self):
        for transform in available_transforms("video"):
            with self.subTest(transform=transform):
                self.exercise("video", transform)

    def test_question_and_joint_axes_for_images_audio_and_tables(self):
        for modality in ("image", "audio", "time_series", "sensor"):
            for axis in ("question", "joint"):
                with self.subTest(modality=modality, axis=axis):
                    self.exercise(modality, next(iter(available_transforms(modality))), axis)

    @unittest.skipUnless(HAS_VIDEO, "FFmpeg required for full video release journeys")
    def test_question_and_joint_axes_for_full_video(self):
        for axis in ("question", "joint"):
            with self.subTest(axis=axis):
                self.exercise("video", "brightness", axis)

    def reviewed_image(self):
        frame, _, _, _ = self.fixture("image")
        project = self.kernel.create_project(frame, "image", "fixture", [0, 1], modality="image",
            provider="python", experiment={"axis": "media", "transform": "brightness"})
        self.kernel.generate_variants(project)
        self.kernel.review_variants(project, reviewer="Structural fixture test", reason="Decoded width stays thirty-two pixels.")
        return project

    def test_asset_transport_limit_fails_before_first_target_request(self):
        project = self.reviewed_image()
        project = self.kernel.configure(project, transport={"max_asset_bytes": 1})
        target = Mock(return_value="A")
        with self.assertRaisesRegex(ValueError, "max_asset_bytes"):
            self.kernel.evaluate(project, answer_fn=target)
        target.assert_not_called()
        self.assertEqual(list(project.results_dir.rglob("score.json")), [])

    def test_request_failure_withholds_score_and_retains_media_evidence(self):
        project = self.reviewed_image()
        target = Mock(side_effect=["A", TimeoutError("PRIVATE_PROVIDER_DIAGNOSTIC")])
        output = self.kernel.evaluate(project, answer_fn=target)
        summary = json.loads(output["score"].read_text(encoding="utf-8"))
        self.assertEqual(summary["status"], "incomplete")
        self.assertIsNone(summary["chameleon_score"])
        self.assertEqual(summary["coverage"]["completed"], 1)
        report = json.loads(self.invoke("report", "-p", "image", "--json"))
        self.assertEqual(len(report["failures"]), 1)
        failure = report["failures"][0]
        self.assertEqual(failure["evaluation_error"], "TimeoutError")
        self.assertTrue((project.project_dir / failure["asset_path"]).is_file())
        for path in output["report"].parent.iterdir():
            self.assertNotIn("PRIVATE_PROVIDER_DIAGNOSTIC", path.read_text(encoding="utf-8"))

    def test_rejected_variant_remains_blocked_after_reloading_from_cli(self):
        project = self.reviewed_image()
        row = self.kernel.load_variants(project).query("miu > 0").iloc[0]
        self.invoke("review", "-p", "image", "--reject", "--distortion-id", row.distortion_id,
                    "--reviewer", "Fixture rejection", "--reason", "Deliberately testing a rejected review state.")
        target = Mock(return_value="A")
        with self.assertRaisesRegex(ValueError, "Approve"):
            self.kernel.evaluate(self.kernel.load_project("image"), answer_fn=target, require_review=False)
        target.assert_not_called()

    def test_wrong_asset_modality_does_not_leave_a_project(self):
        audio_frame, _, _, _ = self.fixture("audio")
        with self.assertRaises((ValueError, OSError)):
            self.kernel.create_project(audio_frame, "invalid_image", "fixture", [0, 1], modality="image",
                provider="python", experiment={"axis": "media", "transform": "brightness"})
        self.assertFalse((self.projects / "invalid_image").exists())

    def test_unsupported_audio_provider_rejects_before_sdk_or_requests(self):
        frame, _, _, _ = self.fixture("audio")
        project = self.kernel.create_project(frame, "audio", "fixture", [0, 1], modality="audio",
            provider="python", experiment={"axis": "media", "transform": "gain"})
        self.kernel.generate_variants(project)
        self.kernel.review_variants(project, reviewer="Structural fixture test", reason="Audio channel count stays one.")
        with patch("chameleon.models.multimodal.create_target_adapter") as adapter:
            with self.assertRaisesRegex(ValueError, "does not implement audio"):
                self.kernel.evaluate(project, provider="anthropic", api_key="not-a-real-key")
        adapter.assert_not_called()


if __name__ == "__main__":
    unittest.main()
