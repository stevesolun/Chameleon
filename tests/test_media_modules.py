"""Real local transformations and complete multimodal lifecycle regressions."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np
import pandas as pd

from chameleon.kernel import BenchmarkKernel
from chameleon.media.assets import load_media_original_files, sha256_file
from chameleon.media.transforms import normalize_experiment, transform_asset, validate_asset


class MediaTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.kernel = BenchmarkKernel(self.root / "projects")

    def tearDown(self):
        self.temporary.cleanup()

    def image(self):
        from PIL import Image
        path = self.root / "source.png"
        Image.new("RGB", (20, 16), (100, 120, 180)).save(path)
        return path

    def audio(self, silent=False):
        path = self.root / "source.wav"
        samples = np.zeros(800, dtype="<i2") if silent else (np.sin(np.arange(800) / 10) * 10000).astype("<i2")
        with wave.open(str(path), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(8000)
            out.writeframes(samples.tobytes())
        return path

    def series(self):
        path = self.root / "signal.csv"
        path.write_text("time,x,y\n0,1,10\n1,2,20\n2,3,30\n")
        return path

    def data(self, path):
        return pd.DataFrame([{
            "question_id": "001", "question": "How many distinct objects are present?",
            "answer_options": '{"A":"One","B":"Two"}', "correct_answer": "A",
            "asset_path": str(path), "invariants": "The number of distinct objects must remain one.",
        }])

    def project(self, modality, asset, transform, axis="media", **kwargs):
        return self.kernel.create_project(self.data(asset), modality + "_test", "test-model", [0, .5, 1], variants=1,
                                         modality=modality, provider="python", experiment={"axis": axis, "transform": transform}, **kwargs)

    def test_image_transform_is_reproducible_and_preserves_dimensions(self):
        source = self.image()
        outputs = [self.root / "first.png", self.root / "second.png"]
        for output in outputs:
            transform_asset(source, output, "image", "brightness", .5, 24)
        self.assertEqual(sha256_file(outputs[0]), sha256_file(outputs[1]))
        self.assertNotEqual(sha256_file(source), sha256_file(outputs[0]))
        self.assertEqual(validate_asset(source, "image"), validate_asset(outputs[0], "image"))

    def test_noop_blur_is_not_counted_as_distortion(self):
        with self.assertRaisesRegex(ValueError, "did not change image pixels"):
            transform_asset(self.image(), self.root / "blur.png", "image", "blur", 1, 1)
        self.assertFalse((self.root / "blur.png").exists())

    def test_audio_noise_preserves_every_sample_and_channel(self):
        source, target = self.audio(), self.root / "noise.wav"
        transform_asset(source, target, "audio", "noise", 1, 1)
        self.assertEqual(validate_asset(source, "audio"), validate_asset(target, "audio"))
        self.assertNotEqual(sha256_file(source), sha256_file(target))

    def test_silent_gain_is_rejected_as_noop(self):
        with self.assertRaisesRegex(ValueError, "did not change audio samples"):
            transform_asset(self.audio(silent=True), self.root / "gain.wav", "audio", "gain", 1, 1)

    def test_numeric_jitter_preserves_time_and_schema(self):
        source, target = self.series(), self.root / "jitter.csv"
        transform_asset(source, target, "time_series", "jitter", 1, 9)
        before, after = pd.read_csv(source, dtype=str), pd.read_csv(target, dtype=str)
        self.assertEqual(before.time.tolist(), after.time.tolist())
        self.assertEqual(list(before.columns), list(after.columns))
        self.assertNotEqual(before.x.tolist(), after.x.tolist())
        self.assertEqual(validate_asset(source, "time_series"), validate_asset(target, "time_series"))

    def test_invalid_numeric_headers_and_time_position_fail(self):
        for contents in ("time,x,x\n0,1,2\n", "x,time\n1,0\n", "time,x\n0,nan\n"):
            with self.subTest(contents=contents):
                source = self.root / "bad.csv"
                source.write_text(contents)
                with self.assertRaises(ValueError):
                    validate_asset(source, "sensor")

    def test_bad_transform_parameters_are_rejected(self):
        for settings in ({"axis": "unknown"}, {"seed": -1}, {"parameters": {"max_radius": float("nan")}}, {"parameters": {"url": "https://example.test"}}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                normalize_experiment("image", settings)

    def test_manifest_assets_resolve_relative_to_manifest(self):
        asset = self.image()
        data = self.data(asset).assign(asset_path="source.png")
        manifest = self.root / "questions.csv"
        data.to_csv(manifest, index=False)
        loaded = load_media_original_files([manifest])
        self.assertEqual(Path(loaded.asset_path.iloc[0]), asset.resolve())
        self.assertEqual(loaded.question_id.iloc[0], "001")

    def test_image_full_lifecycle_calls_real_asset_adapter(self):
        project = self.project("image", self.image(), "brightness")
        with patch("chameleon.models.providers.create_target_adapter", side_effect=AssertionError("media-only must stay local")):
            generated = self.kernel.generate_variants(project)
        self.assertEqual(generated["status"], "complete")
        with self.assertRaisesRegex(ValueError, "Approve"):
            self.kernel.evaluate(project, answer_fn=lambda q, c, a: "A")
        self.kernel.review_variants(project, reviewer="Task expert", reason="The object count is unchanged.")
        calls = []

        def answer(question, choices, assets):
            self.assertEqual(set(choices), {"A", "B"})
            self.assertEqual(len(assets), 1)
            self.assertTrue(Path(assets[0]).is_file())
            calls.append((question, assets[0]))
            return "A"

        output = self.kernel.evaluate(project, answer_fn=answer)
        score = json.loads(output["score"].read_text())
        self.assertAlmostEqual(score["chameleon_score"], 100)
        self.assertEqual(len(calls), 3)
        self.assertEqual(len({str(asset) for _, asset in calls}), 3)
        self.assertTrue(output["report"].is_file())

    def test_audio_and_numeric_modules_generate_actual_changed_assets(self):
        for modality, asset, transform in (("audio", self.audio(), "noise"), ("time_series", self.series(), "jitter"), ("sensor", self.series(), "jitter")):
            with self.subTest(modality=modality):
                project = self.project(modality, asset, transform)
                self.assertEqual(self.kernel.generate_variants(project)["status"], "complete")
                data = self.kernel.load_variants(project)
                self.assertTrue(data.loc[data.miu.ne(0), "asset_sha256"].ne(data.original_asset_sha256.iloc[0]).all())
                self.kernel.review_variants(project, reviewer="Expert", reason="Task remains answerable with the same key.")
                output = self.kernel.evaluate(project, answer_fn=lambda q, c, a: "A")
                self.assertAlmostEqual(json.loads(output["score"].read_text())["chameleon_score"], 100)

    def test_changed_asset_bytes_are_rejected_before_target_requests(self):
        project = self.project("image", self.image(), "brightness")
        self.kernel.generate_variants(project)
        self.kernel.review_variants(project, reviewer="Expert", reason="Count unchanged.")
        variants = self.kernel.load_variants(project)
        (project.project_dir / variants.asset_path.iloc[1]).write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "Asset content changed"):
            self.kernel.evaluate(project, answer_fn=lambda q, c, a: "A")

    def test_media_assets_remain_available_after_experiment_reset(self):
        project = self.project("image", self.image(), "brightness")
        self.kernel.generate_variants(project)
        assets = [project.project_dir / path for path in self.kernel.load_variants(project).asset_path]
        self.kernel.configure(project, levels=[0, 1], reset_variants=True)
        self.assertTrue(all(path.is_file() for path in assets))

    def test_question_and_joint_axes_keep_correct_media_pairing(self):
        class Rewriter:
            def complete(self, messages):
                return "What is the number of distinct objects that can be seen here?"
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return None

        for axis in ("question", "joint"):
            with self.subTest(axis=axis):
                project = self.kernel.create_project(self.data(self.image()), axis, "test-model", [0, 1], variants=1, modality="image",
                                                     provider="python", experiment={"axis": axis, "transform": "brightness"})
                with patch("chameleon.models.providers.create_target_adapter", return_value=Rewriter()):
                    result = self.kernel.generate_variants(project, model="rewriter", provider="openai", api_key="test-not-live")
                self.assertEqual(result["status"], "complete")
                rows = self.kernel.load_variants(project)
                self.assertNotEqual(rows.distorted_question.iloc[0], rows.distorted_question.iloc[1])
                if axis == "question":
                    self.assertEqual(rows.asset_sha256.iloc[0], rows.asset_sha256.iloc[1])
                else:
                    self.assertNotEqual(rows.asset_sha256.iloc[0], rows.asset_sha256.iloc[1])
                self.kernel.review_variants(project, reviewer="Expert", reason="Meaning and object count retained.")
                self.kernel.evaluate(project, answer_fn=lambda q, c, a: "A")

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required for real video transformation")
    def test_video_preserves_all_frames_and_timing(self):
        source = self.root / "source.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=32x32:rate=5:duration=1", "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:v", "libx264", "-c:a", "aac", "-shortest", str(source)], check=True, capture_output=True)
        project = self.project("video", source, "brightness")
        generated = self.kernel.generate_variants(project)
        self.assertEqual(generated["status"], "complete", generated)
        variants = self.kernel.load_variants(project)
        metadata = [validate_asset(project.project_dir / path, "video") for path in variants.asset_path]
        self.assertEqual({info["frames"] for info in metadata}, {5})
        self.assertEqual({info["duration"] for info in metadata}, {1.0})
        self.assertEqual({tuple(info["audio_sha256"]) for info in metadata}, {tuple(metadata[0]["audio_sha256"])})
        self.kernel.review_variants(project, reviewer="Video expert", reason="All events remain visible in the complete video.")
        result = self.kernel.evaluate(project, answer_fn=lambda q, c, a: "A")
        self.assertAlmostEqual(json.loads(result["score"].read_text())["chameleon_score"], 100)


if __name__ == "__main__":
    unittest.main()
