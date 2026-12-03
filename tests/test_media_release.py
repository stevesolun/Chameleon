"""Release journeys with real media and asset-derived, explicitly non-LLM targets.

The callable checks the fixture's actual structural answer on every request.
This exercises media execution, review and reporting, not live vision/audio AI.
Only question rewriting is mocked in the question/joint protocol tests.
"""

import contextlib
import io
import hashlib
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
        self.assertAlmostEqual(summary["chameleon_score"], 100)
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
            expected_files = {"REPORT.md", "score.json", "results.csv", "failures.csv",
                              "run.json", "inputs.csv", "events.jsonl", "final_report/REPORT.md", "final_report/score.json"}
            generation_files = {"generation_run.json": "run.json", "generation_events.jsonl": "events.jsonl",
                                "generation_estimate.json": "estimate.json"}
            expected_files.update(name for name in generation_files if (output["report"].parent / name).is_file())
            self.assertEqual(set(bundle.namelist()), expected_files)
            self.assertEqual(json.loads(bundle.read("score.json")), summary)
            self.assertEqual(json.loads(bundle.read("final_report/score.json")), summary)
            self.assertIn(b"../results.csv", bundle.read("final_report/REPORT.md"))
            # These journeys generated variants before evaluation, so both
            # run/events snapshots must match that completed invocation. The
            # copied manifest only rewrites its estimate filename for the ZIP.
            for archived, source_name in generation_files.items():
                if archived == "generation_estimate.json" and not (Path(generated["run_directory"]) / source_name).is_file():
                    self.assertNotIn(archived, expected_files)
                    continue
                self.assertIn(archived, expected_files)
                source = (Path(generated["run_directory"]) / source_name).read_bytes()
                if archived == "generation_run.json":
                    source_manifest = json.loads(source)
                    if source_manifest.get("estimate_file"):
                        self.assertEqual(source_manifest["estimate_file"], "estimate.json")
                        source_manifest["estimate_file"] = "generation_estimate.json"
                    self.assertEqual(json.loads(bundle.read(archived)), source_manifest)
                else:
                    self.assertEqual(bundle.read(archived), source)
            generation_manifest = json.loads(bundle.read("generation_run.json"))
            if generation_manifest.get("estimate_file"):
                estimate = json.loads(bundle.read(generation_manifest["estimate_file"]))
                serialized = json.dumps(estimate, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
                self.assertEqual(hashlib.sha256(serialized.encode()).hexdigest(), generation_manifest["estimate_sha256"])
            self.assertEqual(generation_manifest["run_id"], generated["run_id"])
            self.assertEqual(generation_manifest["kind"], "generation")
            self.assertEqual(generation_manifest["completed"], 2)
            generation_events = [json.loads(line) for line in bundle.read("generation_events.jsonl").splitlines()]
            self.assertEqual(sum(event["event"] == "row_completed" for event in generation_events), 2)
            self.assertTrue(all(event["run_id"] == generated["run_id"] for event in generation_events))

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
        project = self.kernel.create_project(frame, "image", "fixture", [0, 1], variants=1, modality="image",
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
        for path in output["report"].parent.rglob("*"):
            if path.is_file():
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
            self.kernel.create_project(audio_frame, "invalid_image", "fixture", [0, 1], variants=1, modality="image",
                provider="python", experiment={"axis": "media", "transform": "brightness"})
        self.assertFalse((self.projects / "invalid_image").exists())

    def test_unsupported_audio_provider_rejects_before_sdk_or_requests(self):
        frame, _, _, _ = self.fixture("audio")
        project = self.kernel.create_project(frame, "audio", "fixture", [0, 1], variants=1, modality="audio",
            provider="python", experiment={"axis": "media", "transform": "gain"})
        self.kernel.generate_variants(project)
        self.kernel.review_variants(project, reviewer="Structural fixture test", reason="Audio channel count stays one.")
        with patch("chameleon.models.multimodal.create_target_adapter") as adapter:
            with self.assertRaisesRegex(ValueError, "does not implement audio"):
                self.kernel.evaluate(project, provider="anthropic", api_key="not-a-real-key")
        adapter.assert_not_called()

    def pending_image(self, axis="joint"):
        frame, _, rewrite, _ = self.fixture("image")
        project = self.kernel.create_project(frame, "pending", "fixture", [0, .5, 1], variants=1, modality="image",
            provider="python", experiment={"axis": axis, "transform": "brightness"})
        adapter = Mock()
        adapter.__enter__ = Mock(return_value=adapter)
        adapter.__exit__ = Mock(return_value=False)
        adapter.complete.return_value = frame.question.iloc[0]  # Invalid unchanged rewrite.
        with patch("chameleon.models.providers.create_target_adapter", return_value=adapter):
            result = self.kernel.generate_variants(project, model="weak-generator", provider="openai")
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["incomplete"], 2)
        self.assertEqual(adapter.complete.call_count, 6)
        rows = self.kernel.load_variants(project)
        self.assertTrue(rows.loc[rows.miu.gt(0), "distorted_question"].eq("").all())
        self.assertTrue(rows.asset_path.ne("").all())
        return project, rows, rewrite

    def test_local_generation_journal_resumes_without_repeating_saved_transforms(self):
        from chameleon.media.transforms import transform_asset
        frame, _, _, _ = self.fixture("image")
        project = self.kernel.create_project(frame, "journal_local", "fixture", [0, .5, 1], variants=1,
            modality="image", provider="python", experiment={"axis": "media", "transform": "brightness"})

        def interrupt(done, total):
            self.assertEqual(total, 2)
            if done == 1:
                raise KeyboardInterrupt

        with patch("chameleon.models.providers.create_target_adapter") as adapter:
            with self.assertRaises(KeyboardInterrupt):
                self.kernel.generate_variants(project, progress_callback=interrupt)
        adapter.assert_not_called()
        first = self.kernel.load_variants(project)
        saved = first.loc[first.miu.eq(.5)].iloc[0]
        self.assertTrue(saved.asset_path)
        journal_dir = next((project.results_dir / "generation").iterdir())
        manifest = json.loads((journal_dir / "run.json").read_text())
        self.assertEqual(manifest["status"], "interrupted")
        self.assertEqual(manifest["completed"], 1)
        events = [json.loads(line) for line in (journal_dir / "events.jsonl").read_text().splitlines()]
        self.assertEqual(sum(item["event"] == "transformation_completed" for item in events), 1)
        self.assertFalse(any(item["event"].startswith("generation_attempt") for item in events))
        with patch("chameleon.modules.media.transform_asset", wraps=transform_asset) as transform:
            resumed = self.kernel.generate_variants(project)
        self.assertEqual(transform.call_count, 1)
        self.assertEqual(resumed["status"], "complete")
        second = self.kernel.load_variants(project)
        self.assertEqual(second.loc[second.miu.eq(.5), "asset_sha256"].iloc[0], saved.asset_sha256)
        manifest = json.loads((Path(resumed["run_directory"]) / "run.json").read_text())
        self.assertEqual(manifest["total"], 1)
        self.assertEqual(manifest["configuration"]["skipped_completed_variants"], 1)
        self.assertTrue(manifest["configuration"]["resumed_from_checkpoint"])
        self.assertEqual(manifest["usage_coverage"]["requests"], 0)
        self.assertEqual(manifest["cost"]["unavailable_requests"], 0)
        self.assertTrue(all(value is None for value in manifest["usage"].values()))
        with patch("chameleon.models.providers.create_target_adapter") as adapter, \
                patch("chameleon.modules.media.transform_asset") as transform:
            completed = self.kernel.generate_variants(project)
        self.assertIsNone(completed["run_id"])
        adapter.assert_not_called()
        transform.assert_not_called()

    def test_joint_generation_checkpoints_asset_before_interrupted_question_work(self):
        from chameleon.media.transforms import transform_asset
        from chameleon.modules.media import MediaModule
        frame, _, rewrite, _ = self.fixture("image")
        project = self.kernel.create_project(frame, "journal_joint", "fixture", [0, .5, 1], variants=1,
            modality="image", provider="python", experiment={"axis": "joint", "transform": "brightness"})
        adapter = Mock()
        adapter.__enter__ = Mock(return_value=adapter)
        adapter.__exit__ = Mock(return_value=False)
        adapter.complete.return_value = rewrite
        adapter.last_call = {"usage": {"input_tokens": 10, "output_tokens": 4, "total_tokens": 14},
                             "usage_source": "provider_response", "latency_seconds": .01,
                             "response_id": "fixture-response", "cost": None, "cost_estimate": None}

        def interrupt(event):
            if event["event"] == "transformation_completed":
                raise KeyboardInterrupt

        module = MediaModule("image")
        with patch("chameleon.models.providers.create_target_adapter", return_value=adapter):
            with self.assertRaises(KeyboardInterrupt):
                module.generate_variants(project, model="fixture-generator", provider="openai", event_callback=interrupt)
        adapter.complete.assert_not_called()
        interrupted = self.kernel.load_variants(project)
        saved_asset = interrupted.loc[interrupted.miu.eq(.5), "asset_sha256"].iloc[0]
        self.assertTrue(saved_asset)
        self.assertTrue(interrupted.loc[interrupted.miu.gt(0), "distorted_question"].eq("").all())
        with patch("chameleon.models.providers.create_target_adapter", return_value=adapter), \
                patch("chameleon.modules.media.transform_asset", wraps=transform_asset) as transform:
            resumed = module.generate_variants(project, model="fixture-generator", provider="openai")
        self.assertEqual(transform.call_count, 1)
        self.assertEqual(adapter.complete.call_count, 2)
        self.assertEqual(resumed["status"], "complete")
        completed = self.kernel.load_variants(project)
        self.assertEqual(completed.loc[completed.miu.eq(.5), "asset_sha256"].iloc[0], saved_asset)
        events = [json.loads(line) for line in (Path(resumed["run_directory"]) / "events.jsonl").read_text().splitlines()]
        attempts = [event for event in events if event["event"] == "generation_attempt_completed"]
        self.assertEqual(len(attempts), 2)
        self.assertTrue(all(event["accepted"] for event in attempts))
        self.assertEqual(sum(event["telemetry"]["usage"]["total_tokens"] for event in attempts), 28)
        self.assertEqual(sum(event["event"] == "transformation_completed" for event in events), 1)
        manifest = json.loads((Path(resumed["run_directory"]) / "run.json").read_text())
        self.assertEqual(manifest["usage"]["total_tokens"], 28)
        self.assertEqual(manifest["usage_coverage"]["requests"], 2)
        self.assertEqual(manifest["usage_coverage"]["reported_requests"], 2)
        self.assertEqual(manifest["cost"]["unavailable_requests"], 2)

    def test_joint_generation_retains_accepted_manual_quote_and_survives_pricing_error(self):
        from chameleon.models.pricing import estimate_project
        from chameleon.models.providers import TargetAdapter
        from chameleon.operations import start_operation, wait_operation
        frame, _, rewrite, _ = self.fixture("image")
        for broken_cost in (False, True):
            with self.subTest(broken_cost=broken_cost):
                project = self.kernel.create_project(frame, f"quoted_{broken_cost}", "fixture", [0, 1], variants=1,
                    modality="image", provider="python", experiment={"axis": "joint", "transform": "brightness"})
                project = self.kernel.configure(project, generator={"provider": "python", "model": "fixture"})
                quote = estimate_project(project, manual_rates={"generator": {"input_per_million": 2, "output_per_million": 3}})
                calls = []

                def complete(messages):
                    calls.append(messages)
                    return rewrite

                adapter = TargetAdapter({"provider": "python"}, complete_fn=complete,
                    telemetry_fn=lambda: {"usage": {"input_tokens": 10, "output_tokens": 2}, "usage_source": "provider_response"})
                pricing = patch("chameleon.models.pricing.estimate_measured_usage", side_effect=ValueError("PRIVATE pricing error")) if broken_cost else contextlib.nullcontext()
                with patch("chameleon.models.providers.create_target_adapter", return_value=adapter), pricing:
                    operation = start_operation(self.kernel, project, cost_estimate=quote)
                    state = wait_operation(project, operation["operation_id"], timeout=10)
                self.assertFalse(state["active_lock"])
                self.assertEqual(state["status"], "needs_review")
                self.assertEqual(len(calls), 1)
                rows = self.kernel.load_variants(project)
                self.assertTrue(rows.distorted_question.str.strip().ne("").all())
                self.assertTrue(rows.asset_sha256.str.strip().ne("").all())
                directory = Path(self.kernel.run_status(project, state["run_id"])["run_directory"])
                self.assertEqual(json.loads((directory / "estimate.json").read_text()), state["cost_estimate"])
                events = self.kernel.run_events(project, state["run_id"])
                attempt = next(event for event in events if event["event"] == "generation_attempt_completed")
                self.assertTrue(attempt["accepted"])
                if broken_cost:
                    self.assertEqual(attempt["telemetry"]["cost_error_type"], "ValueError")
                    self.assertNotIn("PRIVATE", json.dumps(events))
                else:
                    self.assertAlmostEqual(state["progress"]["cost"]["estimated_usd"], .000026)

    def test_failed_joint_rewrites_keep_assets_and_allow_one_slot_repair(self):
        project, rows, rewrite = self.pending_image()
        hashes = rows.asset_sha256.tolist()
        self.assertEqual(len(set(hashes)), 3)
        target = Mock(return_value="A")
        for index in rows.index[rows.miu.gt(0)]:
            rows.at[index, "distorted_question"] = rewrite
            rows = self.kernel.save_variants(project, rows, allow_incomplete=True)
            if rows.distorted_question.eq("").any():
                with self.assertRaisesRegex(ValueError, "blank"):
                    self.kernel.review_variants(project, reviewer="Fixture test", reason="Width unchanged.")
                with self.assertRaisesRegex(ValueError, "blank"):
                    self.kernel.evaluate(project, answer_fn=target, require_review=False)
                target.assert_not_called()
        for row in rows[rows.miu.gt(0)].itertuples():
            self.assertEqual(row.question_origin, "edited_input")
            records = [record for record in json.loads(row.provenance_json) if record["name"] == "question_rewrite"]
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["method"], "edited_input")
            self.assertNotIn("model", records[0])
        with patch("chameleon.models.providers.create_target_adapter") as no_generator:
            self.assertEqual(self.kernel.generate_variants(project)["status"], "complete")
        no_generator.assert_not_called()
        self.assertEqual(self.kernel.load_variants(project).asset_sha256.tolist(), hashes)
        self.kernel.review_variants(project, reviewer="Fixture test", reason="Decoded all images; widths and paraphrased task agree.")
        output = self.kernel.evaluate(project, answer_fn=target)
        self.assertEqual(target.call_count, 3)
        self.assertAlmostEqual(json.loads(output["score"].read_text(encoding="utf-8"))["chameleon_score"], 100)

    def test_old_missing_asset_draft_repairs_then_generates_only_the_asset(self):
        project, rows, rewrite = self.pending_image()
        missing = rows.index[rows.miu.eq(.5)][0]
        rows.at[missing, "asset_path"] = ""
        rows.at[missing, "asset_sha256"] = ""
        rows.at[missing, "provenance_json"] = "[]"
        for index in rows.index[rows.miu.gt(0)]:
            rows.at[index, "distorted_question"] = rewrite
            rows = self.kernel.save_variants(project, rows, allow_incomplete=True)
        target = Mock(return_value="A")
        with self.assertRaises(ValueError):
            self.kernel.review_variants(project, reviewer="Fixture test", reason="Cannot review missing media.")
        with self.assertRaises(ValueError):
            self.kernel.evaluate(project, answer_fn=target, require_review=False)
        target.assert_not_called()
        with patch("chameleon.models.providers.create_target_adapter") as no_generator:
            self.assertEqual(self.kernel.generate_variants(project)["status"], "complete")
        no_generator.assert_not_called()
        ready = self.kernel.load_variants(project)
        self.assertTrue(ready.asset_path.ne("").all())
        self.assertTrue(ready.loc[ready.miu.gt(0), "question_origin"].eq("edited_input").all())
        self.kernel.review_variants(project, reviewer="Fixture test", reason="Decoded repaired image; dimensions and wording retained.")
        self.kernel.evaluate(project, answer_fn=target)
        self.assertEqual(target.call_count, 3)

    def test_incomplete_media_saves_reject_tampered_existing_assets(self):
        project, rows, rewrite = self.pending_image()
        path = project.project_dir / rows.asset_path.iloc[1]
        path.write_bytes(b"corrupted asset")
        rows.loc[rows.miu.eq(.5), "distorted_question"] = rewrite
        before = (project.distorted_data_dir / "distortions_complete.csv").read_bytes()
        with self.assertRaisesRegex(ValueError, "Asset content changed"):
            self.kernel.save_variants(project, rows, allow_incomplete=True)
        self.assertEqual((project.distorted_data_dir / "distortions_complete.csv").read_bytes(), before)

    def test_failed_asset_transform_does_not_discard_a_valid_rewrite(self):
        from chameleon.modules.media import transform_asset as transform

        frame, _, rewrite, _ = self.fixture("image")
        project = self.kernel.create_project(frame, "transform_failure", "fixture", [0, 1], variants=1, modality="image",
            provider="python", experiment={"axis": "joint", "transform": "brightness"})
        adapter = Mock()
        adapter.__enter__ = Mock(return_value=adapter)
        adapter.__exit__ = Mock(return_value=False)
        adapter.complete.return_value = rewrite
        with patch("chameleon.models.providers.create_target_adapter", return_value=adapter), \
                patch("chameleon.modules.media.transform_asset", side_effect=ValueError("Fixture transform failure")):
            self.assertEqual(self.kernel.generate_variants(project, model="fixture-generator", provider="openai")["status"], "incomplete")
        self.assertEqual(adapter.complete.call_count, 1)
        pending = self.kernel.load_variants(project)
        self.assertEqual(pending.distorted_question.iloc[1], rewrite)
        self.assertEqual(pending.asset_path.iloc[1], "")
        with patch("chameleon.models.providers.create_target_adapter") as no_generator, \
                patch("chameleon.modules.media.transform_asset", wraps=transform) as retry:
            self.assertEqual(self.kernel.generate_variants(project)["status"], "complete")
        no_generator.assert_not_called()
        self.assertEqual(retry.call_count, 1)

    def test_incomplete_media_saves_retain_baselines_keys_and_paired_paths(self):
        project, rows, _ = self.pending_image()
        for columns, index in ((["asset_path"], 1), (["asset_sha256"], 1),
                               (["asset_path", "asset_sha256"], 0),
                               (["original_asset_path"], 1), (["original_asset_sha256"], 1),
                               (["question_text"], 1), (["answer"], 1)):
            with self.subTest(columns=columns, index=index):
                invalid = rows.copy()
                invalid.loc[index, columns] = ""
                with self.assertRaises(ValueError):
                    self.kernel.save_variants(project, invalid, allow_incomplete=True)

    def test_media_regeneration_replaces_edited_question_provenance(self):
        project, rows, rewrite = self.pending_image(axis="question")
        rows.loc[rows.miu.gt(0), "distorted_question"] = rewrite
        rows = self.kernel.save_variants(project, rows, allow_incomplete=True)
        rows.loc[rows.miu.eq(.5), "distorted_question"] = ""
        self.kernel.save_variants(project, rows, allow_incomplete=True)
        adapter = Mock()
        adapter.__enter__ = Mock(return_value=adapter)
        adapter.__exit__ = Mock(return_value=False)
        adapter.complete.return_value = "What is the width of this image in pixel columns?"
        with patch("chameleon.models.providers.create_target_adapter", return_value=adapter):
            result = self.kernel.generate_variants(project, model="new-generator", provider="openai")
        self.assertEqual(result["status"], "complete", result)
        self.assertEqual(adapter.complete.call_count, 1)
        regenerated = self.kernel.load_variants(project).query("miu == 0.5").iloc[0]
        self.assertEqual(regenerated.question_origin, "generated")
        records = [record for record in json.loads(regenerated.provenance_json) if record["name"] == "question_rewrite"]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["model"], "new-generator")
        self.assertNotIn("method", records[0])

    def exercise_multiple_variants(self, modality, transform, axis):
        frame, _, rewrite, _ = self.fixture(modality)
        name = f"multi_{modality}_{transform}_{axis}"
        project = self.kernel.create_project(frame, name, "fixture", [0, .5, 1], variants=2,
            modality=modality, provider="python", experiment={"axis": axis, "transform": transform, "seed": 31})
        if axis == "media":
            generated = self.kernel.generate_variants(project)
        else:
            adapter = Mock()
            adapter.__enter__ = Mock(return_value=adapter)
            adapter.__exit__ = Mock(return_value=False)
            second = "For this input, " + rewrite[0].lower() + rewrite[1:]
            adapter.complete.side_effect = [rewrite, second, rewrite, second]
            with patch("chameleon.models.providers.create_target_adapter", return_value=adapter):
                generated = self.kernel.generate_variants(project, model="fixture-generator", provider="openai")
            self.assertEqual(adapter.complete.call_count, 4)
        self.assertEqual(generated["status"], "complete", generated)
        rows = self.kernel.load_variants(project)
        self.assertEqual(rows.groupby("miu").size().to_dict(), {0: 1, .5: 2, 1: 2})
        self.assertEqual(rows.trial_index.tolist(), [0, 1, 2, 1, 2])
        self.assertEqual(rows.distortion_id.nunique(), 5)
        for level, group in rows[rows.miu.gt(0)].groupby("miu"):
            self.assertEqual(len(group[["distorted_question", "asset_sha256"]].drop_duplicates()), 2)
        self.kernel.review_variants(project, reviewer="Structural fixture test", reason="Both trials retain decoded structural answer.")
        calls = []

        def answer(question, choices, assets):
            calls.append(str(assets[0]))
            actual = str(self.count_asset(modality, assets[0]))
            return next(key for key, value in choices.items() if value == actual)

        output = self.kernel.evaluate(project, answer_fn=answer)
        self.assertEqual(len(calls), 5)
        self.assertAlmostEqual(json.loads(output["score"].read_text(encoding="utf-8"))["chameleon_score"], 100)

    def test_two_variants_for_every_nonvideo_transform_and_axis(self):
        for modality in ("image", "audio", "time_series", "sensor"):
            for transform in available_transforms(modality):
                for axis in ("question", "media", "joint"):
                    with self.subTest(modality=modality, transform=transform, axis=axis):
                        self.exercise_multiple_variants(modality, transform, axis)

    @unittest.skipUnless(HAS_VIDEO, "FFmpeg required for multiple full video variants")
    def test_two_variants_for_every_video_transform_and_axis(self):
        for transform in available_transforms("video"):
            for axis in ("question", "media", "joint"):
                with self.subTest(transform=transform, axis=axis):
                    self.exercise_multiple_variants("video", transform, axis)

    def test_adjacent_float_mu_values_keep_distinct_ids_and_resume(self):
        from chameleon.media.assets import read_variants

        frame, _, _, _ = self.fixture("image")
        lower = .1234567
        upper = float(np.nextafter(lower, 1.0))
        levels = [0, lower, upper, 1]
        project = self.kernel.create_project(frame, "precision", "fixture", levels, variants=1,
            modality="image", provider="python", experiment={"axis": "media", "transform": "brightness"})
        self.assertEqual(self.kernel.generate_variants(project)["status"], "complete")
        rows = self.kernel.load_variants(project)
        self.assertEqual(rows.miu.tolist(), levels)
        self.assertEqual(rows.distortion_id.nunique(), len(levels))
        self.assertEqual(read_variants(project.distorted_data_dir / "distortions_complete.csv").miu.tolist(), levels)
        self.kernel.review_variants(project, reviewer="Structural fixture test", reason="Distinct requested intensities retain width.")
        reviewed = self.kernel.load_variants(project)
        self.assertEqual(self.kernel.generate_variants(project)["status"], "complete")
        self.assertEqual(self.kernel.load_variants(project).to_dict("records"), reviewed.to_dict("records"))

    def test_legacy_unambiguous_media_ids_still_resume(self):
        project = self.reviewed_image()
        rows = self.kernel.load_variants(project)
        rows["distortion_id"] = [f"001_d0_m{level:g}" for level in rows.miu]
        self.kernel.save_variants(project, rows)
        self.kernel.review_variants(project, reviewer="Structural fixture test", reason="Legacy identifiers, unchanged image width.")
        original = self.kernel.load_variants(project).to_dict("records")
        self.assertEqual(self.kernel.generate_variants(project)["status"], "complete")
        self.assertEqual(self.kernel.load_variants(project).to_dict("records"), original)

    def test_thousand_level_grid_builds_one_baseline_and_n_slots(self):
        from chameleon.modules.media import MediaModule

        levels = [index / 1000 for index in range(1001)]
        for modality in ("image", "audio", "time_series", "sensor"):
            with self.subTest(modality=modality):
                frame, _, _, _ = self.fixture(modality)
                project = self.kernel.create_project(frame, "large_" + modality, "fixture", levels, variants=101,
                    modality=modality, provider="python", experiment={"axis": "media"})
                module = MediaModule(modality)
                rows = module._new_rows(project, module._originals(project), module._settings(project))
                self.assertEqual(len(rows), 1 + 1000 * 101)
                self.assertEqual(rows.miu.eq(0).sum(), 1)
                self.assertTrue(rows[rows.miu.ne(0)].groupby("miu").size().eq(101).all())
                self.assertEqual(rows.distortion_id.nunique(), len(rows))

    def test_two_models_reuse_identical_reviewed_media_and_retain_both_reports(self):
        project = self.reviewed_image()
        before = (project.distorted_data_dir / "distortions_complete.csv").read_bytes()
        first = self.kernel.evaluate(project, model="model-one", answer_fn=lambda q, c, a: "A")
        second = self.kernel.evaluate(project, model="model-two", answer_fn=lambda q, c, a: "B")
        one = json.loads(first["score"].read_text(encoding="utf-8"))
        two = json.loads(second["score"].read_text(encoding="utf-8"))
        self.assertNotEqual(first["score"], second["score"])
        self.assertEqual(one["model"], "model-one")
        self.assertEqual(two["model"], "model-two")
        self.assertEqual(one["dataset_sha256"], two["dataset_sha256"])
        self.assertEqual(one["experiment_sha256"], two["experiment_sha256"])
        self.assertEqual((project.distorted_data_dir / "distortions_complete.csv").read_bytes(), before)
        self.assertTrue(first["report"].is_file())
        self.assertTrue(second["report"].is_file())

    def test_duplicate_media_only_slots_are_incomplete_not_extra_samples(self):
        from chameleon.modules.media import transform_asset as transform

        frame, _, _, _ = self.fixture("image")
        project = self.kernel.create_project(frame, "duplicates", "fixture", [0, 1], variants=2,
            modality="image", provider="python", experiment={"axis": "media", "transform": "brightness"})

        def colliding_asset(source, destination, modality, operation, mu, seed, parameters):
            return transform(source, destination, modality, operation, mu, 1, parameters)

        with patch("chameleon.modules.media.transform_asset", side_effect=colliding_asset):
            generated = self.kernel.generate_variants(project)
        self.assertEqual(generated["status"], "incomplete")
        self.assertEqual(generated["incomplete"], 1)
        rows = self.kernel.load_variants(project)
        self.assertEqual(rows.miu.eq(0).sum(), 1)
        self.assertEqual(rows.miu.eq(1).sum(), 2)
        self.assertEqual(rows.asset_path.eq("").sum(), 1)
        self.assertTrue(rows.generation_error.str.contains("Duplicate media variants", regex=False).any())
        target = Mock(return_value="A")
        with self.assertRaises(ValueError):
            self.kernel.evaluate(project, answer_fn=target, require_review=False)
        target.assert_not_called()

    def test_joint_trials_can_share_asset_when_wording_is_distinct(self):
        from chameleon.modules.media import transform_asset as transform

        frame, _, rewrite, _ = self.fixture("image")
        project = self.kernel.create_project(frame, "joint_pairs", "fixture", [0, 1], variants=2,
            modality="image", provider="python", experiment={"axis": "joint", "transform": "brightness"})

        def colliding_asset(source, destination, modality, operation, mu, seed, parameters):
            return transform(source, destination, modality, operation, mu, 1, parameters)

        adapter = Mock()
        adapter.__enter__ = Mock(return_value=adapter)
        adapter.__exit__ = Mock(return_value=False)
        adapter.complete.side_effect = [rewrite, "For this input, " + rewrite[0].lower() + rewrite[1:]]
        with patch("chameleon.modules.media.transform_asset", side_effect=colliding_asset), \
                patch("chameleon.models.providers.create_target_adapter", return_value=adapter):
            generated = self.kernel.generate_variants(project, model="fixture-generator", provider="openai")
        self.assertEqual(generated["status"], "complete", generated)
        variants = self.kernel.load_variants(project).query("miu > 0")
        self.assertEqual(variants.asset_sha256.nunique(), 1)
        self.assertEqual(variants.distorted_question.nunique(), 2)
        self.kernel.review_variants(project, reviewer="Structural fixture test", reason="Both distinct wordings ask for unchanged width.")
        target = Mock(return_value="A")
        self.kernel.evaluate(project, answer_fn=target)
        self.assertEqual(target.call_count, 3)

    def test_reordered_checkpoint_resumes_using_persisted_trial_identity(self):
        frame, _, _, _ = self.fixture("image")
        project = self.kernel.create_project(frame, "reordered", "fixture", [0, 1], variants=2,
            modality="image", provider="python", experiment={"axis": "media", "transform": "brightness", "seed": 31})
        self.assertEqual(self.kernel.generate_variants(project)["status"], "complete")
        rows = self.kernel.load_variants(project)
        expected = rows.set_index("trial_index").asset_sha256.to_dict()
        missing = rows.index[rows.trial_index.eq(1)][0]
        rows.loc[missing, ["asset_path", "asset_sha256"]] = ""
        rows.at[missing, "provenance_json"] = "[]"
        rows.iloc[::-1].to_csv(project.distorted_data_dir / "distortions_complete.csv", index=False)
        self.assertEqual(self.kernel.generate_variants(project)["status"], "complete")
        recovered = self.kernel.load_variants(project)
        self.assertEqual(recovered.set_index("trial_index").asset_sha256.to_dict(), expected)


if __name__ == "__main__":
    unittest.main()
