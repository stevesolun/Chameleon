"""Durable recovery tests: saved responses are authoritative across restarts."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from chameleon.kernel import BenchmarkKernel
from chameleon.runs import RunJournal, RunBusyError, RunInterrupted, row_identity, run_directory
from tests.test_kernel import questions, variants
from tests import test_release_invariants as media_fixtures


class DurableRunTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.kernel = BenchmarkKernel(self.temporary.name)
        self.project = self.kernel.create_project(questions(), "durable", "fixture", [0, 1], 1, provider="python")
        self.kernel.save_variants(self.project, variants())
        self.kernel.review_variants(self.project, reviewer="Test fixture", reason="Known arithmetic equivalence")

    def test_callback_cancellation_commits_before_interrupt_and_restart_skips_it(self):
        calls = []
        def callback(event):
            if event["event"] == "row_completed":
                raise KeyboardInterrupt()
        with self.assertRaises(RunInterrupted) as raised:
            self.kernel.evaluate(self.project, answer_fn=lambda *args: calls.append(args) or "B", event_callback=callback)
        run = raised.exception.run_id
        self.assertEqual(len(calls), 1)
        interrupted = json.loads(raised.exception.reports["score"].read_text())
        self.assertIsNone(interrupted["chameleon_score"])
        self.assertEqual(interrupted["execution"]["completed"], 1)
        self.assertEqual(interrupted["execution"]["indeterminate"], 0)
        restarted = BenchmarkKernel(self.temporary.name)
        project = restarted.load_project("durable")
        output = restarted.evaluate(project, answer_fn=lambda *args: calls.append(args) or "B", resume_run_id=run)
        self.assertEqual(len(calls), 2)
        self.assertEqual(json.loads(output["score"].read_text())["chameleon_score"], 100)
        with patch("chameleon.evaluation.direct.create_target_adapter", side_effect=AssertionError("No redundant connection")):
            restarted.evaluate(project, resume_run_id=run)
        events = self.kernel.run_events(project, run)
        identities = [event["row_id"] for event in events if event["event"] == "row_started"]
        self.assertEqual(len(identities), len(set(identities)))

    def test_interrupt_inside_request_is_indeterminate_and_explicit_resume_retries(self):
        def interrupted(*args):
            raise KeyboardInterrupt()
        with self.assertRaises(RunInterrupted) as raised:
            self.kernel.evaluate(self.project, answer_fn=interrupted)
        state = self.kernel.run_status(self.project, raised.exception.run_id)
        self.assertEqual((state["completed"], state["indeterminate"], state["pending"]), (0, 1, 1))
        calls = []
        output = self.kernel.evaluate(self.project, answer_fn=lambda *args: calls.append(args) or "B", resume_run_id=state["run_id"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(json.loads(output["score"].read_text())["usage"]["input_tokens"], None)

    def test_failed_retry_interruption_does_not_reuse_prior_failure_as_response(self):
        def failed(*args):
            raise TimeoutError("SECRET_PROVIDER_DIAGNOSTIC")
        initial = self.kernel.evaluate(self.project, answer_fn=failed)
        run = initial["report"].parent.name
        def interrupted(*args):
            raise KeyboardInterrupt()
        with self.assertRaises(RunInterrupted) as raised:
            self.kernel.evaluate(self.project, answer_fn=interrupted, resume_run_id=run)
        data = pd.read_csv(raised.exception.reports["results"])
        self.assertEqual(data.evaluation_status.tolist(), ["indeterminate", "not_started"])
        state = self.kernel.run_status(self.project, run)
        self.assertEqual((state["failed"], state["indeterminate"]), (0, 1))
        for path in initial["report"].parent.iterdir():
            if path.suffix in (".json", ".jsonl", ".csv", ".md"):
                self.assertNotIn("SECRET_PROVIDER_DIAGNOSTIC", path.read_text())

    def test_truncated_tail_repair_and_lock_keep_completed_response(self):
        data = self.kernel.load_variants(self.project)
        directory = run_directory(self.project)
        configuration = {"scoring": self.kernel.get_settings(self.project)["scoring"]}
        first = row_identity(data.iloc[0])
        with RunJournal(directory, inputs=data, configuration=configuration) as journal:
            journal.start_row(first)
            journal.complete_row(first, {"evaluation_status": "completed", "is_correct": True}, {})
            with self.assertRaises(RunBusyError):
                with RunJournal(directory, inputs=data, configuration=configuration, resume=True):
                    pass
        with (directory / "events.jsonl").open("ab") as stream:
            stream.write(b'{"event":"row_sta')
        with RunJournal(directory, inputs=data, configuration=configuration, resume=True) as journal:
            self.assertNotIn(first, journal.pending_row_ids)
            self.assertEqual(journal.snapshot()["completed"], 1)
            journal.finish("incomplete")
        self.assertEqual(len(self.kernel.run_events(self.project, directory.name, limit=1)), 1)
        for line in (directory / "events.jsonl").read_text().splitlines():
            json.loads(line)

    def test_missing_truncated_or_edited_journal_never_resubmits_saved_responses(self):
        output = self.kernel.evaluate(self.project, answer_fn=lambda *args: "B")
        directory = output["report"].parent
        journal = directory / "events.jsonl"
        manifest = directory / "run.json"
        original = journal.read_bytes()
        checkpoint = manifest.read_bytes()
        records = original.splitlines(keepends=True)
        data = json.loads(checkpoint)
        self.assertEqual(data["journal_event_count"], len(records))
        self.assertEqual(data["journal_sha256"], hashlib.sha256(original).hexdigest())
        first = next(i for i, line in enumerate(records) if json.loads(line)["event"] == "row_completed")
        edited = original.replace(b'"raw_model_answer":"B"', b'"raw_model_answer":"A"', 1)
        self.assertNotEqual(edited, original)
        for invalid in (None, b"", b"".join(records[:first + 1]), b"".join(records[:-1]) + b'{"event":', edited):
            with self.subTest(size=len(invalid) if invalid is not None else None):
                if invalid is None:
                    journal.unlink()
                else:
                    journal.write_bytes(invalid)
                with patch("chameleon.evaluation.direct.create_target_adapter") as factory:
                    with self.assertRaisesRegex(ValueError, "journal"):
                        self.kernel.evaluate(self.project, resume_run_id=directory.name)
                    factory.assert_not_called()
                self.assertEqual(manifest.read_bytes(), checkpoint)
                self.assertEqual(journal.read_bytes() if journal.exists() else None, invalid)

    def test_legacy_journal_cannot_lose_saved_rows_and_upgrades_after_valid_replay(self):
        output = self.kernel.evaluate(self.project, answer_fn=lambda *args: "B")
        directory = output["report"].parent
        path = directory / "events.jsonl"
        original = path.read_bytes()
        manifest = directory / "run.json"
        previous = json.loads(manifest.read_bytes())
        del previous["journal_sha256"], previous["journal_event_count"]
        manifest.write_text(json.dumps(previous), encoding="utf-8")
        path.write_bytes(original.splitlines(keepends=True)[0])
        with patch("chameleon.evaluation.direct.create_target_adapter") as factory:
            with self.assertRaisesRegex(ValueError, "journal is incomplete"):
                self.kernel.evaluate(self.project, resume_run_id=directory.name)
            path.write_bytes(original)
            self.kernel.evaluate(self.project, resume_run_id=directory.name)
            factory.assert_not_called()
        self.assertEqual(json.loads(manifest.read_bytes())["journal_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_saved_response_ahead_of_manifest_is_recovered_without_repeat(self):
        output = self.kernel.evaluate(self.project, answer_fn=lambda *args: "B")
        directory = output["report"].parent
        path = directory / "events.jsonl"
        manifest = directory / "run.json"
        records = path.read_bytes().splitlines(keepends=True)
        # Crash between fsync of the final response and replacement of run.json.
        cut = max(i for i, line in enumerate(records) if json.loads(line)["event"] == "row_completed")
        metadata = json.loads(manifest.read_bytes())
        metadata.update(json.loads(records[cut - 1])["snapshot"], status="running", journal_event_count=cut,
                        journal_sha256=hashlib.sha256(b"".join(records[:cut])).hexdigest())
        manifest.write_text(json.dumps(metadata), encoding="utf-8")
        path.write_bytes(b"".join(records[:cut + 1]))
        with patch("chameleon.evaluation.direct.create_target_adapter") as factory:
            self.kernel.evaluate(self.project, resume_run_id=directory.name)
            factory.assert_not_called()
        self.assertEqual(json.loads(manifest.read_bytes())["skipped_completed"], 2)

    def test_snapshot_round_trip_preserves_numeric_looking_text(self):
        data = self.kernel.load_variants(self.project)
        data["subject"] = "001"
        data["generator_model"] = "1e3"
        directory = run_directory(self.project)
        kwargs = {"inputs": data, "configuration": {"scoring": self.kernel.get_settings(self.project)["scoring"]}}
        with RunJournal(directory, **kwargs):
            pass
        with RunJournal(directory, resume=True, **kwargs) as journal:
            self.assertEqual(len(journal.pending_row_ids), len(data))

    def test_valid_unterminated_journal_tail_remains_resumable_twice(self):
        output = self.kernel.evaluate(self.project, answer_fn=lambda *args: "B")
        run = output["report"].parent.name
        path = output["report"].parent / "events.jsonl"
        path.write_bytes(path.read_bytes().rstrip(b"\n"))
        with patch("chameleon.evaluation.direct.create_target_adapter", side_effect=AssertionError("Must reuse responses")):
            for _ in range(2):
                self.kernel.evaluate(self.project, resume_run_id=run)
        for line in path.read_text().splitlines():
            json.loads(line)

    def test_quote_validation_and_cost_error_cannot_drop_paid_response(self):
        from chameleon.models.pricing import estimate_project
        from chameleon.models.providers import TargetAdapter
        with self.assertRaisesRegex(ValueError, "estimate"):
            self.kernel.evaluate(self.project, answer_fn=lambda *args: "B", cost_estimate={"broken": True})
        quote = estimate_project(self.project)
        adapter = TargetAdapter({"provider": "python"}, answer_fn=lambda *args: "B",
                                telemetry_fn=lambda: {"usage": {"input_tokens": 3, "output_tokens": 1}})
        with patch("chameleon.evaluation.direct.create_target_adapter", return_value=adapter), patch(
                "chameleon.models.pricing.estimate_measured_usage", side_effect=ValueError("SECRET_DIAGNOSTIC")):
            output = self.kernel.evaluate(self.project, cost_estimate=quote)
        self.assertEqual(json.loads(output["score"].read_text())["chameleon_score"], 100)
        events = self.kernel.run_events(self.project, output["report"].parent.name)
        costs = [item["telemetry"].get("cost_error_type") for item in events if item["event"] == "row_completed"]
        self.assertEqual(costs, ["ValueError", "ValueError"])
        self.assertNotIn("SECRET_DIAGNOSTIC", json.dumps(events))
        estimate_path = output["report"].parent / "estimate.json"
        estimate_path.write_text('{"tampered":true}')
        with patch("chameleon.evaluation.direct.create_target_adapter") as factory:
            with self.assertRaisesRegex(ValueError, "estimate changed"):
                self.kernel.evaluate(self.project, resume_run_id=output["report"].parent.name)
        factory.assert_not_called()

    def test_tampered_input_and_symlink_artifacts_rejected_without_requests(self):
        output = self.kernel.evaluate(self.project, answer_fn=lambda *args: "B")
        directory = output["report"].parent
        snapshot = directory / "inputs.csv"
        original = snapshot.read_text()
        snapshot.write_text(original.replace("Which number", "Changed number"))
        with patch("chameleon.evaluation.direct.create_target_adapter") as factory:
            with self.assertRaisesRegex(ValueError, "snapshot changed"):
                self.kernel.evaluate(self.project, resume_run_id=directory.name)
        factory.assert_not_called()
        snapshot.write_text(original)
        outside = Path(self.temporary.name) / "outside.txt"
        outside.write_text("untouched")
        (directory / "events.jsonl").unlink()
        (directory / "events.jsonl").symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "symbolic"):
            self.kernel.evaluate(self.project, resume_run_id=directory.name)
        self.assertEqual(outside.read_text(), "untouched")

    def test_connection_diagnostics_are_frozen_separately_and_not_scored_or_counted(self):
        from chameleon.preflight import save_connection_receipt
        receipt = {"status": "connected", "signature": "a" * 64, "checked_at": "2026-01-01T00:00:00+00:00",
                   "provider": "python", "model": "fixture", "base_url": None, "modality": "text",
                   "request_message": "Reply briefly.", "response": "Ready.", "latency_seconds": .01,
                   "usage": {"input_tokens": 17, "output_tokens": 1}, "usage_source": "provider_response"}
        save_connection_receipt(self.project, receipt, role="target")
        output = self.kernel.evaluate(self.project, answer_fn=lambda *args: "B")
        directory = output["report"].parent
        path = directory / "connection_checks.json"
        snapshot = path.read_bytes()
        data = json.loads(snapshot)
        self.assertEqual(len(data["receipts"]), 1)
        self.assertEqual(data["receipts"][0]["usage"]["input_tokens"], 17)
        score = json.loads(output["score"].read_text())
        self.assertEqual(score["execution"]["total"], 2)
        self.assertIsNone(score["usage"]["input_tokens"])
        save_connection_receipt(self.project, {**receipt, "signature": "b" * 64, "response": "Later."}, role="target")
        self.kernel.evaluate(self.project, answer_fn=lambda *args: self.fail("Complete run must not call again"),
                             resume_run_id=directory.name)
        self.assertEqual(path.read_bytes(), snapshot)


class DurableMediaTests(unittest.TestCase):
    setUp = media_fixtures.ReleaseInvariantTests.setUp
    numeric_asset = media_fixtures.ReleaseInvariantTests.numeric_asset
    numeric_project = media_fixtures.ReleaseInvariantTests.numeric_project
    approve = media_fixtures.ReleaseInvariantTests.approve

    def test_media_restart_reuses_exact_saved_response_and_all_assets_stay_bound(self):
        project = self.numeric_project()
        self.approve(project)
        calls = []
        def target(question, options, assets):
            calls.append(assets[0])
            return "A"
        def interrupt(done, total):
            if done == 1:
                raise KeyboardInterrupt()
        with self.assertRaises(RunInterrupted) as raised:
            self.kernel.evaluate(project, answer_fn=target, progress_callback=interrupt)
        output = self.kernel.evaluate(project, answer_fn=target, resume_run_id=raised.exception.run_id)
        self.assertEqual(len(calls), 3)
        score = json.loads(output["score"].read_text())
        self.assertEqual(score["chameleon_score"], 100)
        self.assertEqual(score["execution"]["skipped_completed"], 1)
        self.assertEqual(score["usage_coverage"]["unavailable_requests"], 3)
        with patch("chameleon.models.multimodal.create_multimodal_adapter", side_effect=AssertionError("Already complete")):
            self.kernel.evaluate(project, resume_run_id=raised.exception.run_id)
