"""Actual kernel + worker + filesystem tests, with deterministic inference."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from chameleon.kernel import BenchmarkKernel
from chameleon.models.providers import TargetAdapter
from chameleon.operations import (continue_operation, list_operations, operation_events,
                                  operation_status, project_mutation, request_pause, start_operation, wait_operation,
                                  validate_continuation)
from chameleon.runs import RunBusyError, _RunLock
from tests.test_kernel import questions, variants
from tests import test_release_invariants as media_fixtures


class OperationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.kernel = BenchmarkKernel(self.temporary.name)
        self.project = self.kernel.create_project(questions(), "operation", "fixture", [0, 1], 1, provider="python")
        self.kernel.save_variants(self.project, variants())
        self.kernel.review_variants(self.project, reviewer="Fixture", reason="Known arithmetic equivalence")

    def finished(self, operation):
        state = wait_operation(self.project, operation["operation_id"], timeout=10)
        self.assertFalse(state["active_lock"], state)
        return state

    def hold_state_lock(self):
        publisher = _RunLock(self.project.results_dir / "operations" / ".state.lock")
        publisher.path.parent.mkdir(parents=True, exist_ok=True)
        publisher.acquire()
        self.addCleanup(publisher.close)
        return publisher

    def test_wait_operation_outlasts_short_status_lock_timeout(self):
        # A slow publication can hold the state lock past a dashboard poll's
        # two-second limit. Exercise the real OS lock without slowing down CI.
        publisher = self.hold_state_lock()
        with patch("chameleon.operations.time") as clock, patch("chameleon.runs.time", clock):
            clock.monotonic.return_value = 0

            def advance(seconds):
                clock.monotonic.return_value += seconds
                if clock.monotonic.return_value >= 3:
                    publisher.close()

            clock.sleep.side_effect = advance
            with patch("chameleon.operations._read", return_value={"status": "completed"}) as read:
                status = wait_operation(self.project, "slow", timeout=5)
            read.assert_called_once_with(self.project, "slow")
            self.assertEqual(status["status"], "completed")
            self.assertFalse(status["active_lock"])

    def test_wait_operation_with_expired_deadline_does_not_wait_on_busy_state(self):
        self.hold_state_lock()
        with patch("chameleon.runs.time.sleep", side_effect=AssertionError("Exceeded wait budget")):
            with self.assertRaises(RunBusyError):
                wait_operation(self.project, "busy", timeout=0)

    def test_polling_during_manifest_replacement_waits_for_matching_event(self):
        from concurrent.futures import ThreadPoolExecutor
        from chameleon.runs import _atomic_json

        allow_answer, replaced, publish = threading.Event(), threading.Event(), threading.Event()
        reading, returned = threading.Event(), threading.Event()

        def answer(*args):
            self.assertTrue(allow_answer.wait(5))
            return "B"

        def hold_publication(path, manifest):
            _atomic_json(path, manifest)
            if manifest["status"] == "completed":
                replaced.set()
                self.assertTrue(publish.wait(5))

        def poll(operation_id):
            reading.set()
            snapshot = operation_status(self.project, operation_id)
            returned.set()
            return snapshot, operation_events(self.project, operation_id)

        with patch("chameleon.operations._atomic_json", side_effect=hold_publication), ThreadPoolExecutor(1) as pool:
            launched = start_operation(self.kernel, self.project, stage="evaluation", answer_fn=answer)
            allow_answer.set()
            try:
                self.assertTrue(replaced.wait(5))
                polling = pool.submit(poll, launched["operation_id"])
                self.assertTrue(reading.wait(5))
                self.assertFalse(returned.wait(.1), "Exposed a state before its journal entry was durable")
            finally:
                publish.set()
            snapshot, events = polling.result(timeout=5)
            self.assertEqual(snapshot["status"], "completed")
            self.assertEqual(events[-1]["event"], snapshot["status"])
            self.assertEqual(self.finished(launched)["status"], "completed")

    def test_launch_status_error_does_not_release_a_running_workers_lock(self):
        entered, release = threading.Event(), threading.Event()

        def answer(*args):
            entered.set()
            self.assertTrue(release.wait(5))
            return "B"

        with patch("chameleon.operations.operation_status", side_effect=OSError("Status temporarily unavailable")):
            with self.assertRaisesRegex(OSError, "Status temporarily unavailable"):
                start_operation(self.kernel, self.project, stage="evaluation", answer_fn=answer)
        try:
            self.assertTrue(entered.wait(5))
            with self.assertRaises(RunBusyError), project_mutation(self.project):
                self.fail("Another writer entered during inference")
        finally:
            release.set()
            finished = self.finished(operation_status(self.project))
        self.assertEqual(finished["status"], "completed")

    def test_pause_waits_inflight_commit_continue_skips_saved_invalid_response(self):
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        calls = []

        def answer(*args):
            calls.append(args)
            entered.set()
            self.assertTrue(release.wait(5))
            return "I cannot select a choice"  # Completed invalid answers must not repeat.

        operation = start_operation(self.kernel, self.project, stage="evaluation", answer_fn=answer,
                                    api_key="fixture-session-only-key")
        self.assertTrue(entered.wait(5))
        with self.assertRaises(RunBusyError):
            start_operation(self.kernel, self.project, stage="evaluation", answer_fn=answer)
        for action in (
            lambda: self.kernel.configure(self.project, target={"model": "other"}),
            lambda: self.kernel.save_variants(self.project, self.kernel.load_variants(self.project)),
            lambda: self.kernel.review_variants(self.project, reviewer="Other", reason="Editing during inference"),
            lambda: self.kernel.evaluate(self.project, answer_fn=lambda *args: self.fail("Duplicate foreground call")),
            lambda: self.kernel.generate_variants(self.project),
        ):
            with self.assertRaises(RunBusyError):
                action()
        pausing = request_pause(self.project, operation["operation_id"])
        self.assertEqual(pausing["status"], "pausing")
        self.assertTrue(pausing["active_worker"])
        self.assertEqual(len(calls), 1)
        release.set()
        paused = self.finished(operation)
        self.assertEqual(paused["status"], "paused")
        self.assertEqual(paused["pause_reason"], "user_requested")
        self.assertEqual(paused["progress"]["completed"], 1)
        self.assertEqual(paused["progress"]["indeterminate"], 0)
        self.assertEqual(len(calls), 1)
        continued = continue_operation(self.kernel, self.project, paused["operation_id"],
                                       answer_fn=lambda *args: calls.append(args) or "B")
        complete = self.finished(continued)
        self.assertEqual(complete["status"], "completed")
        self.assertEqual(complete["run_id"], paused["run_id"])
        self.assertEqual(len(calls), 2)
        events = self.kernel.run_events(self.project, complete["run_id"])
        starts = [item["row_id"] for item in events if item["event"] == "row_started"]
        self.assertEqual(len(starts), len(set(starts)))
        for path in self.project.results_dir.rglob("*"):
            if path.is_file() and path.suffix in {".json", ".jsonl", ".csv", ".md"}:
                self.assertNotIn("fixture-session-only-key", path.read_text())

    def test_provider_failure_pauses_once_and_retries_only_failed_and_pending(self):
        calls = []

        def target(*args):
            calls.append(args)
            if len(calls) == 2:
                raise RuntimeError("PRIVATE credit balance and credential diagnostics")
            return "B"

        operation = start_operation(self.kernel, self.project, stage="evaluation", answer_fn=target)
        paused = self.finished(operation)
        self.assertEqual(paused["status"], "paused")
        self.assertEqual(paused["pause_reason"], "provider_error")
        self.assertEqual((paused["progress"]["completed"], paused["progress"]["failed"]), (1, 1))
        self.finished(continue_operation(self.kernel, self.project, paused["operation_id"], answer_fn=target))
        self.assertEqual(len(calls), 3)
        self.assertNotIn("PRIVATE", json.dumps(operation_events(self.project, paused["operation_id"])))
        self.assertNotIn("PRIVATE", json.dumps(self.kernel.run_events(self.project, paused["run_id"])))

    def test_history_poll_during_resume_retries_only_the_failed_request(self):
        calls = []

        def answer(question, options):
            calls.append(question)
            if len(calls) == 2:
                raise ConnectionError()
            return "B"

        paused = self.finished(start_operation(self.kernel, self.project, stage="evaluation", answer_fn=answer))
        self.assertEqual(paused["status"], "paused")
        run_id = paused["run_id"]
        directory = Path(self.kernel.run_status(self.project, run_id)["run_directory"])
        # Hold the same short-lived lock as run_status until the worker
        # actually encounters it. No assumptions about thread scheduling.
        probe = _RunLock(directory / ".writer.lock")
        probe.acquire()
        self.addCleanup(probe.close)
        collided = threading.Event()
        acquire = _RunLock.acquire

        def observe_attempt(lock):
            try:
                acquire(lock)
            except RunBusyError:
                if lock.path == probe.path:
                    collided.set()
                raise

        with patch.object(_RunLock, "acquire", observe_attempt):
            resumed = start_operation(self.kernel, self.project, stage="evaluation",
                                      resume_run_id=run_id, answer_fn=answer)
            try:
                self.assertTrue(collided.wait(5))
            finally:
                probe.close()
            finished = self.finished(resumed)
        self.assertEqual(finished["status"], "completed", finished)
        self.assertEqual(finished["run_id"], run_id)
        self.assertEqual(len(calls), 3)
        self.assertNotEqual(calls[0], calls[1])
        self.assertEqual(calls[1], calls[2])

    def test_pause_before_submission_defers_row_and_replay_has_no_indeterminate_request(self):
        calls = []
        def pause_before_request(event):
            if event["event"] == "row_started":
                request_pause(self.project)
        paused = self.finished(start_operation(self.kernel, self.project, stage="evaluation",
                                               answer_fn=lambda *args: calls.append(args) or "B",
                                               event_callback=pause_before_request))
        self.assertEqual(calls, [])
        self.assertEqual((paused["progress"]["pending"], paused["progress"]["indeterminate"]), (2, 0))
        self.assertIn("row_deferred", [event["event"] for event in self.kernel.run_events(self.project, paused["run_id"])])
        validate_continuation(self.kernel, self.project, paused["operation_id"])
        complete = self.finished(continue_operation(self.kernel, self.project, paused["operation_id"],
                                                   answer_fn=lambda *args: calls.append(args) or "B"))
        self.assertEqual((complete["status"], len(calls)), ("completed", 2))

    def test_generation_pause_keeps_completed_slot_and_review_gate_is_mandatory(self):
        # Clear only the generated slot so the real generator creates a journal.
        draft = self.kernel.load_variants(self.project)
        draft.loc[draft.miu.ne(0), "distorted_question"] = ""
        self.kernel.save_variants(self.project, draft, allow_incomplete=True)
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        calls = []

        def rewrite(messages):
            calls.append(messages)
            entered.set()
            self.assertTrue(release.wait(5))
            return "Adding two to two yields which number?"

        adapter = TargetAdapter({"provider": "python"}, complete_fn=rewrite)
        with patch("chameleon.distortion.generator.create_target_adapter", return_value=adapter):
            operation = start_operation(self.kernel, self.project, stage="generation", model="fixture", provider="python")
            self.assertTrue(entered.wait(5))
            request_pause(self.project, operation["operation_id"])
            release.set()
            paused = self.finished(operation)
        self.assertEqual(paused["status"], "paused")
        self.assertEqual(len(calls), 1)
        self.assertTrue(self.kernel.load_variants(self.project).distorted_question.str.strip().ne("").all())
        with patch("chameleon.distortion.generator.create_target_adapter", side_effect=AssertionError("Do not regenerate")):
            ready = self.finished(continue_operation(self.kernel, self.project, paused["operation_id"]))
        self.assertEqual(ready["status"], "needs_review")
        with self.assertRaisesRegex(ValueError, "Approve every variant"):
            continue_operation(self.kernel, self.project, ready["operation_id"], stage="evaluation", answer_fn=lambda *args: "B")
        with self.assertRaisesRegex(ValueError, "require semantic review"):
            start_operation(self.kernel, self.project, stage="evaluation", require_review=False)
        self.kernel.review_variants(self.project, reviewer="Fixture", reason="Same arithmetic")
        complete = self.finished(continue_operation(self.kernel, self.project, ready["operation_id"], stage="evaluation",
                                                   answer_fn=lambda *args: "B"))
        self.assertEqual(complete["status"], "completed")
        self.assertEqual(complete["operation_id"], operation["operation_id"])
        self.assertEqual(set(complete["stage_runs"]), {"generation", "evaluation"})

    def test_generation_credit_failure_does_not_retry_three_times_or_visit_more_slots(self):
        draft = self.kernel.load_variants(self.project)
        draft.loc[draft.miu.ne(0), "distorted_question"] = ""
        self.kernel.save_variants(self.project, draft, allow_incomplete=True)
        calls = []

        def failure(messages):
            calls.append(messages)
            raise RuntimeError("PRIVATE quota details")

        adapter = TargetAdapter({"provider": "python"}, complete_fn=failure)
        with patch("chameleon.distortion.generator.create_target_adapter", return_value=adapter):
            paused = self.finished(start_operation(self.kernel, self.project, model="fixture", provider="python"))
        self.assertEqual(len(calls), 1)
        self.assertEqual((paused["status"], paused["pause_reason"]), ("paused", "provider_error"))
        events = self.kernel.run_events(self.project, paused["run_id"])
        self.assertEqual(sum(event["event"] == "generation_attempt_completed" for event in events), 1)
        self.assertNotIn("PRIVATE", json.dumps(events))

    def test_process_exit_reconnects_then_explicit_continue_preserves_committed_response(self):
        script = r'''
import os, sys, time
from chameleon.kernel import BenchmarkKernel
from chameleon.operations import start_operation
kernel = BenchmarkKernel(sys.argv[1])
project = kernel.load_project("operation")
def exit_after_commit(event):
    if event["event"] == "row_completed":
        os._exit(0)
start_operation(kernel, project, stage="evaluation", answer_fn=lambda *args: "B", event_callback=exit_after_commit)
time.sleep(10)
raise RuntimeError("Worker did not commit")
'''
        process = subprocess.run([sys.executable, "-c", script, self.temporary.name], capture_output=True, timeout=15)
        self.assertEqual(process.returncode, 0, process.stderr.decode())
        paused = operation_status(self.project)
        self.assertEqual((paused["status"], paused["pause_reason"]), ("paused", "worker_disconnected"))
        self.assertEqual(paused["progress"]["completed"], 1)
        calls = []
        complete = self.finished(continue_operation(self.kernel, self.project, paused["operation_id"],
                                                   answer_fn=lambda *args: calls.append(args) or "B"))
        self.assertEqual(complete["status"], "completed")
        self.assertEqual(len(calls), 1)

    def test_destination_change_and_linked_storage_rejected_before_work(self):
        def failed(*args):
            raise TimeoutError("private")
        paused = self.finished(start_operation(self.kernel, self.project, stage="evaluation", answer_fn=failed))
        with self.assertRaisesRegex(ValueError, "saved model and destination"):
            continue_operation(self.kernel, self.project, paused["operation_id"], model="other", answer_fn=failed)
        self.assertEqual(len(list_operations(self.project)), 1)
        lock = self.project.results_dir / "operations" / ".writer.lock"
        lock.unlink()
        outside = Path(self.temporary.name) / "external"
        outside.write_text("untouched")
        lock.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "symbolic"):
            start_operation(self.kernel, self.project, stage="evaluation", answer_fn=failed)
        self.assertEqual(outside.read_text(), "untouched")

    def test_launch_quote_survives_review_restart_and_is_reused_for_evaluation(self):
        from chameleon.models.pricing import estimate_project
        quote = estimate_project(self.project, manual_rates={"target": {"input_per_million": 2, "output_per_million": 3}})
        ready = self.finished(start_operation(self.kernel, self.project, cost_estimate=quote))
        self.assertEqual(ready["status"], "needs_review")
        self.assertEqual(ready["request_plan"], quote["request_plan"])
        self.assertEqual(ready["cost_estimate"]["target"]["pricing"]["input_per_million"], 2)
        reloaded = self.kernel.load_project("operation")
        operation = continue_operation(self.kernel, reloaded, ready["operation_id"], stage="evaluation", answer_fn=lambda *args: "B")
        complete = self.finished(operation)
        directory = Path(self.kernel.run_status(reloaded, complete["run_id"])["run_directory"])
        self.assertEqual(json.loads((directory / "estimate.json").read_text()), ready["cost_estimate"])
        self.assertEqual(operation_status(reloaded)["cost_estimate"], ready["cost_estimate"])

    def test_generation_uses_accepted_manual_rates_and_cost_errors_do_not_drop_paid_response(self):
        from chameleon.models.pricing import estimate_project
        self.project = self.kernel.configure(self.project, generator={"provider": "python", "model": "fixture"})
        quote = estimate_project(self.project, manual_rates={"generator": {"input_per_million": 2, "output_per_million": 3}})
        for broken_cost in (False, True):
            with self.subTest(broken_cost=broken_cost):
                rows = self.kernel.load_variants(self.project)
                rows.loc[rows.miu.ne(0), "distorted_question"] = ""
                self.kernel.save_variants(self.project, rows, allow_incomplete=True)
                adapter = TargetAdapter({"provider": "python"}, complete_fn=lambda messages: "Adding two to two yields which number?",
                                        telemetry_fn=lambda: {"usage": {"input_tokens": 10, "output_tokens": 2}, "usage_source": "provider_response"})
                from contextlib import nullcontext
                cost_context = patch("chameleon.models.pricing.estimate_measured_usage", side_effect=ValueError("PRIVATE pricing error")) if broken_cost else nullcontext()
                with patch("chameleon.distortion.generator.create_target_adapter", return_value=adapter), cost_context:
                    ready = self.finished(start_operation(self.kernel, self.project, cost_estimate=quote))
                self.assertEqual(ready["status"], "needs_review")
                self.assertTrue(self.kernel.load_variants(self.project).distorted_question.str.strip().ne("").all())
                directory = Path(self.kernel.run_status(self.project, ready["run_id"])["run_directory"])
                self.assertEqual(json.loads((directory / "estimate.json").read_text()), ready["cost_estimate"])
                events = self.kernel.run_events(self.project, ready["run_id"])
                attempt = next(event for event in events if event["event"] == "generation_attempt_completed")
                if broken_cost:
                    self.assertEqual(attempt["telemetry"]["cost_error_type"], "ValueError")
                    self.assertNotIn("PRIVATE", json.dumps(events))
                else:
                    self.assertAlmostEqual(ready["progress"]["cost"]["estimated_usd"], .000026)
                    self.kernel.review_variants(self.project, reviewer="Fixture", reason="Same arithmetic")
                    complete = self.finished(continue_operation(self.kernel, self.project, ready["operation_id"],
                                                               stage="evaluation", answer_fn=lambda *args: "B"))
                    evaluated = Path(self.kernel.run_status(self.project, complete["run_id"])["run_directory"])
                    generation = json.loads((evaluated / "generation_run.json").read_text())
                    self.assertEqual(generation["estimate_file"], "generation_estimate.json")
                    self.assertEqual(json.loads((evaluated / generation["estimate_file"]).read_text()), ready["cost_estimate"])

    def test_changed_design_or_corrupt_manifest_cannot_continue(self):
        ready = self.finished(start_operation(self.kernel, self.project))
        changed = self.kernel.configure(self.project, scoring={"weighting": "severity"})
        with self.assertRaisesRegex(ValueError, "design changed"):
            continue_operation(self.kernel, changed, ready["operation_id"], answer_fn=lambda *args: "B")
        with self.assertRaisesRegex(ValueError, "design changed"):
            validate_continuation(self.kernel, changed, ready["operation_id"])
        path = Path(ready["operation_directory"]) / "operation.json"
        path.write_text('{"schema_version":1,"operation_id":' + json.dumps(ready["operation_id"]) + ',"progress":NaN}')
        with self.assertRaisesRegex(ValueError, "manifest is invalid"):
            operation_status(self.project, ready["operation_id"])

    def test_operation_manifest_and_events_links_are_rejected(self):
        import os
        ready = self.finished(start_operation(self.kernel, self.project))
        directory = Path(ready["operation_directory"])
        for filename in ("operation.json", "events.jsonl"):
            path = directory / filename
            backup = path.read_bytes()
            outside = Path(self.temporary.name) / (filename + ".external")
            outside.write_bytes(backup)
            for link in (os.link, os.symlink):
                with self.subTest(filename=filename, link=link.__name__):
                    path.unlink()
                    link(outside, path)
                    with self.assertRaisesRegex(ValueError, "symbolic or hard links"):
                        operation_status(self.project, ready["operation_id"])
                    with self.assertRaisesRegex(ValueError, "symbolic or hard links"):
                        operation_events(self.project, ready["operation_id"])
                    self.assertEqual(outside.read_bytes(), backup)
                    path.unlink()
                    path.write_bytes(backup)

    def test_changed_reviewed_inputs_fail_readonly_continuation_before_any_diagnostic(self):
        def failed(*args):
            raise TimeoutError("private")
        paused = self.finished(start_operation(self.kernel, self.project, stage="evaluation", answer_fn=failed))
        rows = self.kernel.load_variants(self.project)
        rows.loc[rows.miu.ne(0), "distorted_question"] = "What number results from summing two and two?"
        self.kernel.save_variants(self.project, rows)
        self.kernel.review_variants(self.project, reviewer="Fixture", reason="Changed but equivalent")
        with self.assertRaisesRegex(ValueError, "reviewed inputs"):
            validate_continuation(self.kernel, self.project, paused["operation_id"])

    def test_damaged_run_fails_before_paid_continuation_probe_and_keeps_original_files(self):
        def pause_after_response(event):
            if event["event"] == "row_completed":
                request_pause(self.project)

        paused = self.finished(start_operation(self.kernel, self.project, stage="evaluation",
                                               answer_fn=lambda *args: "B", event_callback=pause_after_response))
        self.assertEqual(paused["progress"]["completed"], 1)
        directory = self.project.results_dir / "direct" / paused["run_id"]
        path = directory / "events.jsonl"
        original = path.read_bytes()
        manifest = (directory / "run.json").read_bytes()
        # A partial write *after* the checkpoint is recoverable, but preflight
        # does not repair it until the operation actually starts.
        partial = original + b'{"event":'
        path.write_bytes(partial)
        validate_continuation(self.kernel, self.project, paused["operation_id"])
        self.assertEqual(path.read_bytes(), partial)
        truncated = original.splitlines(keepends=True)[0]
        path.write_bytes(truncated)
        with self.assertRaisesRegex(ValueError, "journal is incomplete"):
            validate_continuation(self.kernel, self.project, paused["operation_id"])
        self.assertEqual(path.read_bytes(), truncated)
        self.assertEqual((directory / "run.json").read_bytes(), manifest)


class MediaOperationTests(unittest.TestCase):
    setUp = media_fixtures.ReleaseInvariantTests.setUp
    numeric_asset = media_fixtures.ReleaseInvariantTests.numeric_asset
    numeric_project = media_fixtures.ReleaseInvariantTests.numeric_project
    approve = media_fixtures.ReleaseInvariantTests.approve

    def test_media_cooperative_pause_preserves_asset_bound_committed_response(self):
        project = self.numeric_project()
        self.approve(project)
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        seen = []

        def answer(question, options, assets):
            import hashlib
            seen.append(hashlib.sha256(Path(assets[0]).read_bytes()).hexdigest())
            entered.set()
            self.assertTrue(release.wait(5))
            return "A"

        launched = start_operation(self.kernel, project, stage="evaluation", answer_fn=answer)
        self.assertTrue(entered.wait(5))
        request_pause(project, launched["operation_id"])
        release.set()
        paused = wait_operation(project, launched["operation_id"], timeout=10)
        self.assertEqual(paused["status"], "paused")
        self.assertEqual(len(seen), 1)
        continue_operation(self.kernel, project, launched["operation_id"], answer_fn=answer)
        complete = wait_operation(project, launched["operation_id"], timeout=10)
        self.assertEqual(complete["status"], "completed")
        self.assertEqual(len(seen), 3)


if __name__ == "__main__":
    unittest.main()
