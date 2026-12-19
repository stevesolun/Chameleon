"""Durable, destination-bound request journals for resumable evaluations."""

from collections import deque
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import time
from uuid import uuid4

import pandas as pd

from chameleon.models.usage import call_telemetry, finish_reason


SUCCESS_STATUSES = {"completed", "invalid_answer"}


class RunBusyError(ValueError):
    pass


class RunInterrupted(KeyboardInterrupt):
    def __init__(self, run_id, reports):
        super().__init__(f"Run {run_id} was interrupted; completed responses are saved.")
        self.run_id, self.reports = run_id, reports


def _now():
    return datetime.now(timezone.utc).isoformat()


def _public(value):
    """Drop credential/header fields from runtime metadata, never log SDK errors."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            key = str(key)
            if key == "api_key_env":
                if item is None or (isinstance(item, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", item)):
                    result[key] = item
                continue
            if any(word in key.lower() for word in ("api_key", "authorization", "password", "secret", "header")):
                continue
            result[key] = _public(item)
        return result
    if isinstance(value, (list, tuple)):
        return [_public(item) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item"):
        return _public(value.item())
    return str(value)


def _dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(_dump(value))
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        _sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _sync_directory(path):
    if os.name != "nt":
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def validate_run_estimate(project, quote, configuration, resume_run_id):
    if quote is None or resume_run_id is not None:
        return quote
    from chameleon.models.pricing import validate_estimate
    return validate_estimate(project, quote, connection_overrides={"target": {key: configuration["target"][key] for key in ("provider", "model", "base_url")}})


class _RunLock:
    def __init__(self, path):
        self.path, self.stream = Path(path), None

    def acquire(self):
        if self.path.is_symlink() or (self.path.exists() and self.path.stat().st_nlink != 1):
            raise ValueError("Writer locks cannot be symbolic or hard links.")
        descriptor = os.open(self.path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
        self.stream = os.fdopen(descriptor, "r+b", buffering=0)
        try:
            info = os.fstat(self.stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("Writer locks must be ordinary, unlinked files.")
            if os.name == "nt":
                import msvcrt
                if info.st_size == 0:
                    self.stream.write(b"0")
                    self.stream.flush()
                self.stream.seek(0)
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, BlockingIOError):
            self.stream.close()
            self.stream = None
            raise RunBusyError("This run or project already has an active writer. Wait for it to pause or finish before continuing.") from None
        except BaseException:
            self.stream.close()
            self.stream = None
            raise

    def acquire_with_timeout(self, timeout):
        """Bound contention retries to lock acquisition, before any journal I/O."""
        deadline = time.monotonic() + timeout
        while True:
            try:
                return self.acquire()
            except RunBusyError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(.01)

    def close(self):
        if self.stream is None:
            return
        if os.name == "nt":
            import msvcrt
            self.stream.seek(0)
            msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
        self.stream.close()
        self.stream = None


def run_directory(project, run_id=None, *, kind="evaluation"):
    if kind not in ("evaluation", "generation"):
        raise ValueError("Unknown run kind.")
    if run_id is None:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("Pass a saved run ID, not a filesystem path.")
    root = project.project_dir.resolve()
    results = project.results_dir
    if results.is_symlink():
        raise ValueError("The results directory cannot be a symbolic link.")
    try:
        results.resolve().relative_to(root)
    except ValueError as exc:
        raise ValueError("Run artifacts must remain inside the project directory.") from exc
    base = results / ("generation" if kind == "generation" else "direct")
    if base.is_symlink():
        raise ValueError("The run storage directory cannot be a symbolic link.")
    base = base.resolve()
    path = base / run_id
    if path.resolve().parent != base:
        raise ValueError("Run directories must remain inside the project.")
    return path


def _safe_report_paths(directory):
    """Validate both the run-level exports and the portable report folder."""
    final = directory / "final_report"
    if directory.is_symlink() or final.is_symlink() or (final.exists() and not final.is_dir()):
        raise ValueError("Report directories must be ordinary directories, not symbolic links.")
    for name in ("score.json", "results.csv", "REPORT.md", "failures.csv",
                 "final_report/REPORT.md", "final_report/score.json", "final_report/REPORT.pdf"):
        try:
            info = (directory / name).lstat()
        except FileNotFoundError:
            continue
        if info.st_nlink > 1 or not stat.S_ISREG(info.st_mode):
            raise ValueError("Report artifacts cannot be symbolic links, hard links or special files.")


def _safe_artifacts(directory):
    if directory.is_symlink() or directory.parent.is_symlink() or directory.parent.parent.is_symlink():
        raise ValueError("A run directory cannot be a symbolic link.")
    _safe_report_paths(directory)
    for name in ("run.json", "inputs.csv", "events.jsonl", "estimate.json", ".writer.lock",
                 "generation_run.json", "generation_events.jsonl", "generation_estimate.json", "connection_checks.json"):
        path = directory / name
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if info.st_nlink > 1 or not stat.S_ISREG(info.st_mode):
            raise ValueError("Run artifacts cannot be symbolic links, hard links or special files.")


def evaluation_configuration(project, model, provider, base_url, answer_policy, require_review):
    from chameleon.core.experiment import get_experiment_settings
    from chameleon.models.providers import PROVIDER_SPECS, PROMPT_VERSION, SYSTEM_PROMPT, REFERENCE_SYSTEM_PROMPT, normalize_provider, validate_endpoint
    from chameleon.models.answers import ANSWER_PARSER_VERSION
    settings = get_experiment_settings(project)
    provider = normalize_provider(provider, base_url)
    base_url = validate_endpoint(base_url)
    saved = settings["target"]
    key_env = saved["api_key_env"] if provider == saved["provider"] and base_url == saved["base_url"] else PROVIDER_SPECS[provider]["api_key_env"]
    target = {"model": model, "provider": provider, "base_url": base_url, "api_key_env": key_env}
    from chameleon.media.local import local_modality, PROTOCOL, settings_for
    media = local_modality(provider, model, base_url)
    sampling = settings_for(media) if media else "SDK/provider defaults"
    return {**target, "target": target, "scoring": settings["scoring"], "require_review": require_review,
            "experiment": {key: settings[key] for key in ("modality", "levels", "variants", "axis", "transform", "seed", "parameters", "transport")},
            "answer_policy": answer_policy, "answer_parser_version": ANSWER_PARSER_VERSION,
            "prompt_version": PROTOCOL if media else PROMPT_VERSION, "prompt_sha256": hashlib.sha256(_dump({
                "multiple_choice": SYSTEM_PROMPT, "reference_answer": REFERENCE_SYSTEM_PROMPT}).encode()).hexdigest(),
            "generation_settings": {"sampling": sampling, "timeout_seconds": 60.0, "max_output_tokens": None}}


def finalize_evaluation(project, result, journal, modality):
    from chameleon.benchmark import write_benchmark_report
    from chameleon.core.experiment import get_experiment_settings
    result["benchmark_module"] = modality
    result.attrs["experiment_settings"] = get_experiment_settings(project)
    interrupted = result.attrs.get("interrupted", False)
    paused = result.attrs.get("paused", False)
    status = "paused" if paused else "interrupted" if interrupted else "complete" if result.evaluation_status.isin(SUCCESS_STATUSES).all() else "incomplete"
    result.attrs["execution"] = {"run_id": journal.run_id, "status": status, "resumed": bool(journal.manifest["resume_count"]),
                                 "resume_count": journal.manifest["resume_count"], "skipped_completed": journal.manifest["skipped_completed"],
                                 "created_at": journal.manifest["created_at"], "updated_at": _now(),
                                 "fingerprint": journal.fingerprint, "input_fingerprint": journal.input_fingerprint,
                                 "pause_reason": result.attrs.get("pause_reason"),
                                 "journal": "events.jsonl", "input_snapshot": "inputs.csv", **journal.snapshot()}
    paths = write_benchmark_report(result, journal.directory)
    journal.finish(status)
    if interrupted:
        raise RunInterrupted(journal.run_id, paths)
    return paths


def _input_records(data):
    from chameleon.core.experiment import INPUT_FIELDS
    fields = [field for field in (*INPUT_FIELDS, "generator_provider", "generator_model", "question_origin") if field in data]
    records = []
    for _, row in data.iterrows():
        record = {}
        for field in fields:
            value = row[field]
            if value is None or value is pd.NA or (not isinstance(value, (dict, list)) and pd.isna(value)):
                value = None
            elif field in ("miu", "question_mu", "media_mu"):
                value = float(value)
            elif field == "trial_index":
                value = int(value)
            elif field in ("options_json", "provenance_json") and isinstance(value, str) and value:
                value = json.loads(value)
            else:
                value = str(value)
            record[field] = value
        records.append(record)
    return records


def row_identity(row):
    identity = [str(row["question_id"]), float(row["miu"]), str(row["distortion_id"]),
                int(row["trial_index"]) if "trial_index" in row else None]
    return hashlib.sha256(_dump(identity).encode()).hexdigest()


class RunJournal:
    def __init__(self, directory, *, kind="evaluation", inputs, configuration, resume=False,
                 event_callback=None, cost_estimate=None):
        self.directory = Path(directory)
        self.run_id = self.directory.name
        self.inputs, self.configuration = inputs.copy(), _public(configuration)
        self.row_ids = [row_identity(row) for _, row in inputs.iterrows()]
        if len(self.row_ids) != len(set(self.row_ids)):
            raise ValueError("Run input rows need distinct stable identities.")
        payload = sorted(_input_records(inputs), key=_dump)
        self.fingerprint = hashlib.sha256(_dump({"inputs": payload, "configuration": self.configuration}).encode()).hexdigest()
        self.input_fingerprint = hashlib.sha256(_dump(payload).encode()).hexdigest()
        self.resume, self.kind, self.callback = resume, kind, event_callback
        self.estimate = _public(cost_estimate) if cost_estimate is not None else None
        self.records, self.active = {}, set()
        self.finish_reasons = {}
        self.committed = set()
        self._event_digest = hashlib.sha256()
        self._event_count = 0
        self.manifest, self.lock = {}, None
        from chameleon.operations import current_control
        self.control = current_control()
        from chameleon.run_metrics import RunMetrics
        scoring = self.configuration.get("scoring", {}) if kind == "evaluation" else {"aggregation": "mean"}
        self.metrics = RunMetrics(inputs, self.row_ids, scoring)

    def _load_checkpoint(self, *, repair_tail=False):
        """Load a fresh journal under the project or run lock, without submitting any requests."""
        _safe_artifacts(self.directory)
        self.manifest = json.loads((self.directory / "run.json").read_text(encoding="utf-8"))
        if not isinstance(self.manifest, dict) or self.manifest.get("run_id") != self.run_id or self.manifest.get("kind") != self.kind:
            raise ValueError("Saved run identity changed; refusing unsafe resume.")
        if self.manifest.get("fingerprint") != self.fingerprint:
            raise ValueError("Cannot resume: reviewed inputs, model destination, scoring, prompt/parser or generation settings changed. Restore the saved configuration or start a new run.")
        # Preserve literal questions, subjects and model names such as
        # '001'. _input_records parses only μ and trial fields as numbers.
        snapshot = pd.read_csv(self.directory / "inputs.csv", keep_default_na=False, dtype=str)
        stored_hash = hashlib.sha256(_dump(sorted(_input_records(snapshot), key=_dump)).encode()).hexdigest()
        if stored_hash != self.input_fingerprint:
            raise ValueError("Saved run input snapshot changed; refusing unsafe resume.")
        if (self.directory / "estimate.json").is_file():
            self.estimate = json.loads((self.directory / "estimate.json").read_text(encoding="utf-8"))
            if hashlib.sha256(_dump(self.estimate).encode()).hexdigest() != self.manifest.get("estimate_sha256"):
                raise ValueError("Saved run estimate changed; refusing unsafe resume.")
        else:
            if self.manifest.get("estimate_file"):
                raise ValueError("Saved run estimate is missing; refusing unsafe resume.")
            self.estimate = None
        self._replay(repair_tail=repair_tail)

    def __enter__(self):
        _safe_artifacts(self.directory)
        if self.resume:
            if not (self.directory / "run.json").is_file():
                raise FileNotFoundError("No durable journal exists for this run. Start a new evaluation.")
        else:
            self.directory.mkdir(parents=True, exist_ok=False)
        self.lock = _RunLock(self.directory / ".writer.lock")
        if self.resume:
            # History refreshes briefly take this same lock in run_status.
            # The kernel already excludes other writers at the project level.
            self.lock.acquire_with_timeout(.5)
        else:
            self.lock.acquire()
        try:
            if self.resume:
                self._load_checkpoint(repair_tail=True)
                self.manifest["resume_count"] = self.manifest.get("resume_count", 0) + 1
                self.manifest["skipped_completed"] = sum(record.get("evaluation_status") in SUCCESS_STATUSES for record in self.records.values())
            else:
                self.manifest = {"schema_version": 1, "run_id": self.run_id, "id": self.run_id,
                                 "kind": self.kind, "created_at": _now(), "configuration": self.configuration,
                                 "fingerprint": self.fingerprint, "input_fingerprint": self.input_fingerprint,
                                 "resume_count": 0, "skipped_completed": 0,
                                 "delivery_note": "A request interrupted after submission but before durable response commit is indeterminate and may be repeated on explicit resume."}
                with (self.directory / "inputs.csv").open("w", encoding="utf-8", newline="") as stream:
                    self.inputs.to_csv(stream, index=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                if self.estimate is not None:
                    _atomic_json(self.directory / "estimate.json", self.estimate)
                    self.manifest["estimate_file"] = "estimate.json"
                    self.manifest["estimate_sha256"] = hashlib.sha256(_dump(self.estimate).encode()).hexdigest()
                self._snapshot_generation()
                self._snapshot_diagnostics()
            self.manifest["status"] = "running"
            self.event("resumed" if self.resume else "started")
            return self
        except BaseException:
            self.lock.close()
            raise

    def _snapshot_generation(self):
        if self.kind != "evaluation":
            return
        base = self.directory.parent.parent / "generation"
        if base.is_symlink():
            raise ValueError("Generation journal storage cannot be a symbolic link.")
        candidates = sorted(base.glob("*/run.json"), reverse=True)
        if not candidates:
            return
        source = candidates[0].parent
        _safe_artifacts(source)
        lock = _RunLock(source / ".writer.lock")
        try:
            lock.acquire()
        except RunBusyError:
            self.manifest["generation_snapshot_note"] = "Generation was active at evaluation start; no mutable journal snapshot was copied."
            return
        try:
            import shutil
            for filename, destination in (("run.json", "generation_run.json"), ("events.jsonl", "generation_events.jsonl")):
                if (source / filename).is_file():
                    with (source / filename).open("rb") as reader, (self.directory / destination).open("wb") as writer:
                        shutil.copyfileobj(reader, writer)
                        writer.flush()
                        os.fsync(writer.fileno())
            copied_manifest = self.directory / "generation_run.json"
            if copied_manifest.is_file():
                generation = json.loads(copied_manifest.read_text(encoding="utf-8"))
                if generation.get("estimate_file"):
                    if generation["estimate_file"] != "estimate.json" or not (source / "estimate.json").is_file():
                        raise ValueError("The generation estimate snapshot is missing or invalid.")
                    estimate = json.loads((source / "estimate.json").read_text(encoding="utf-8"))
                    if hashlib.sha256(_dump(estimate).encode()).hexdigest() != generation.get("estimate_sha256"):
                        raise ValueError("The generation estimate changed after its run.")
                    _atomic_json(self.directory / "generation_estimate.json", estimate)
                    generation["estimate_file"] = "generation_estimate.json"
                    _atomic_json(copied_manifest, generation)
            self.manifest["generation_run_id"] = source.name
            self.manifest["generation_snapshot_note"] = "Latest generation invocation at evaluation start; earlier invocations and manual edits are recorded separately."
        finally:
            lock.close()

    def _snapshot_diagnostics(self):
        """Freeze pre-run checks separately from benchmark requests and costs."""
        if self.kind != "evaluation":
            return
        source = self.directory.parent.parent.parent / "connection_checks"
        if source.is_symlink():
            raise ValueError("Connection-check storage cannot use symbolic links.")
        files = sorted(source.glob("*.json"))
        if not files:
            return
        from chameleon.models.providers import validate_endpoint
        fields = {"role", "status", "signature", "checked_at", "provider", "model", "base_url", "modality",
                  "request_message", "response", "response_truncated", "latency_seconds", "usage", "usage_source", "note"}
        receipts = []
        for path in files[-1000:]:
            if path.is_symlink():
                raise ValueError("Connection-check receipts cannot use symbolic links.")
            descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            with os.fdopen(descriptor, "rb") as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 65536:
                    raise ValueError("A connection-check receipt has an invalid type or size.")
                raw = json.loads(stream.read(65537))
            if not isinstance(raw, dict):
                raise ValueError("A connection-check receipt must be an object.")
            receipt = _public({key: value for key, value in raw.items() if key in fields})
            receipt["base_url"] = validate_endpoint(receipt.get("base_url"))
            for key in ("response", "request_message"):
                if key in receipt:
                    if not isinstance(receipt[key], str):
                        raise ValueError("A connection-check receipt contains invalid text.")
                    if len(receipt[key]) > 2048:
                        receipt[key] = receipt[key][:2048]
                        receipt["snapshot_text_truncated"] = True
            if "usage" in receipt:
                from chameleon.run_metrics import TOKEN_FIELDS
                usage = receipt["usage"] if isinstance(receipt["usage"], dict) else {}
                receipt["usage"] = {key: value for key, value in usage.items() if key in TOKEN_FIELDS
                                    and isinstance(value, int) and not isinstance(value, bool) and value >= 0}
            receipts.append(receipt)
        snapshot = {"schema_version": 1, "captured_at": _now(), "receipts": receipts,
                    "omitted_older_receipts": max(0, len(files) - len(receipts)),
                    "scope": "Project connection diagnostics saved before this evaluation; these are separate from scored benchmark requests and its usage totals.",
                    "cost_note": "Diagnostic charges are unknown unless separately reported by the provider; they are not inferred from benchmark costs."}
        _atomic_json(self.directory / "connection_checks.json", snapshot)
        self.manifest["connection_checks_file"] = "connection_checks.json"
        self.manifest["connection_checks_sha256"] = hashlib.sha256(_dump(snapshot).encode()).hexdigest()

    def _track_event(self, line):
        self._event_digest.update(line.rstrip(b"\r\n") + b"\n")
        self._event_count += 1

    def _replay(self, repair_tail=False):
        path = self.directory / "events.jsonl"
        if not path.is_file():
            raise ValueError("Saved run journal is missing. Restore events.jsonl before resuming.")
        # Each append is fsynced *before* run.json is replaced. A crash can
        # therefore leave additional valid events, never fewer committed ones.
        expected = self.manifest.get("journal_event_count")
        if "journal_event_count" in self.manifest or "journal_sha256" in self.manifest:
            if type(expected) is not int or expected < 1 or not isinstance(self.manifest.get("journal_sha256"), str):
                raise ValueError("Invalid run journal checkpoint; refusing unsafe resume.")
        offset = 0
        known_rows = set(self.row_ids)
        truncated = unterminated = False
        with path.open("rb") as stream:
            while raw := stream.readline():
                try:
                    event = json.loads(raw)
                except (ValueError, UnicodeDecodeError):
                    if raw.endswith(b"\n"):
                        raise ValueError("Run journal contains a corrupt record; refusing unsafe resume.")
                    truncated = True
                    break
                self._track_event(raw)
                if self._event_count == expected and self._event_digest.hexdigest() != self.manifest["journal_sha256"]:
                    raise ValueError("Saved run journal changed. Restore events.jsonl before resuming.")
                if (not isinstance(event, dict) or event.get("run_id") != self.run_id or event.get("kind") != self.kind
                        or not isinstance(event.get("event"), str)):
                    raise ValueError("Invalid run journal event; refusing unsafe resume.")
                offset += len(raw)
                unterminated = not raw.endswith(b"\n")
                row_id = event.get("row_id")
                if event["event"] in ("row_started", "row_completed", "row_failed", "row_indeterminate", "row_deferred"):
                    if not isinstance(row_id, str) or row_id not in known_rows:
                        raise ValueError("Unrecognized row in the run journal; refusing unsafe resume.")
                    if self.records.get(row_id, {}).get("evaluation_status") in SUCCESS_STATUSES:
                        raise ValueError("Run journal repeats a completed response; refusing unsafe resume.")
                if event["event"] == "row_started":
                    self.active.add(row_id)
                    self.committed.discard(row_id)
                    self.metrics.start(row_id)
                elif event["event"] in ("row_completed", "row_failed"):
                    if not isinstance(event.get("result"), dict):
                        raise ValueError("Missing response in the run journal; refusing unsafe resume.")
                    self.records[row_id] = event["result"]
                    if event["event"] == "row_completed":
                        self.finish_reasons[row_id] = finish_reason(event.get("telemetry"))
                    self.committed.add(row_id)
                    self.metrics.complete(row_id, event["result"], event.get("telemetry"))
                    self.active.discard(row_id)
                elif event["event"] == "row_indeterminate":
                    self.active.add(row_id)
                    self.metrics.indeterminate(row_id)
                elif event["event"] == "row_deferred":
                    self.active.discard(row_id)
                    self.records.pop(row_id, None)
                    self.metrics.defer(row_id)
                elif event["event"] == "generation_attempt_completed":
                    self.metrics.record_telemetry(event.get("telemetry") or {})
        # Legacy journals have no digest. At minimum, never lose a response
        # or a measured request that the published manifest already recorded.
        snapshot = self.snapshot()
        if (self._event_count < (expected or 1)
                or snapshot["completed"] < self.manifest.get("completed", 0)
                or snapshot["usage_coverage"]["requests"] < self.manifest.get("usage_coverage", {}).get("requests", 0)):
            raise ValueError("Saved run journal is incomplete. Restore events.jsonl before resuming.")
        if repair_tail and (truncated or unterminated):
            with path.open("r+b") as writer:
                writer.seek(offset)
                if truncated:
                    writer.truncate()
                else:
                    writer.write(b"\n")
                writer.flush()
                os.fsync(writer.fileno())

    @property
    def pending_row_ids(self):
        return [key for key in self.row_ids if self.records.get(key, {}).get("evaluation_status") not in SUCCESS_STATUSES]

    def snapshot(self):
        return self.metrics.snapshot()

    def event(self, event, **details):
        if self.control is not None and event == "generation_attempt_started":
            self._pause_boundary(details["row_id"])
        _safe_artifacts(self.directory)
        if event == "generation_attempt_completed":
            self.metrics.record_telemetry(details.get("telemetry") or {})
        snapshot = self.snapshot()
        payload = {"event": event, "timestamp": _now(), "run_id": self.run_id, "kind": self.kind,
                   "snapshot": snapshot, **_public(details)}
        line = (_dump(payload) + "\n").encode("utf-8")
        with (self.directory / "events.jsonl").open("ab") as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())
        self._track_event(line)
        self.manifest.update(journal_event_count=self._event_count, journal_sha256=self._event_digest.hexdigest())
        if event in ("row_completed", "row_failed"):
            self.committed.add(details["row_id"])
        self.manifest.update(snapshot)
        self.manifest["updated_at"] = payload["timestamp"]
        _atomic_json(self.directory / "run.json", self.manifest)
        if self.control is not None:
            self.control.observe(payload)
        if self.callback is not None:
            try:
                self.callback({**self.manifest, **payload})
            except Exception as error:
                self.manifest["callback_error_type"] = type(error).__name__
                _atomic_json(self.directory / "run.json", self.manifest)
        if self.control is not None:
            if event == "generation_attempt_completed" and details.get("request_error"):
                self.fail_row(details["row_id"], {"evaluation_status": "api_error", "is_correct": None,
                              "distorted_question": "", "generation_error": details.get("validation_error"),
                              "request_error": True})
            if event == "row_failed":
                from chameleon.operations import PauseRequested
                raise PauseRequested("provider_error" if details.get("result", {}).get("request_error") or self.kind == "evaluation" else "incomplete_generation")
            if event in ("row_completed", "row_failed"):
                self.control.checkpoint()

    def start_row(self, row_id, **details):
        if self.control is not None:
            self.control.checkpoint()
        self.active.add(row_id)
        self.committed.discard(row_id)
        self.metrics.start(row_id)
        self.event("row_started", row_id=row_id, **details)
        self._pause_boundary(row_id)

    def _pause_boundary(self, row_id):
        if self.control is None:
            return
        from chameleon.operations import PauseRequested
        try:
            self.control.checkpoint()
        except PauseRequested:
            self.active.discard(row_id)
            self.records.pop(row_id, None)
            self.metrics.defer(row_id)
            self.event("row_deferred", row_id=row_id, reason="PausedBeforeSubmission")
            raise

    def complete_row(self, row_id, result, telemetry=None):
        self._commit_row(row_id, result, telemetry, "row_completed")

    def fail_row(self, row_id, result, telemetry=None):
        self._commit_row(row_id, result, telemetry, "row_failed")

    def _commit_row(self, row_id, result, telemetry, event):
        result, telemetry = _public(result), _public(telemetry)
        self.records[row_id] = result
        if event == "row_completed":
            self.finish_reasons[row_id] = finish_reason(telemetry)
        self.active.discard(row_id)
        self.metrics.complete(row_id, result, telemetry)
        self.event(event, row_id=row_id, result=result, telemetry=telemetry)

    def indeterminate(self, row_id):
        self.active.add(row_id)
        self.metrics.indeterminate(row_id)
        self.event("row_indeterminate", row_id=row_id, error_type="InterruptedBeforeCommit")

    def finish(self, status):
        self.manifest["status"] = status
        self.event("completed" if status == "complete" else status)

    def __exit__(self, kind, error, traceback):
        try:
            if kind is not None and self.manifest.get("status") == "running":
                from chameleon.operations import PauseRequested
                self.callback = None
                self.manifest["status"] = "paused" if issubclass(kind, PauseRequested) else "interrupted" if issubclass(kind, (KeyboardInterrupt, SystemExit)) else "failed"
                self.event(self.manifest["status"], error_type=kind.__name__)
        finally:
            self.lock.close()


def run_events(project, run_id, limit=1000):
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("Event limit must be a positive integer.")
    path = _existing_directory(project, run_id) / "events.jsonl"
    _safe_artifacts(path.parent)
    if not path.is_file():
        raise FileNotFoundError("No event journal exists for this run.")
    # Read only the requested tail, rather than scanning the entire run on each poll.
    with path.open("rb") as stream:
        stream.seek(0, 2)
        position, block = stream.tell(), b""
        while position and block.count(b"\n") <= limit:
            size = min(position, 65536)
            position -= size
            stream.seek(position)
            block = stream.read(size) + block
    events = []
    for line in block.splitlines()[-(limit + 1):]:
        try:
            events.append(json.loads(line))
        except (ValueError, UnicodeDecodeError):
            continue
    return events[-limit:]


def _existing_directory(project, run_id):
    for kind in ("evaluation", "generation"):
        directory = run_directory(project, run_id, kind=kind)
        if (directory / "run.json").is_file():
            return directory
    raise FileNotFoundError("No durable journal exists for this run.")


def run_status(project, run_id):
    directory = _existing_directory(project, run_id)
    _safe_artifacts(directory)
    manifest = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    events = run_events(project, run_id, limit=1)
    if events:
        manifest.update(events[-1].get("snapshot", {}))
    lock = _RunLock(directory / ".writer.lock")
    try:
        lock.acquire()
    except RunBusyError:
        active = True
    else:
        active = False
        lock.close()
    manifest["active_lock"] = active
    if manifest.get("status") == "running" and not active:
        manifest["status"] = "interrupted"
    manifest["can_resume"] = not active and (manifest.get("status") != "complete" or manifest.get("failed", 0) > 0)
    manifest.update({key: manifest.get("configuration", {}).get(key) for key in ("model", "provider", "base_url", "api_key_env")})
    manifest["run_directory"] = str(directory)
    return manifest


def list_runs(project):
    rows = []
    for kind in ("evaluation", "generation"):
        base = run_directory(project, "inventory", kind=kind).parent
        for path in base.glob("*/run.json"):
            try:
                rows.append(run_status(project, path.parent.name))
            except (OSError, ValueError):
                continue
    return sorted(rows, key=lambda item: item.get("created_at", ""), reverse=True)


def evaluate_rows(data, adapter, model, answer_policy, invoke, *, journal=None, progress_callback=None):
    """Shared per-response checkpoint loop for text and media adapters."""
    from chameleon.models.answers import ANSWER_PARSER_VERSION, parse_answer, answer_is_correct
    from chameleon.operations import PauseRequested
    from chameleon.models.providers import PROMPT_VERSION
    result = data.copy()
    records, current, interrupted, paused, pause_reason = {}, None, False, False, None
    # Track only the final, completed attempt. Keep the journal result schema
    # stable so older checkpoints can be resumed without rewriting their hashes.
    reasons = dict(journal.finish_reasons) if journal is not None else {}
    if journal is not None:
        records.update(journal.records)
    try:
        for position, row in result.iterrows():
            row_id = row_identity(row)
            if records.get(row_id, {}).get("evaluation_status") not in SUCCESS_STATUSES:
                record = {"target_model_name": model, "target_model_answer": "", "raw_model_answer": "", "is_correct": None,
                          "evaluation_status": "api_error", "evaluation_error": "", "answer_format_valid": None,
                          "answer_parse_status": "not_evaluated"}
                if journal is not None:
                    journal.start_row(row_id, question_id=str(row.question_id), miu=float(row.miu),
                                      distortion_id=str(row.distortion_id))
                current = row_id
                started = time.monotonic()
                try:
                    raw = invoke(row)
                    if not isinstance(raw, str):
                        raise TypeError("Target adapter must return a string.")
                    question_type = row.get("question_type", "multiple_choice")
                    parsed = parse_answer(raw, json.loads(row.options_json), question_type, policy=answer_policy)
                    record.update(raw_model_answer=raw, target_model_answer=parsed.value,
                                  is_correct=answer_is_correct(parsed, str(row.answer), question_type),
                                  evaluation_status="completed" if parsed.valid else "invalid_answer",
                                  answer_format_valid=parsed.format_compliant, answer_parse_status=parsed.status)
                except Exception as error:
                    record["evaluation_error"] = type(error).__name__
                telemetry = call_telemetry(adapter)
                if record["evaluation_status"] in SUCCESS_STATUSES:
                    reasons[row_id] = finish_reason(telemetry)
                telemetry.setdefault("latency_seconds", time.monotonic() - started)
                if journal is not None and journal.estimate is not None:
                    from chameleon.models.pricing import estimate_measured_usage
                    try:
                        estimated = estimate_measured_usage(journal.estimate, telemetry)
                        if estimated is not None:
                            telemetry["cost_estimate"] = estimated
                    except Exception as error:
                        telemetry["cost_error_type"] = type(error).__name__
                records[row_id] = record
                if journal is not None:
                    commit = journal.complete_row if record["evaluation_status"] in SUCCESS_STATUSES else journal.fail_row
                    commit(row_id, record, telemetry)
                current = None
                paused = journal is not None and record["evaluation_status"] not in SUCCESS_STATUSES
            if progress_callback is not None:
                try:
                    progress_callback(position + 1, len(result))
                except Exception as error:
                    if journal is not None:
                        journal.event("callback_failed", error_type=type(error).__name__)
            if paused:
                break
    except PauseRequested as error:
        if journal is None:
            raise
        # A pause boundary never aborts an in-flight request. Row completion is
        # already durable; an unstarted next row must not become indeterminate.
        current = None
        records = dict(journal.records)
        paused, pause_reason = True, error.reason
    except (KeyboardInterrupt, SystemExit):
        if journal is None:
            raise
        journal.callback = None
        if current is not None and current not in journal.committed:
            records.pop(current, None)
            journal.indeterminate(current)
        elif current is not None:
            current = None
        interrupted = True
    complete, saved_reasons = [], []
    for _, row in result.iterrows():
        key = row_identity(row)
        saved_reasons.append(reasons.get(key, "") if key in records else "")
        complete.append(records.get(key, {"target_model_name": model, "target_model_answer": "", "raw_model_answer": "",
                                         "is_correct": None, "evaluation_status": "indeterminate" if key == current else "not_started",
                                         "evaluation_error": "InterruptedBeforeCommit" if key == current else "",
                                         "answer_format_valid": None, "answer_parse_status": "not_evaluated"}))
    for field in complete[0]:
        result[field] = [record.get(field) for record in complete]
    result["finish_reason"] = saved_reasons
    result["is_correct"] = pd.array(result.is_correct, dtype="boolean")
    result["answer_format_valid"] = pd.array(result.answer_format_valid, dtype="boolean")
    metadata = dict(adapter.metadata)
    result["answer_policy"], result["answer_parser_version"] = answer_policy, ANSWER_PARSER_VERSION
    result["prompt_version"] = metadata.get("prompt_version", PROMPT_VERSION)
    result["evaluated_at"], result["response_source"] = _now(), "target_evaluation"
    result["adapter"], result["target_provider"] = metadata.get("adapter", "unknown"), metadata.get("provider", "unknown")
    result["routed_model"] = metadata.get("routed_model", model)
    result["generation_settings"] = metadata.get("generation_settings", "Independent requests")
    result.attrs["run_metadata"] = {**metadata, "answer_policy": answer_policy, "answer_parser_version": ANSWER_PARSER_VERSION}
    result.attrs["interrupted"] = interrupted
    result.attrs["paused"] = pause_reason is not None
    result.attrs["pause_reason"] = pause_reason
    return result


def checkpoint_adapter(journal):
    """No connection or credential lookup is needed to reopen a complete run."""
    class SavedAdapter:
        metadata = journal.manifest.get("adapter_metadata", {})
        def close(self):
            pass
        def validate_assets(self, assets):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.close()
    return SavedAdapter()
