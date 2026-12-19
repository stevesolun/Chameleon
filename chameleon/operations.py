"""Nonblocking, restartable project operations with cooperative request boundaries.

Credentials and callables live only in a worker's memory. A server restart does
not restart inference: the user reconnects and explicitly continues saved work.
"""

from contextlib import contextmanager
import json
import hashlib
import os
import re
import stat
import threading
import time
from uuid import uuid4

from chameleon.runs import RunBusyError, RunInterrupted, _RunLock, _atomic_json, _dump, _now


ACTIVE = {"active", "pausing"}
MAX_MANIFEST_BYTES = 1024 * 1024
_local = threading.local()


class PauseRequested(KeyboardInterrupt):
    """Cooperative cancellation, never an exception message from a provider."""

    def __init__(self, reason="user_requested"):
        self.reason = reason
        super().__init__("Operation paused; committed work is saved.")


def current_control():
    return getattr(_local, "control", None)


@contextmanager
def project_mutation(project):
    """Exclude configuration/CSV edits and foreground runs during a worker.

Nested kernel calls on the owning thread are safe. OS locks also exclude CLI
processes and another application server that use the same Projects volume.
"""
    if not hasattr(project, "project_dir"):
        yield  # Third-party modules without filesystem projects own their locks.
        return
    identity = str(project.project_dir.resolve())
    held = getattr(_local, "mutations", set())
    control = current_control()
    if identity in held or (control is not None and control.project.project_dir.resolve() == project.project_dir.resolve()):
        yield
        return
    lock = _RunLock(_paths(project) / ".writer.lock")
    lock.acquire()
    _local.mutations = held | {identity}
    try:
        yield
    finally:
        _local.mutations = held
        lock.close()


def guarded_project_method(method):
    from functools import wraps
    @wraps(method)
    def guarded(self, project, *args, **kwargs):
        with project_mutation(project):
            return method(self, project, *args, **kwargs)
    return guarded


def _paths(project, operation_id=None):
    root = project.project_dir.resolve()
    base = project.results_dir / "operations"
    for path in (project.results_dir, base):
        if path.is_symlink():
            raise ValueError("Operation storage cannot use symbolic links.")
        try:
            path.resolve().relative_to(root)
        except ValueError:
            raise ValueError("Operation storage must remain inside the project.") from None
    base.mkdir(parents=True, exist_ok=True)
    if operation_id is None:
        return base
    if not isinstance(operation_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", operation_id):
        raise ValueError("Pass a saved operation ID, not a path.")
    directory = base / operation_id
    if directory.is_symlink() or directory.resolve().parent != base.resolve():
        raise ValueError("Operation storage cannot use symbolic links.")
    for name in ("operation.json", "events.jsonl"):
        path = directory / name
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if info.st_nlink != 1 or not stat.S_ISREG(info.st_mode):
            raise ValueError("Operation artifacts cannot use symbolic or hard links.")
    return directory


@contextmanager
def _state_lock(project, *, deadline=None):
    lock = _RunLock(_paths(project) / ".state.lock")
    # Standalone polls stay short. A blocking wait shares one deadline across
    # all reads, including the recheck under the writer lock during recovery.
    timeout = 2 if deadline is None else max(0, deadline - time.monotonic())
    lock.acquire_with_timeout(timeout)
    try:
        yield
    finally:
        lock.close()


def _read(project, operation_id):
    """Read while holding the state lock, including the link-count checks."""
    path = _paths(project, operation_id) / "operation.json"
    if not path.is_file():
        raise FileNotFoundError("No saved operation exists with that ID.")
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(descriptor, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > MAX_MANIFEST_BYTES:
                raise ValueError
            content = stream.read(MAX_MANIFEST_BYTES + 1)
        if len(content) > MAX_MANIFEST_BYTES:
            raise ValueError
        manifest = json.loads(content)
        if manifest.get("schema_version") != 1 or manifest.get("operation_id") != operation_id:
            raise ValueError
        if manifest.get("status") not in ACTIVE | {"paused", "needs_review", "completed", "failed"} or manifest.get("stage") not in {"generation", "evaluation"}:
            raise ValueError
        if not isinstance(manifest.get("configuration"), dict) or not isinstance(manifest.get("progress"), dict) or not isinstance(manifest.get("stage_runs"), dict):
            raise ValueError
        if not isinstance(manifest.get("pause_requested"), bool):
            raise ValueError
        if len(_dump(manifest).encode()) > MAX_MANIFEST_BYTES:
            raise ValueError
        from chameleon.core.experiment import normalize_connection
        normalized = normalize_connection(manifest["configuration"], generator=manifest["stage"] == "generation")
        if normalized != manifest["configuration"]:
            raise ValueError
        return manifest
    except (ValueError, TypeError, AttributeError, RecursionError):
        raise ValueError("The saved operation manifest is invalid.") from None


def _write(project, manifest, event, **updates):
    """Caller holds the state lock. Never accepts raw request/error payloads."""
    manifest.update(updates)
    manifest["updated_at"] = _now()
    directory = _paths(project, manifest["operation_id"])
    directory.mkdir(exist_ok=True)
    if len(_dump(manifest).encode()) > MAX_MANIFEST_BYTES:
        raise ValueError("The operation manifest exceeds its size limit.")
    _atomic_json(directory / "operation.json", manifest)
    payload = {key: manifest.get(key) for key in (
        "operation_id", "status", "stage", "run_id", "progress", "pause_reason", "error_type")}
    payload.update(event=event, timestamp=manifest["updated_at"])
    descriptor = os.open(directory / "events.jsonl", os.O_CREAT | os.O_APPEND | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Operation events must be ordinary, unlinked files.")
        stream.write(_dump(payload) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return manifest


def _latest_id(project):
    candidates = list(_paths(project).glob("*/operation.json"))
    if not candidates:
        return None
    # IDs begin with a UTC timestamp, so unfinished/recent operations are stable
    # across filesystem copies whose mtimes differ.
    return max(path.parent.name for path in candidates)


def operation_status(project, operation_id=None, *, lock_deadline=None):
    operation_id = operation_id or _latest_id(project)
    if operation_id is None:
        return None
    # Atomic replacement can unlink the old inode between open and fstat.
    # Read under the same lock as publication so a legitimate snapshot always
    # has exactly one link, and its matching event is already durable.
    with _state_lock(project, deadline=lock_deadline):
        manifest = _read(project, operation_id)
        directory = _paths(project) / operation_id
    lock = _RunLock(_paths(project) / ".writer.lock")
    try:
        lock.acquire()
    except RunBusyError:
        locked = True
        active = manifest["status"] in ACTIVE
    else:
        locked = False
        active = False
        try:
            if manifest["status"] in ACTIVE:
                with _state_lock(project, deadline=lock_deadline):
                    manifest = _read(project, operation_id)
                    if manifest["status"] in ACTIVE:
                        progress, recovered = manifest["progress"], "paused"
                        error_type = manifest.get("error_type")
                        if manifest.get("run_id"):
                            try:
                                from chameleon.runs import run_status
                                saved = run_status(project, manifest["run_id"])
                                progress = {key: saved[key] for key in progress if key in saved}
                                if saved["status"] == "complete":
                                    recovered = "needs_review" if manifest["stage"] == "generation" else "completed"
                            except (OSError, ValueError) as error:
                                # Keep the operation inspectable without claiming
                                # a missing/corrupt run is safely resumable.
                                error_type = type(error).__name__
                        _write(project, manifest, "worker_disconnected", status=recovered,
                               pause_reason="worker_disconnected" if recovered == "paused" else None,
                               pause_requested=False, progress=progress, error_type=error_type)
        finally:
            lock.close()
    return {**manifest, "active_worker": active, "active_lock": locked,
            "can_continue": not active and manifest["status"] in {"paused", "failed", "needs_review"},
            "operation_directory": str(directory)}


def list_operations(project):
    return [operation_status(project, path.parent.name)
            for path in sorted(_paths(project).glob("*/operation.json"), reverse=True)]


def operation_events(project, operation_id, limit=100):
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("Event limit must be a positive integer.")
    with _state_lock(project):
        path = _paths(project, operation_id) / "events.jsonl"
    if not path.is_file():
        return []
    # Tail reading keeps a polling dashboard independent of the total run size.
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Operation events must be ordinary, unlinked files.")
        stream.seek(0, 2)
        position, block = stream.tell(), b""
        while position and block.count(b"\n") <= limit:
            size = min(position, 65536)
            position -= size
            stream.seek(position)
            block = stream.read(size) + block
    result = []
    for line in block.splitlines()[-limit:]:
        try:
            result.append(json.loads(line))
        except (ValueError, UnicodeDecodeError):
            continue
    return result


def request_pause(project, operation_id=None):
    operation_id = operation_id or _latest_id(project)
    if operation_id is None:
        raise FileNotFoundError("No operation is available to pause.")
    with _state_lock(project):
        manifest = _read(project, operation_id)
        if manifest["status"] in ACTIVE:
            _write(project, manifest, "pause_requested", status="pausing", pause_requested=True,
                   pause_reason="user_requested")
    return operation_status(project, operation_id)


class _Control:
    def __init__(self, project, operation_id):
        self.project, self.operation_id = project, operation_id

    def checkpoint(self):
        with _state_lock(self.project):
            if _read(self.project, self.operation_id).get("pause_requested"):
                raise PauseRequested()

    @property
    def cost_estimate(self):
        """Return a detached copy of the accepted quote for generation journals."""
        with _state_lock(self.project):
            return _read(self.project, self.operation_id).get("cost_estimate")

    def observe(self, event):
        with _state_lock(self.project):
            manifest = _read(self.project, self.operation_id)
            runs = dict(manifest.get("stage_runs", {}))
            run_id = event.get("run_id")
            if run_id:
                runs[manifest["stage"]] = run_id
            error_type = manifest.get("error_type")
            if event["event"] == "row_failed":
                error_type = event.get("result", {}).get("evaluation_error") or event.get("result", {}).get("generation_error")
            elif event.get("request_error"):
                error_type = event.get("validation_error")
            if error_type is not None and (not isinstance(error_type, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]{0,127}", error_type)):
                error_type = "ProviderError"
            _write(self.project, manifest, event["event"], run_id=run_id,
                   stage_runs=runs, progress=event.get("snapshot", {}), error_type=error_type)


def _connection(kernel, project, stage, kwargs, previous=None):
    from chameleon.core.experiment import normalize_connection
    saved = previous or kernel.get_settings(project)["generator" if stage == "generation" else "target"]
    requested = {key: kwargs[key] for key in ("model", "provider", "base_url") if key in kwargs and kwargs[key] is not None}
    connection = normalize_connection(requested, saved, generator=stage == "generation")
    if previous and connection != previous:
        raise ValueError("Continue requires the saved model and destination. Start a new operation to change them.")
    return connection


def _runtime_kwargs(kwargs):
    allowed = {"model", "provider", "base_url", "api_key", "answer_fn", "cost_estimate", "event_callback",
               "progress_callback", "resume_run_id", "require_review"}
    if set(kwargs) - allowed:
        raise ValueError("Unsupported operation arguments: " + ", ".join(sorted(set(kwargs) - allowed)))
    if kwargs.get("require_review", True) is not True:
        raise ValueError("Background operations require semantic review before evaluation.")
    return dict(kwargs)


def _design_fingerprint(kernel, project):
    settings = kernel.get_settings(project)
    design = {key: settings[key] for key in ("modality", "levels", "variants", "axis", "transform", "seed", "parameters", "transport", "scoring")}
    digest = hashlib.sha256(_dump(design).encode())
    for path in sorted(project.original_data_dir.rglob("*")):
        if path.is_symlink():
            raise ValueError("Original project data cannot use symbolic links.")
        if path.is_file() and path.name != ".gitkeep":
            digest.update(str(path.relative_to(project.original_data_dir)).encode())
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
    return digest.hexdigest()


def start_operation(kernel, project, stage="generation", **runtime_kwargs):
    return _begin(kernel, project, None, stage, _runtime_kwargs(runtime_kwargs))


def continue_operation(kernel, project, operation_id, stage=None, **runtime_kwargs):
    return _begin(kernel, project, operation_id, stage, _runtime_kwargs(runtime_kwargs))


def validate_continuation(kernel, project, operation_id, stage=None, **runtime_kwargs):
    """Check a continuation before any optional paid connection diagnostics.

Starting the worker repeats these checks under its exclusive project lock.
This read-only preflight does not unlock credentials or call a provider.
"""
    kwargs = _runtime_kwargs(runtime_kwargs)
    with project_mutation(project):
        with _state_lock(project):
            previous = _read(project, operation_id)
        stage = stage or ("evaluation" if previous["status"] == "needs_review" else previous["stage"])
        advancing = previous["status"] == "needs_review" and stage == "evaluation"
        if stage not in {"generation", "evaluation"} or previous["status"] == "completed" or (stage != previous["stage"] and not advancing):
            raise ValueError("This operation cannot continue in the requested stage.")
        connection = _connection(kernel, project, stage, kwargs, None if advancing else previous["configuration"])
        if previous.get("design_fingerprint") != _design_fingerprint(kernel, project):
            raise ValueError("Cannot continue: original data or benchmark design changed. Restore the saved design or start a new operation.")
        quote = previous.get("cost_estimate")
        if kwargs.get("cost_estimate") is not None and quote is not None and kwargs["cost_estimate"] != quote:
            raise ValueError("Continue preserves the accepted cost estimate. Start a new operation to change it.")
        if quote is not None:
            from chameleon.models.pricing import validate_estimate
            validate_estimate(project, quote, connection_overrides={"generator" if stage == "generation" else "target": {
                key: connection[key] for key in ("model", "provider", "base_url")}})
        if stage == "evaluation":
            from chameleon.core.experiment import validate_review_bindings
            frame = kernel.validate_variants(project, kernel.load_variants(project))
            frame = validate_review_bindings(frame, strict=True)
            if not frame.semantic_review.isin(["baseline", "approved"]).all():
                raise ValueError("Approve every variant through semantic review before continuing evaluation.")
            if not advancing and previous.get("run_id"):
                from chameleon.runs import RunJournal, evaluation_configuration, run_directory
                configuration = evaluation_configuration(project, connection["model"], connection["provider"], connection["base_url"],
                                                         kernel.get_settings(project)["scoring"]["answer_policy"], True)
                candidate = RunJournal(run_directory(project, previous["run_id"]), inputs=frame, configuration=configuration, resume=True)
                # Verify the saved answers and inputs before any paid probe.
                # The worker repeats this under its own lock and repairs only
                # an incomplete tail beyond the last published checkpoint.
                candidate._load_checkpoint()
        return {**previous, "next_stage": stage, "next_configuration": connection}


def _begin(kernel, project, operation_id, stage, kwargs):
    writer = _RunLock(_paths(project) / ".writer.lock")
    writer.acquire()
    try:
        with _state_lock(project):
            previous = _read(project, operation_id) if operation_id else None
            stage = stage or ("evaluation" if previous and previous["status"] == "needs_review" else previous["stage"] if previous else "generation")
            if stage not in {"generation", "evaluation"}:
                raise ValueError("Choose generation or evaluation for the operation stage.")
            advancing = previous and previous["status"] == "needs_review" and stage == "evaluation"
            if previous and (previous["status"] == "completed" or (stage != previous["stage"] and not advancing)):
                raise ValueError("This operation cannot continue in the requested stage.")
            connection = _connection(kernel, project, stage, kwargs,
                                     previous["configuration"] if previous and not advancing else None)
            design_fingerprint = _design_fingerprint(kernel, project)
            if previous and previous.get("design_fingerprint") != design_fingerprint:
                raise ValueError("Cannot continue: original data or benchmark design changed. Restore the saved design or start a new operation.")
            quote = kwargs.get("cost_estimate")
            if previous and previous.get("cost_estimate") is not None:
                if quote is not None and quote != previous["cost_estimate"]:
                    raise ValueError("Continue preserves the accepted cost estimate. Start a new operation to change it.")
                quote = previous["cost_estimate"]
            if quote is not None:
                from chameleon.models.pricing import validate_estimate
                from chameleon.storage import _safe_state
                if not isinstance(quote, dict):
                    raise ValueError("Provide a Chameleon cost estimate object.")
                # Reject credential-shaped fields before writing any quote. The
                # pricing validator also binds both destinations and all counts.
                _safe_state({key: value for key, value in quote.items() if key != "target" and key != "generator"})
                for role in ("target", "generator"):
                    entry = quote.get(role, {})
                    _safe_state({key: value for key, value in entry.items() if key != "pricing"})
                    _safe_state({key: value for key, value in entry.get("pricing", {}).items() if key != "source_url"})
                role = "generator" if stage == "generation" else "target"
                quote = validate_estimate(project, quote, connection_overrides={role: {
                    key: connection[key] for key in ("model", "provider", "base_url")}})
                if previous and previous.get("cost_estimate") is not None:
                    quote = previous["cost_estimate"]
            if stage == "evaluation":
                # Validate the review gate synchronously, before a worker or SDK
                # adapter is created, so Continue errors remain actionable.
                from chameleon.core.experiment import validate_review_bindings
                frame = kernel.validate_variants(project, kernel.load_variants(project))
                reviewed = validate_review_bindings(frame, strict=True)
                if not reviewed.semantic_review.isin(["baseline", "approved"]).all():
                    raise ValueError("Approve every variant through semantic review before continuing evaluation.")
            if previous:
                manifest = previous
                if stage == "evaluation" and not advancing and previous.get("run_id"):
                    if kwargs.get("resume_run_id") not in (None, previous["run_id"]):
                        raise ValueError("Continue must use the saved evaluation run.")
                    kwargs["resume_run_id"] = previous["run_id"]
                elif advancing:
                    kwargs.pop("resume_run_id", None)
            else:
                from datetime import datetime, timezone
                operation_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
                manifest = {"schema_version": 1, "operation_id": operation_id, "created_at": _now(),
                            "stage_runs": {}, "progress": {}, "run_id": kwargs.get("resume_run_id")}
            for key in ("model", "provider", "base_url"):
                kwargs[key] = connection[key]
            if stage == "evaluation":
                kwargs["require_review"] = True
                if quote is not None:
                    kwargs["cost_estimate"] = quote
            else:
                kwargs.pop("require_review", None)
                kwargs.pop("cost_estimate", None)
                kwargs.pop("resume_run_id", None)
            _write(project, manifest, "continued" if previous else "launched", status="active", stage=stage,
                   configuration=connection, pause_requested=False, pause_reason=None, error_type=None,
                   design_fingerprint=design_fingerprint,
                   cost_estimate=quote, request_plan=quote.get("request_plan") if quote else None,
                   run_id=None if advancing else manifest.get("run_id"))
        worker = threading.Thread(target=_work, args=(kernel, project, operation_id, stage, kwargs, writer),
                                  name="chameleon-" + operation_id, daemon=True)
        worker.start()
    except BaseException:
        writer.close()
        raise
    # Once started, only the worker may release its lock. A transient read
    # error in the caller must not allow another worker to start concurrently.
    return operation_status(project, operation_id)


def _work(kernel, project, operation_id, stage, kwargs, writer):
    _local.control = _Control(project, operation_id)
    try:
        _local.control.checkpoint()
        result = (kernel.generate_variants if stage == "generation" else kernel.evaluate)(project, **kwargs)
        if stage == "generation":
            status = "needs_review" if result.get("status") == "complete" else "paused"
            reason = None if status == "needs_review" else "incomplete_generation"
        else:
            score = json.loads(result["score"].read_text(encoding="utf-8"))
            complete = score.get("execution", {}).get("status") == "complete"
            status, reason = ("completed", None) if complete else ("paused", score.get("execution", {}).get("pause_reason") or "provider_error")
        with _state_lock(project):
            manifest = _read(project, operation_id)
            _write(project, manifest, status, status=status, pause_requested=False, pause_reason=reason)
    except (PauseRequested, RunInterrupted) as error:
        with _state_lock(project):
            manifest = _read(project, operation_id)
            _write(project, manifest, "paused", status="paused", pause_requested=False,
                   pause_reason=getattr(error, "reason", "interrupted"))
    except BaseException as error:
        with _state_lock(project):
            manifest = _read(project, operation_id)
            _write(project, manifest, "failed", status="failed", pause_requested=False,
                   error_type=type(error).__name__, pause_reason=None)
    finally:
        _local.control = None
        kwargs.clear()  # Release references to session-only credentials/callables.
        writer.close()


def wait_operation(project, operation_id, timeout=None):
    """CLI convenience; dashboards should poll operation_status instead."""
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        status = operation_status(project, operation_id, lock_deadline=deadline)
        if not status["active_lock"]:
            return status
        delay = .05
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return status
            delay = min(delay, remaining)
        time.sleep(delay)
