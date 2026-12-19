"""Structured authoring, launch previews, and durable operation controls."""

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import pandas as pd

from chameleon.cli.onboarding import project_api_key, project_command
from chameleon.cli.reporting import _safe, render_estimate, render_progress, render_report
from chameleon.cli.validators import ValidationError, get_yes_no
from chameleon.kernel import BenchmarkKernel


def apply_local_preset(provider, base_url, preset):
    """Presets select existing servers; they never download or start a model."""
    if preset is None:
        return provider, base_url
    from chameleon.preflight import LOCAL_SERVER_PRESETS
    if preset not in LOCAL_SERVER_PRESETS:
        raise ValueError("Choose a supported local server preset.")
    if provider not in (None, "openai-compatible"):
        raise ValueError("--local-server requires --provider openai-compatible or an omitted provider.")
    endpoint = base_url or LOCAL_SERVER_PRESETS[preset]["base_url"]
    if not endpoint:
        raise ValueError("Supply --base-url for the custom local server.")
    return "openai-compatible", endpoint


def _load_authoring_files(paths):
    from chameleon.core.datasets import load_original_files
    paths = [Path(path).expanduser() for path in paths]
    data = load_original_files(paths)
    if "asset_path" in data:
        roots = [path.resolve().parent for path in paths for _ in range(len(load_original_files([path])))]
        data["asset_path"] = [str((root / str(value)).resolve()) if pd.notna(value) and str(value).strip() else ""
                              for value, root in zip(data.asset_path, roots)]
    return data


def _authored_question(args):
    kind = args.question_type or "multiple_choice"
    question, answer, options = args.question, args.answer, args.options
    if question is None:
        if args.json:
            raise ValueError("Supply --question and --answer with --add --json; JSON mode never prompts.")
        question = input("Question text: ").strip()
        kind = input("Question type [multiple_choice/reference_answer; default multiple_choice]: ").strip() or kind
        if kind == "multiple_choice":
            options = input('Answer choices as JSON, e.g. {"A":"Yes","B":"No"}: ').strip()
        answer = input("Correct choice label or reference answer: ").strip()
    if answer is None:
        raise ValueError("Provide --answer with the exact correct choice label or reference answer.")
    if kind not in {"multiple_choice", "reference_answer"}:
        raise ValueError("Choose multiple_choice or reference_answer.")
    if options is None:
        options = {} if kind == "reference_answer" else None
    elif isinstance(options, str):
        try:
            options = json.loads(options)
        except ValueError as exc:
            raise ValueError("--options must be a JSON object of choice labels and text.") from exc
    if kind == "multiple_choice" and not isinstance(options, dict):
        raise ValueError("Provide --options as a JSON object for a multiple-choice question.")
    record = {"question_id": args.question_id or "", "question": question, "question_type": kind,
              "answer_options": options, "correct_answer": answer, "subject": args.subject or "General"}
    if args.asset_path:
        record["asset_path"] = str(Path(args.asset_path).expanduser().resolve())
    if args.invariants:
        record["invariants"] = args.invariants
    return record


def _write_document(path, document):
    """Atomically replace an explicitly selected authoring/export file."""
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(document, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def cmd_questions(args):
    """Author a structured input document before creating an experiment."""
    try:
        from chameleon.core.datasets import load_project_questions, normalize_original_data, questions_document
        if args.project and (args.add or args.add_file or args.file):
            raise ValueError("Existing project questions are immutable here. Export them, edit the input document, and create a new project so old results remain auditable.")
        if args.project:
            kernel = BenchmarkKernel(args.projects_dir)
            project = kernel.load_project(args.project)
            data = load_project_questions(project)
            if "asset_path" in data and project.config.modality != "text":
                from chameleon.media.assets import project_asset
                data["asset_path"] = [str(project_asset(project, row.asset_path, row.get("asset_sha256"))) for _, row in data.iterrows()]
        else:
            files = ([args.file] if args.file else []) + (args.add_file or [])
            data = _load_authoring_files(files) if files else pd.DataFrame()
            if args.add:
                data = pd.concat([data, pd.DataFrame([_authored_question(args)])], ignore_index=True)
            if data.empty:
                raise ValueError("Choose --project, --file, --add-file, or --add to author a question.")
            data = normalize_original_data(data)
        document = questions_document(data)
        destination = args.export or (args.file if args.add or args.add_file else None)
        if args.project and destination:
            try:
                Path(destination).expanduser().resolve().relative_to(project.project_dir.resolve())
            except ValueError:
                pass
            else:
                raise ValueError("Export questions outside the existing project to preserve its original inputs and audit history.")
        if (args.add or args.add_file) and destination is None and not args.json:
            raise ValueError("Choose --export questions.json to save the authored questions, or --json to write the document to stdout.")
        if destination:
            _write_document(destination, document)
        if args.json:
            print(json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            if destination:
                print(f"Saved {len(data):,} questions to {Path(destination).expanduser()}")
            for row in document["questions"]:
                print(_safe(f"\n{row['question_id']} | {row['question_type']} | {row.get('subject', 'General')}"))
                print(_safe(row.get("question_text", row.get("question", ""))))
                for label, text in row.get("answer_options", {}).items():
                    print(_safe(f"  {label}: {text}"))
                print(_safe("Correct answer: " + str(row["correct_answer"])))
                if row.get("asset_path"):
                    print(_safe("Asset: " + row["asset_path"]))
            print("\nUse this JSON document with init --data. Authoring does not call a model.")
        return 0
    except (EOFError, KeyboardInterrupt):
        print("\nQuestion authoring cancelled; no changes saved.", file=sys.stderr)
        return 130
    except (OSError, ValueError, TypeError, NotImplementedError) as exc:
        print(f"Could not read or save questions. {exc}", file=sys.stderr)
        return 1


def render_plan(plan):
    lines = [f"FINAL LAUNCH PLAN: {_safe(plan.get('project', ''))}",
             json.dumps(plan.get("settings", {}), indent=2, ensure_ascii=False, allow_nan=False),
             f"\nQuestions: {plan.get('question_count', 0)}; shown: {plan.get('questions_shown', 0)}",
             json.dumps(plan.get("request_plan", {}), indent=2, ensure_ascii=False, allow_nan=False)]
    for row in plan.get("questions", []):
        lines.append(_safe(f"  {row.get('question_id', '')} [{row.get('question_type', '')}] {row.get('question_text', row.get('question', ''))}"))
        for label, choice in row.get("answer_options", {}).items():
            lines.append(_safe(f"    {label}: {choice}"))
        lines.append(_safe("    Correct answer: " + str(row.get("correct_answer", ""))))
        if row.get("asset_path"):
            lines.append(_safe("    Asset: " + str(row["asset_path"])))
    if plan.get("cost_estimate"):
        lines.extend(["", render_estimate(plan["cost_estimate"])])
    lines.extend(_safe("Warning: " + str(warning)) for warning in plan.get("warnings", []))
    lines.extend(["", _safe(plan.get("reference_answer_matching", "")), _safe(plan.get("review_policy", "")),
                  "Model access has not been tested by this dry run. Launch performs separate diagnostic requests before generation."])
    return "\n".join(lines)


def cmd_plan(args):
    try:
        from chameleon.preflight import build_plan
        from chameleon.cli.parity import estimate_arguments
        project = BenchmarkKernel(args.projects_dir).load_project(args.project)
        assumptions, rates = estimate_arguments(args)
        plan = build_plan(project, refresh_prices=args.refresh_prices,
                          token_assumptions=assumptions, manual_rates=rates,
                          question_limit=None if args.all_questions else args.questions)
        print(json.dumps(plan, indent=2, ensure_ascii=False, allow_nan=False) if args.json else render_plan(plan))
        return 0
    except (OSError, ValueError, TypeError, ImportError) as exc:
        print(f"Could not prepare launch plan. {exc}", file=sys.stderr)
        return 1


def _sample(project, settings):
    if settings["modality"] == "text":
        return None
    from chameleon.core.datasets import load_project_questions
    from chameleon.media.assets import project_asset
    row = load_project_questions(project).iloc[0]
    asset = project_asset(project, row.asset_path, row.get("asset_sha256"))
    return {"question": row.question, "choices": json.loads(row.answer_options),
            "assets": [{"path": str(asset), "sha256": row.get("asset_sha256")}],
            "question_type": row.get("question_type", "multiple_choice")}


def probe_role(project, settings, role, *, vault=False, connection=None, api_key_env=None):
    from chameleon.preflight import check_connection, save_connection_receipt
    connection = dict(connection or settings[role])
    if api_key_env is not None:
        connection["api_key_env"] = api_key_env
    key = project_api_key(project.project_dir, connection.get("api_key_env"),
                          provider=connection["provider"], base_url=connection.get("base_url"), vault=vault)
    sample = _sample(project, settings) if role == "target" else None
    receipt = check_connection(connection, api_key=key,
                               modality=settings["modality"] if role == "target" else "text",
                               sample=sample, transport=settings.get("transport"))
    save_connection_receipt(project, receipt, role=role)
    return receipt, key


def print_probe(role, receipt):
    print(_safe(f"Connection verified: {role.title()} — {receipt.get('provider')} / {receipt.get('model')}"))
    print(_safe("  Diagnostic request: " + str(receipt.get("request_message", ""))))
    print(_safe("  Actual response: " + str(receipt.get("response", ""))))
    print(_safe(f"  Latency: {receipt.get('latency_seconds', 'unavailable')} seconds; usage: {receipt.get('usage_source', 'unavailable')}"))


def _review_ready(kernel, project):
    from chameleon.core.experiment import validate_review_bindings
    rows = kernel.validate_variants(project, kernel.load_variants(project))
    rows = validate_review_bindings(rows, strict=True)
    if not rows.semantic_review.isin(["approved", "baseline"]).all():
        raise ValueError("Review and approve every variant before continuing to evaluation. Use review -p NAME.")


def _wait_operation(project, operation_id, *, quiet=False):
    from chameleon.operations import operation_status, request_pause
    last = None
    pausing = False
    while True:
        try:
            state = operation_status(project, operation_id)
            signature = json.dumps({key: state.get(key) for key in ("status", "stage", "run_id", "progress")}, sort_keys=True)
            if signature != last and not quiet:
                print(_safe(f"Operation {operation_id}: {state['status']} ({state['stage']})"), flush=True)
                if state.get("progress"):
                    print(render_progress({"kind": state["stage"], "run_id": state.get("run_id"), "progress": state["progress"]}), flush=True)
                last = signature
            if state["status"] not in {"active", "pausing", "starting", "running"} and not state.get("active_lock", False):
                return state
            time.sleep(.2)
        except KeyboardInterrupt:
            if pausing:
                if not quiet:
                    print("Waiting for the current request to settle and save its checkpoint. Pause is already requested.", file=sys.stderr)
            else:
                request_pause(project, operation_id)
                pausing = True
                if not quiet:
                    print("Pause requested. Waiting for the current request to settle and save its checkpoint...", file=sys.stderr)


def _print_operation_result(kernel, project, payload, quiet):
    state = payload["operation"]
    continuation = project_command("continue", project.config.project_name, project.project_dir.parent) + f" --operation {state['operation_id']} --yes"
    payload["continue_command"] = continuation if state["status"] in {"paused", "needs_review", "failed"} else None
    if state["status"] == "completed" and state["stage"] == "evaluation":
        directory = kernel.latest_report(project, run=state.get("run_id"))
        payload["report"] = json.loads(render_report(directory, json_output=True))
    if quiet:
        print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
    elif state["status"] == "needs_review":
        print("Generation finished. Review the variants before continuing to target evaluation:")
        print(_safe("  " + project_command("review", project.config.project_name, project.project_dir.parent)))
        print(_safe("  " + continuation))
    elif state["status"] == "paused":
        print(_safe(f"Paused at a saved checkpoint ({state.get('pause_reason') or 'requested'}). Continue with: {continuation}"))
    elif payload.get("report"):
        print(render_report(payload["report"]["run_directory"]))
    elif state["status"] == "failed":
        print(_safe(f"Operation failed ({state.get('error_type', 'unknown')}). Inspect runs and operations before continuing."), file=sys.stderr)
    return 0 if state["status"] in {"completed", "needs_review", "paused"} else 1


def cmd_launch(args):
    """Start a durable pipeline and stop at the explicit semantic-review gate."""
    return _run_operation(args, continuing=False)


def cmd_continue(args):
    return _run_operation(args, continuing=True)


def _run_operation(args, *, continuing):
    try:
        from chameleon.preflight import build_plan, validate_media_connection
        from chameleon.operations import start_operation, continue_operation, operation_status, validate_continuation
        kernel = BenchmarkKernel(args.projects_dir)
        project = kernel.load_project(args.project)
        if project.get_user_config().get("target_model", {}).get("mode", "direct") != "direct":
            raise ValueError("Durable launch/continue uses direct evaluation. Use the legacy workflow command for Batch projects.")
        quiet = args.json
        if quiet and not args.yes:
            raise ValueError("Use --yes with --json; JSON launch output never prompts.")
        settings = kernel.get_settings(project)
        validate_media_connection(settings["target"], settings["modality"], project=project)
        state = operation_status(project, args.operation) if continuing else None
        if not continuing:
            latest = operation_status(project)
            if latest and latest.get("active_lock"):
                raise ValueError("A project operation is already active. Inspect operations or pause it before launching another.")
        if continuing and state is None:
            raise ValueError("There is no saved operation to continue. Run launch first.")
        if state and not state.get("can_continue", state["status"] in {"paused", "failed", "needs_review"}):
            raise ValueError("This operation is active or completed and cannot continue. Inspect operations first.")
        stage = "evaluation" if state and state["status"] == "needs_review" else (state["stage"] if state else "generation")
        if state and state["status"] != "needs_review":
            role = "target" if stage == "evaluation" else "generator"
            prior = state.get("configuration", {})
            if any(settings[role].get(key) != prior.get(key) for key in ("provider", "model", "base_url", "api_key_env")):
                raise ValueError("Continue requires the saved model and destination. Restore the operation's connection settings or launch a new operation.")
        if state:
            connection = settings["target" if stage == "evaluation" else "generator"]
            validate_continuation(kernel, project, state["operation_id"], stage=stage,
                                  **{key: connection.get(key) for key in ("model", "provider", "base_url")})
        elif stage == "evaluation":
            _review_ready(kernel, project)
        plan = build_plan(project)
        if state and state.get("cost_estimate") is not None:
            plan["cost_estimate"] = state["cost_estimate"]
        elif getattr(args, "estimate_file", None):
            from chameleon.models.pricing import validate_estimate
            quote = json.loads(Path(args.estimate_file).read_text(encoding="utf-8"))
            plan["cost_estimate"] = validate_estimate(project, quote.get("cost_estimate", quote))
        if not quiet:
            print(render_plan(plan))
            print("Launch checks send small diagnostic requests outside the benchmark; hosted providers may charge for them.")
        if not args.yes and not get_yes_no("Continue with this plan?", default=False):
            return 0
        roles = ["target"] if stage == "evaluation" else (["target"] if settings["modality"] != "text" and settings["axis"] == "media" else ["generator", "target"])
        checks, keys = {}, {}
        for role in roles:
            with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
                checks[role], keys[role] = probe_role(project, settings, role, vault=args.vault)
            if not quiet:
                print_probe(role, checks[role])
        role = "target" if stage == "evaluation" else "generator"
        connection = settings[role]
        runtime = {"model": connection["model"], "provider": connection["provider"],
                   "base_url": connection.get("base_url"), "api_key": keys.get(role)}
        runtime["cost_estimate"] = None if state and state.get("cost_estimate") is not None else plan["cost_estimate"]
        with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
            if continuing:
                state = continue_operation(kernel, project, state["operation_id"], stage=stage, **runtime)
            else:
                state = start_operation(kernel, project, stage=stage, **runtime)
            state = _wait_operation(project, state["operation_id"], quiet=quiet)
        return _print_operation_result(kernel, project, {"plan": plan, "connection_checks": checks, "operation": state}, quiet)
    except (OSError, ValueError, TypeError, ImportError, NotImplementedError, ValidationError) as exc:
        print(f"Could not {'continue' if continuing else 'launch'} the pipeline. {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Cancelled before starting an operation.", file=sys.stderr)
        return 130
    except Exception:
        print("Pipeline startup failed. Inspect the saved operation and provider settings; raw provider diagnostics are not printed.", file=sys.stderr)
        return 1


def cmd_pause(args):
    try:
        from chameleon.operations import request_pause
        project = BenchmarkKernel(args.projects_dir).load_project(args.project)
        state = request_pause(project, args.operation)
        if args.json:
            print(json.dumps(state, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(_safe(f"Operation {state['operation_id']}: {state['status']}. Pause takes effect at the next saved request boundary."))
        return 0
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f"Could not pause operation. {exc}", file=sys.stderr)
        return 1


def cmd_operations(args):
    try:
        from chameleon.operations import list_operations, operation_status, operation_events
        project = BenchmarkKernel(args.projects_dir).load_project(args.project)
        if args.logs and not args.operation:
            raise ValueError("Use --operation ID with --logs.")
        payload = operation_status(project, args.operation) if args.operation else list_operations(project)
        if args.logs:
            payload = {"operation": payload, "events": operation_events(project, args.operation, limit=args.limit)}
        print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) if args.json else _safe(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)))
        return 0
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f"Could not inspect operations. {exc}", file=sys.stderr)
        return 1
