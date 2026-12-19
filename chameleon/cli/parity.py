"""CLI actions that use the same experiment kernel as the dashboard."""

import json
import sys
from pathlib import Path

import pandas as pd

from chameleon.cli.onboarding import direct_target_settings, generator_target_settings, project_api_key
from chameleon.cli.validators import ValidationError, validate_miu_values
from chameleon.kernel import BenchmarkKernel


def _project(args):
    kernel = BenchmarkKernel(args.projects_dir)
    return kernel, kernel.load_project(args.project)


def project_request_plan(project, settings):
    """Count the fixed source questions without making model requests."""
    from chameleon.core.datasets import load_project_questions
    from chameleon.core.design import benchmark_plan
    try:
        originals = load_project_questions(project)
    except (ValueError, TypeError, OSError):
        # Settings and status must remain usable while repairing imported data.
        return {"status": "unavailable", "reason": "Run validate to repair the project's original data before estimating requests."}
    return benchmark_plan(len(originals), settings["levels"], settings["variants"])


def parse_parameters(value):
    if value is None:
        return None
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("--parameters must be a JSON object.") from exc
    if not isinstance(parsed, dict):
        raise ValueError("--parameters must be a JSON object.")
    return parsed


def _connection_options(args, prefix, modality=None):
    result = {}
    for field in ("provider", "model", "base_url", "api_key_env"):
        value = getattr(args, f"{prefix}_{field}", None)
        if value is not None:
            result[field] = value
    preset = getattr(args, f"{prefix}_local_server", None)
    if preset is not None:
        from chameleon.cli.journeys import apply_local_preset
        result["provider"], result["base_url"] = apply_local_preset(result.get("provider"), result.get("base_url"), preset)
        if preset == "media":
            from chameleon.preflight import media_preset_model
            result["model"] = media_preset_model(modality, result.get("model"), result["base_url"])
    return result or None


def cmd_settings(args):
    try:
        from chameleon.core.design import mu_generation_config
        kernel, project = _project(args)
        updates = {
            "levels": validate_miu_values(args.miu, seed=args.mu_seed) if args.miu is not None else None,
            "mu_generation": mu_generation_config(args.miu, seed=args.mu_seed) if args.miu is not None else None,
            "variants": args.distortions_per_question,
            "axis": args.axis, "transform": args.transform, "seed": args.seed,
            "parameters": parse_parameters(args.parameters),
            "transport": parse_parameters(args.transport),
            "generator": _connection_options(args, "generator"),
            "target": _connection_options(args, "target", project.config.modality),
            "scoring": {key: value for key, flag in (("aggregation", "aggregation"), ("weighting", "mu_weighting"), ("answer_policy", "answer_format"))
                        if (value := getattr(args, flag, None)) is not None} or None,
        }
        if updates["target"]:
            from chameleon.core.experiment import normalize_connection
            from chameleon.preflight import validate_media_connection
            target = normalize_connection(updates["target"], kernel.get_settings(project)["target"])
            validate_media_connection(target, project.config.modality, project=project)
        if any(value is not None for value in updates.values()):
            kernel.configure(project, **updates, reset_variants=args.reset_variants)
            project = kernel.load_project(args.project)
        settings = kernel.get_settings(project)
        settings["plan"] = project_request_plan(project, settings)
        if args.json:
            print(json.dumps(settings, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(f"Experiment settings: {project.config.project_name}")
            print(json.dumps(settings, indent=2, ensure_ascii=False, allow_nan=False))
            print("Changes to the distortion design require --reset-variants if variants already exist. Saved reports remain available.")
        return 0
    except (ValueError, TypeError, OSError, NotImplementedError, ValidationError) as exc:
        print(f"Could not read or update settings. {exc}", file=sys.stderr)
        return 1


def cmd_review(args):
    try:
        kernel, project = _project(args)
        if args.import_file:
            frame = pd.read_csv(args.import_file, keep_default_na=False, dtype={key: str for key in (
                "question_id", "distortion_id", "answer", "raw_model_answer", "target_model_answer", "options_json", "question_type")})
            kernel.save_variants(project, frame)
            if not args.json:
                print("Imported variants. Changed content requires a new review; approval claims in the import are not trusted.")
        if args.approve or args.reject:
            if not args.reviewer or not args.reason:
                raise ValueError("Provide --reviewer and --reason to record a review decision.")
            if not (args.all or args.question_id or args.distortion_id):
                raise ValueError("Select --question-id, --distortion-id, or explicitly --all.")
            if args.all and (args.question_id or args.distortion_id):
                raise ValueError("Use --all or selected IDs, not both.")
            frame = kernel.review_variants(
                project, reviewer=args.reviewer, reason=args.reason, approved=bool(args.approve),
                question_ids=args.question_id, distortion_ids=args.distortion_id,
            )
            if not args.json:
                print("Review decisions saved and bound to the exact variant content.")
        else:
            frame = kernel.load_variants(project)
        if args.export:
            destination = Path(args.export).expanduser()
            destination.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(destination, index=False)
            if not args.json:
                print(f"Review CSV: {destination}")
        if args.json:
            print(frame.to_json(orient="records", force_ascii=False, indent=2))
        elif not args.export:
            from chameleon.cli.reporting import _safe
            columns = [name for name in ("question_id", "distortion_id", "miu", "question_mu", "media_mu", "semantic_review", "question_text", "distorted_question", "asset_path", "invariants") if name in frame]
            with pd.option_context("display.max_colwidth", 100, "display.width", 160):
                print(_safe(frame[columns].to_string(index=False)))
            print("Inspect original and changed media as well as wording before approving. Approval is a human judgment, not an automatic semantic guarantee.")
        return 0
    except (ValueError, TypeError, OSError, NotImplementedError, ValidationError) as exc:
        print(f"Could not review variants. {exc}", file=sys.stderr)
        return 1


def cmd_report(args):
    from chameleon.cli.reporting import export_reports, prepare_exports, render_report
    try:
        kernel, project = _project(args)
        report = kernel.latest_report(project, run=args.run)
        directory = report.get("score", report.get("report")) if isinstance(report, dict) else report
        saved = export_reports(project, directory, prepare_exports(args))
        print(render_report(directory, json_output=args.json, failure_limit=args.failures, exports=saved))
        return 0
    except (ImportError, ValueError, TypeError, OSError, RuntimeError, ValidationError) as exc:
        print(f"Could not show report. {exc}", file=sys.stderr)
        return 1


def cmd_verify(args):
    """Independently verify a saved evaluation without starting any model calls."""
    from chameleon.cli.reporting import _safe
    from chameleon.runs import run_directory
    from chameleon.verification import verify_run
    try:
        kernel, project = _project(args)
        # An explicitly requested run may be missing its report files. Check
        # that exact directory so a damaged run cannot fall back to an older one.
        directory = run_directory(project, args.run) if args.run is not None else kernel.latest_report(project)
        result = verify_run(directory)
    except (ValueError, TypeError, OSError, RuntimeError, ValidationError) as exc:
        result = {"ok": False, "run_id": None, "status": None, "rows": 0, "completed": 0,
                  "score": None, "checks": [], "errors": [f"Could not verify the saved run. {exc}"]}
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print("Run evidence verified." if result["ok"] else "Verification failed.")
        if result["run_id"]:
            print(f"Run {_safe(result['run_id'])} · {_safe(result['status'] or 'unknown status')}")
        if result["ok"]:
            print(f"Completed responses: {result['completed']:,} / {result['rows']:,}")
            if result["status"] == "complete_unreviewed":
                print("Provisional score. Some variants lack approval. Paired comparisons require reviewed runs.")
            print("Score withheld." if result["score"] is None else f"Recalculated score: {result['score']:.2f} / 100")
        for check in result["checks"]:
            print(f"  {_safe(check)}")
        for error in result["errors"]:
            print(f"  {_safe(error)}", file=sys.stderr)
        print("This checks saved data and arithmetic. Reviewers assess whether rewrites preserve the question.")
    return 0 if result["ok"] else 1


def cmd_connect(args):
    """Show an actual provider response from one explicit diagnostic request."""
    import contextlib
    import io
    from chameleon.cli.journeys import apply_local_preset, probe_role, print_probe
    try:
        kernel, project = _project(args)
        settings = kernel.get_settings(project)
        saved = project.get_user_config()
        provider, endpoint = apply_local_preset(args.provider, args.base_url, getattr(args, "local_server", None))
        if args.role == "generator":
            prior = saved.get("distortion", {}).get("engine", {})
            provider, endpoint, key_name = generator_target_settings(prior, provider=provider, base_url=endpoint, api_key_env=args.api_key_env)
        else:
            prior = saved.get("target_model", {})
            provider, endpoint, key_name = direct_target_settings(prior, provider=provider, base_url=endpoint, api_key_env=args.api_key_env)
        connection = {"provider": provider, "base_url": endpoint,
                      "model": args.model or settings[args.role]["model"], "api_key_env": key_name}
        if getattr(args, "local_server", None) == "media":
            from chameleon.preflight import media_preset_model
            if args.role != "target":
                raise ValueError("Chameleon local media is a target only. Use a text model for generation.")
            connection["model"] = media_preset_model(settings["modality"], args.model, endpoint)
        if args.role == "target":
            from chameleon.preflight import validate_media_connection
            validate_media_connection(connection, settings["modality"], project=project)
        quiet = getattr(args, "json", False)
        if not quiet:
            print("Sending one diagnostic request. Hosted provider charges may apply.", flush=True)
        with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
            receipt, _ = probe_role(project, settings, args.role, vault=getattr(args, "vault", False), connection=connection)
        if quiet:
            print(json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print_probe(args.role, receipt)
            print("This verifies one request, not benchmark accuracy or semantic validity.")
        return 0
    except (ValueError, TypeError, OSError, ImportError, NotImplementedError, ValidationError) as exc:
        print(f"Connection check failed. {exc}", file=sys.stderr)
        return 1
    except Exception:
        print("Connection check failed. Check the model ID, key, endpoint, and server availability. No benchmark was started.", file=sys.stderr)
        return 1


def cmd_modules(args):
    modules = BenchmarkKernel(args.projects_dir).list_modules()
    if args.json:
        print(json.dumps(modules, indent=2, ensure_ascii=False))
    else:
        for module in modules:
            print(f"{module['id']}: {module['title']}\n  {module['description']}")
    return 0


def cmd_runs(args):
    """Inspect saved execution state without connecting to a model."""
    from chameleon.cli.reporting import _safe, render_run_status
    try:
        if args.logs and not args.run:
            raise ValueError("Use --run RUN_ID with --logs.")
        kernel, project = _project(args)
        if args.run:
            run = kernel.run_status(project, args.run)
            events = kernel.run_events(project, args.run, limit=args.limit) if args.logs else None
            payload = {"run": run, "events": events} if args.logs else run
            if args.json:
                print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
            else:
                print(render_run_status(run))
                if args.logs:
                    print(f"\nLatest saved events (up to {args.limit:,}, oldest first)")
                    for event in events:
                        print(_safe(json.dumps(event, ensure_ascii=False, allow_nan=False)))
        else:
            runs = kernel.list_runs(project)
            if args.json:
                print(json.dumps(runs, indent=2, ensure_ascii=False, allow_nan=False))
            elif not runs:
                print("No saved runs. Start with distort or evaluate.")
            else:
                print("Saved runs")
                for run in runs:
                    print(render_run_status(run, compact=True))
                print("Use runs --project NAME --run RUN_ID --logs to inspect a run's saved events.")
        return 0
    except (ValueError, TypeError, OSError, NotImplementedError) as exc:
        print(f"Could not inspect saved runs. {exc}", file=sys.stderr)
        return 1


def estimate_arguments(args):
    """Validate shared cost-preview overrides without making requests."""
    import math
    assumptions, rates = {}, {}
    for role, prefix in (("target", ""), ("generator", "generator_")):
        selected = {}
        for name in ("input_tokens", "output_tokens"):
            value = getattr(args, prefix + name, None)
            if value is not None:
                if value < 0:
                    raise ValueError("Token assumptions must be nonnegative integers.")
                selected[name] = value
        if selected:
            assumptions[role] = selected
        input_rate, output_rate = (getattr(args, prefix + name, None) for name in ("input_rate", "output_rate"))
        if (input_rate is None) != (output_rate is None):
            raise ValueError(f"Supply both input and output rates for the {role} model, in USD per million tokens.")
        if input_rate is not None:
            if any(not math.isfinite(rate) or rate < 0 for rate in (input_rate, output_rate)):
                raise ValueError("Manual rates must be finite nonnegative USD amounts per million tokens.")
            rates[role] = {"input_per_million": input_rate, "output_per_million": output_rate, "currency": "USD"}
    return assumptions or None, rates or None


def cmd_estimate(args):
    """Quote both model roles with explicit assumptions and pricing provenance."""
    from chameleon.cli.reporting import render_estimate
    try:
        from chameleon.models.pricing import estimate_project
        _, project = _project(args)
        assumptions, rates = estimate_arguments(args)
        estimate = estimate_project(project, refresh_prices=args.refresh_prices,
                                    token_assumptions=assumptions or None, manual_rates=rates or None)
        print(json.dumps(estimate, indent=2, ensure_ascii=False, allow_nan=False) if args.json else render_estimate(estimate))
        return 0
    except (ValueError, TypeError, OSError, ImportError) as exc:
        print(f"Could not estimate cost. {exc}", file=sys.stderr)
        return 1
