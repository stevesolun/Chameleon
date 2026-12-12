"""Readable terminal reports and stable JSON output from saved benchmark runs."""

import csv
import json
import os
import re
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path


def _safe(value):
    """Prevent dataset/model text from injecting terminal control sequences."""
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "", str(value))


def _percent(value):
    return "unavailable" if value is None else f"{100 * value:.1f}%"


def _money(value, currency="USD"):
    return "unavailable" if value is None else f"{currency} {float(value):.6f}"


def _available(value):
    return "unavailable" if value is None else str(value)


def render_estimate(estimate):
    """Clearly separate a quote from measured usage or an invoice."""
    lines = ["ESTIMATED MODEL COST", "Token assumptions are per request; actual usage and provider charges can differ."]
    if estimate.get("validation_note"):
        lines.append(_safe(estimate["validation_note"]))
    for role in ("target", "generator"):
        part = estimate.get(role, {})
        price = part.get("pricing", {})
        lines.extend([
            "", f"{role.title()}: {_safe(part.get('provider', 'unknown'))} / {_safe(part.get('model', 'unknown'))}",
            f"Planned requests: {part.get('requests', 'unknown')}",
            f"Estimated tokens: input {part.get('estimated_input_tokens', 'unknown')}; output {part.get('estimated_output_tokens', 'unknown')}",
            f"Estimated cost: {_money(part.get('estimated_cost'), price.get('currency', 'USD'))}",
            f"Pricing status: {_safe(price.get('status', 'unavailable'))}",
            f"USD per million tokens: input {_available(price.get('input_per_million'))}; output {_available(price.get('output_per_million'))}",
            f"Pricing source: {_safe(price.get('source_url') or price.get('source') or 'unavailable')}",
            f"Pricing retrieved: {_safe(price.get('retrieved_at') or 'unavailable')}",
        ])
        if part.get("requests"):
            lines.append(f"Token assumptions per request: input {part.get('estimated_input_tokens', 0) / part['requests']:g}; output {part.get('estimated_output_tokens', 0) / part['requests']:g}")
        if role == "generator" and part.get("max_attempt_requests") is not None:
            lines.append(f"Maximum generator attempts: {part['max_attempt_requests']} (retry allowance; the base quote uses planned requests)")
            lines.append("Maximum generator estimate including retries: " + _money(part.get("max_attempt_estimated_cost")))
        if price.get("age_seconds") is not None:
            lines.append(f"Pricing age: {price['age_seconds'] / 3600:.1f} hours; stale: {bool(price.get('stale'))}")
        if price.get("note"):
            lines.append(_safe(price["note"]))
    lines.extend(["", "Combined estimated cost: " + _money(estimate.get("total_estimated_cost"), estimate.get("currency", "USD"))])
    if estimate.get("total_estimated_cost") is None:
        lines.append("Missing pricing is unknown, never zero. Refresh prices or provide both manual rates for each unpriced model.")
    lines.extend("* " + _safe(warning) for warning in estimate.get("warnings", []))
    return "\n".join(lines)


def render_run_status(run, *, compact=False):
    """Render stored progress without implying that a partial score is final."""
    run_id = _safe(run.get("id", run.get("run_id", "unknown")))
    completed, total = run.get("completed", 0), run.get("total", 0)
    failed, pending = run.get("failed", 0), run.get("pending", 0)
    indeterminate = run.get("indeterminate", 0)
    headline = f"{run_id} | {_safe(run.get('kind', 'evaluation'))} | {_safe(run.get('status', 'unknown'))} | {_safe(run.get('model', 'unknown'))}"
    generation = run.get("kind") == "generation"
    counts = f"{completed}/{total} {'generated' if generation else 'completed'}; "
    if not generation:
        counts += f"correct {run.get('correct', 0)}; incorrect {run.get('incorrect', 0)}; "
    counts += f"errors {failed}; pending {pending}; indeterminate {indeterminate}"
    if compact:
        return headline + " | " + counts
    lines = [headline, counts]
    if run.get("created_at"):
        lines.append(f"Created: {_safe(run['created_at'])}; updated: {_safe(run.get('updated_at', 'unknown'))}")
    configuration = run.get("configuration", {})
    if configuration:
        lines.append("Saved model configuration: " + _safe(json.dumps(configuration, ensure_ascii=False, allow_nan=False)))
    lower_bound = run.get("provisional_score_lower_bound")
    if lower_bound is not None and not generation:
        lines.append(f"Provisional score lower bound: {float(lower_bound):.2f} / 100 (unfinished rows temporarily count as incorrect)")
    lines.extend(_usage_lines(run.get("usage", {}), run.get("cost", {}), run.get("usage_sources"), run.get("usage_coverage")))
    if run.get("run_directory"):
        lines.append(f"Run files: {_safe(run['run_directory'])}")
    return "\n".join(lines)


def _usage_lines(usage, cost=None, sources=None, coverage=None):
    cost = cost or {}
    lines = []
    if sources and set(sources) == {"unavailable"}:
        lines.append("Provider token usage: unavailable; missing usage is not measured zero.")
    elif usage:
        lines.append(f"Reported token totals: input {_available(usage.get('input_tokens'))}; output {_available(usage.get('output_tokens'))}; total {_available(usage.get('total_tokens'))}")
        if sources and "unavailable" in sources:
            lines.append("Token totals are partial: some requests did not return usage.")
    if coverage:
        lines.append(f"Usage reporting: {coverage.get('reported_requests', 0)} / {coverage.get('requests', 0)} requests; unavailable {coverage.get('unavailable_requests', 0)}; unresolved {coverage.get('unresolved_requests', 0)} (including retries)")
    if cost:
        lines.append("Provider-reported cost: " + _money(cost.get("reported_usd")) + f" ({cost.get('reported_requests', 0)} requests)")
        lines.append("Estimated cost from measured usage: " + _money(cost.get("estimated_usd")) + f" ({cost.get('estimated_requests', 0)} requests)")
        lines.append(f"Requests with unavailable cost: {cost.get('unavailable_requests', 0)}")
    return lines


def render_progress(event):
    """One compact event line, containing only selected counters and identifiers."""
    progress = event.get("progress", event)
    run_id = event.get("run_id", progress.get("id", ""))
    generation = event.get("kind", progress.get("kind")) == "generation"
    parts = [f"Run {_safe(run_id)}" if run_id else "Progress",
             f"{progress.get('completed', 0)}/{progress.get('total', 0)} {'generated' if generation else 'completed'}"]
    if not generation:
        parts.extend([f"correct {progress.get('correct', 0)}", f"incorrect {progress.get('incorrect', 0)}"])
    parts.extend([f"errors {progress.get('failed', 0)}", f"pending {progress.get('pending', 0)}"])
    if not generation and progress.get("provisional_score_lower_bound") is not None:
        parts.append(f"provisional lower bound {float(progress['provisional_score_lower_bound']):.2f}/100")
    usage = progress.get("usage", {})
    if usage:
        sources = progress.get("usage_sources", [])
        tokens = "unavailable" if sources and set(sources) == {"unavailable"} else _available(usage.get('total_tokens'))
        parts.append(f"tokens {tokens}")
    cost = progress.get("cost", {})
    if cost:
        if cost.get("reported_usd") is not None:
            parts.append("reported cost " + _money(cost['reported_usd']))
        if cost.get("estimated_usd") is not None:
            parts.append("estimated cost " + _money(cost['estimated_usd']))
        if cost.get("unavailable_requests"):
            parts.append(f"cost unavailable for {cost['unavailable_requests']} requests")
    return " | ".join(parts)


def execution_observer(*, quiet=False):
    """Throttle terminal progress while retaining the latest run identifier."""
    import time
    state = {"run_id": None, "last_print": 0.0}

    def observe(event):
        if not isinstance(event, dict):
            return
        state["run_id"] = event.get("run_id", event.get("id", state["run_id"]))
        if quiet:
            return
        now = time.monotonic()
        status = event.get("status", "")
        kind = event.get("event", event.get("type", ""))
        if now - state["last_print"] >= .25 or status in {"complete", "incomplete", "interrupted", "failed"} or "fail" in kind:
            print(render_progress(event), flush=True)
            state["last_print"] = now
    return observe, state


def prepare_exports(args):
    """Check optional dependencies and explicit destinations before inference."""
    requested = {}
    for kind, suffixes in (("markdown", (".md", ".markdown")), ("pdf", (".pdf",))):
        option = getattr(args, kind, None)
        if option is None:
            continue
        path = None if option is True else Path(option).expanduser()
        if path is not None:
            if path.suffix.lower() not in suffixes:
                raise ValueError(f"--{kind} needs a {suffixes[0]} filename.")
            if path.exists() or path.is_symlink():
                raise ValueError(f"Choose a new --{kind} file. Refusing to overwrite {_safe(path)}.")
            path.parent.mkdir(parents=True, exist_ok=True)
        requested[kind] = path
    if "pdf" in requested:
        from chameleon.pdf_report import check_pdf_support
        check_pdf_support()
    return requested


def _save_pdf(path, data):
    """Atomically refresh only the managed PDF, without following a linked destination."""
    if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_nlink != 1)):
        raise ValueError("The managed PDF destination must be an ordinary, unlinked file.")
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def export_reports(project, directory, requested):
    """Export an existing run under the same lock as evaluation and resume."""
    if not requested:
        return {}
    from chameleon.operations import project_mutation
    directory = Path(directory)
    if directory.is_file():
        directory = directory.parent
    saved = {}
    with project_mutation(project):
        directory.resolve().relative_to(project.results_dir.resolve())
        final = directory / "final_report"
        if final.is_symlink():
            raise ValueError("The final report directory cannot be a symbolic link.")
        if "pdf" in requested:
            from chameleon.pdf_report import render_pdf
            try:
                pdf = render_pdf(directory)
            except (ImportError, ValueError, OSError):
                raise
            except Exception as exc:
                raise ValueError("PDF rendering failed. Check the saved report and PDF installation.") from exc
        if "markdown" in requested:
            # A standalone copy uses the root version without relative evidence
            # links, which would break when moved outside the run directory.
            source = directory / "REPORT.md"
            destination = requested["markdown"]
            if destination is None and (final / "REPORT.md").is_file():
                source = final / "REPORT.md"
            if source.is_symlink() or not source.is_file() or source.stat().st_nlink != 1:
                raise ValueError("The saved Markdown report must be an ordinary, unlinked file.")
            if destination is not None:
                with destination.open("xb") as stream:
                    stream.write(source.read_bytes())
            saved["markdown"] = str(destination or source)
        if "pdf" in requested:
            destination = requested["pdf"]
            if destination is None:
                final.mkdir(exist_ok=True)
                destination = final / "REPORT.pdf"
                _save_pdf(destination, pdf)
            else:
                with destination.open("xb") as stream:
                    stream.write(pdf)
            saved["pdf"] = str(destination)
    return saved


@contextmanager
def _report_file(path):
    """Check both the directory entry and the opened file before reading it."""
    def check(info):
        if info.st_nlink != 1 or not stat.S_ISREG(info.st_mode):
            raise ValueError(f"{path.name} must be a regular file without symbolic or hard links.")

    try:
        info = path.lstat()
    except FileNotFoundError:
        yield None
        return
    check(info)

    def opener(name, flags):
        return os.open(name, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))

    with open(path, encoding="utf-8", newline="", opener=opener) as stream:
        check(os.fstat(stream.fileno()))
        yield stream


def read_report(directory):
    directory = Path(directory)
    if directory.is_file():
        directory = directory.parent
    root = directory.parent if directory.name == "final_report" else directory
    if directory.is_symlink() or root.is_symlink():
        raise ValueError("Select an unlinked run directory to read a report.")
    with _report_file(directory / "score.json") as score, _report_file(root / "failures.csv") as stream:
        if score is None:
            raise ValueError(f"No direct benchmark score at {directory}. Run evaluate first, or select a completed run.")
        summary = json.load(score)
        failures = []
        if stream is not None:
            try:
                failures = list(csv.DictReader(stream))
            except csv.Error:
                # A model response may exceed the stdlib CSV field limit. Start
                # over to retain every row without changing that global limit.
                import pandas as pd
                stream.seek(0)
                failures = pd.read_csv(stream, dtype=str, keep_default_na=False, engine="c").to_dict("records")
    return summary, failures


def render_report(directory, *, json_output=False, failure_limit=10, exports=None):
    """Return a terminal report without requiring Rich or a graphical display."""
    if failure_limit < 0:
        raise ValueError("--failures must be zero or greater.")
    directory = Path(directory)
    if directory.is_file():
        directory = directory.parent
    summary, failures = read_report(directory)
    if json_output:
        document = {"run_directory": str(directory), "summary": summary, "failures": failures}
        if exports:
            document["exports"] = exports
        return json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False)
    score = summary.get("chameleon_score")
    interval = summary.get("confidence_interval_95")
    coverage = summary.get("coverage", {})
    review = summary.get("semantic_review", {})
    design = summary.get("experimental_design", {})
    lines = [
        "CHAMELEON BENCHMARK REPORT",
        f"Model: {_safe(summary.get('model', 'unknown'))}",
        f"Status: {_safe(summary.get('status', 'unknown'))}",
        "Chameleon Score " + ("withheld (incomplete or invalid run)" if score is None else f"{score:.2f} / 100"),
    ]
    from chameleon.benchmark import PAIR_LABELS, PAIR_NOTE, explain_responses
    if breakdown := explain_responses(summary):
        lines.append(breakdown)
    if interval and summary.get("question_count") != 1:
        lines.append(f"95% confidence interval: {interval[0]:.2f} to {interval[1]:.2f}")
    lines.extend([
        f"Baseline accuracy: {_percent(summary.get('baseline_accuracy'))}",
        f"Correct-answer retention: {_percent(summary.get('answer_retention_on_baseline_correct'))}",
        f"Agreement with baseline: {_percent(summary.get('answer_agreement_with_baseline'))}",
        f"Response coverage: {coverage.get('completed', 0)} / {coverage.get('expected', 0)}",
        f"Reviewer-approved variants: {review.get('approved', 0)} / {review.get('expected', 0)}; rejected: {review.get('rejected', 0)}",
        f"Questions: {summary.get('question_count', 'unknown')}; score version: {_safe(summary.get('score_version', 'unknown'))}",
    ])
    if design:
        lines.append(f"Modality: {_safe(design.get('modality', 'unknown'))}; axis: {_safe(design.get('axis', 'unknown'))}")
    execution = summary.get("execution", {})
    if execution:
        lines.append(f"Run ID: {_safe(execution.get('run_id', execution.get('id', directory.name)))}; resumed: {_safe(execution.get('resumed', False))}")
        if execution.get("resumed_from"):
            lines.append(f"Resumed from: {_safe(execution['resumed_from'])}")
        if execution.get("skipped_completed") is not None:
            lines.append(f"Previously completed requests reused: {execution['skipped_completed']}")
    lines.extend(_usage_lines(summary.get("usage", {}), summary.get("cost", {}), summary.get("usage_sources", execution.get("usage_sources")), summary.get("usage_coverage")))
    scoring = summary.get("scoring", {})
    if scoring:
        lines.append(f"Aggregation: {_safe(scoring.get('aggregation'))}; weighting: {_safe(scoring.get('weighting'))}; answer policy: {_safe(scoring.get('answer_policy'))}")
    plan = summary.get("sample_plan", {})
    if plan:
        lines.append(f"Requests per model: {_safe(plan.get('substitution'))} ({_safe(plan.get('formula'))})")
        lines.append(f"Baseline: {plan.get('baseline_requests')} requests; distorted: {plan.get('distorted_requests')}; N: {plan.get('variants_per_nonzero_mu')}")
    formatting = summary.get("answer_format", {})
    if formatting.get("fraction") is not None:
        lines.append(f"Strict label-format compliance: {formatting.get('compliant')} / {formatting.get('completed')} ({_percent(formatting.get('fraction'))})")
        lines.append(f"Correct despite extra answer text: {formatting.get('scored_correct_noncompliant')}")
    detailed = bool(summary.get("sample_plan"))
    lines.extend(["", "Accuracy by distortion strength",
                  "μ                 N     Correct/expected Completed  Mean        Trial median Selected    Weight      Contribution" if detailed
                  else "μ         Accuracy    Questions"])
    for row in summary.get("accuracy_by_miu", []):
        if detailed:
            contribution = row.get("weighted_contribution")
            shown = "withheld" if contribution is None else f"{contribution:.8g}"
            lines.append(f"{str(row['miu']):<17} {str(row.get('trial_count', 'varies')):<5} "
                         f"{str(row.get('correct')) + '/' + str(row.get('expected')):<16} {row.get('completed', 0):<10} "
                         f"{_percent(row.get('mean_accuracy')):<11} {_percent(row.get('median_accuracy')):<12} "
                         f"{_percent(row.get('accuracy')):<11} {row.get('weight', 0):<11.8g} {shown}")
        else:
            lines.append(f"{str(row['miu']):<9} {_percent(row.get('accuracy')):<11} {row.get('question_count', '')}")
    pairs = summary.get("response_diagnostics", {}).get("by_mu")
    if pairs:
        widths = [max(8, len(label)) if key != "miu" else 17 for key, label in PAIR_LABELS.items()]
        lines.extend(["", "Changes from baseline", PAIR_NOTE,
                      "  ".join(label.rjust(width) for label, width in zip(PAIR_LABELS.values(), widths))])
        for row in pairs:
            lines.append("  ".join(_safe(row[key]).rjust(width) for key, width in zip(PAIR_LABELS, widths)))
    if formatting.get("fraction") is not None:
        lines.extend(["", "Answer format by distortion", "μ                 Label compliant/measured Compliance   Correct despite extra text"])
        for row in summary.get("accuracy_by_miu", []):
            lines.append(f"{str(row['miu']):<17} "
                         f"{str(row.get('format_compliant')) + '/' + str(row.get('format_completed')):<24} "
                         f"{_percent(row.get('format_fraction')):<12} {row.get('correct_noncompliant')}")
    calculation = summary.get("calculation")
    if calculation:
        lines.extend(["", "Score calculation", _safe(calculation["per_mu"]), _safe(calculation["weights"]),
                      _safe(calculation["final"]), _safe(calculation["baseline"]), _safe(calculation["median_tie"]),
                      "Final score = sum of the Contribution column. Full precision is saved in score.json.",
                      "", "Per-trial calculations (correct / original questions)"])
        for row in summary.get("accuracy_by_miu", []):
            trials = row.get("trials", [])
            if trials:
                rendered = "; ".join(f"t={trial['trial_index']}: {trial['correct']}/{trial['expected']} = {_percent(trial.get('accuracy'))}" for trial in trials)
                lines.append(f"μ={row['miu']}: {rendered}")
    audit = summary.get("wording_audit")
    if audit:
        from chameleon.wording import audit_note
        lines.extend(["", "Observed wording changes", _safe(audit_note(audit)), "μ                  Median trigram distance   Reused"])
        for level in audit["by_mu"]:
            lines.append(f"{str(level['mu']):<18} {level['median_distance']:<25.1%} {level['reused_from_lower_mu']}")
    conditions = summary.get("accuracy_by_condition", [])
    if conditions and design.get("modality") != "text":
        lines.extend(["", "Conditions", "Axis       Question μ  Media μ     Accuracy"])
        for row in conditions:
            lines.append(f"{_safe(row.get('axis', '')):<10} {str(row.get('question_mu', 0)):<11} {str(row.get('media_mu', 0)):<11} {_percent(row.get('accuracy'))}")
    subjects = summary.get("score_by_subject", [])
    if subjects:
        lines.extend(["", "Subject scores"])
        for row in subjects:
            subject_score = row.get("chameleon_score")
            shown = "unavailable" if subject_score is None else f"{subject_score:.2f} / 100"
            lines.append(f"  {_safe(row.get('subject', ''))}: {shown} ({row.get('question_count', 0)} questions)")
    lines.extend(["", f"Failures: {len(failures)}"])
    for row in failures[:failure_limit]:
        trial = f" | trial={_safe(row['trial_index'])}" if row.get("trial_index") not in (None, "") else ""
        lines.append(f"  {_safe(row.get('question_id', ''))} | μ={_safe(row.get('miu', ''))}{trial} | {_safe(row.get('failure_type', row.get('evaluation_status', 'incorrect')))}")
        for label, keys in (
            ("Original", ("question_text", "original_question")),
            ("Variant", ("distorted_question", "variant_question")),
            ("Expected", ("answer", "correct_answer")),
            ("Received", ("model_answer", "target_model_answer", "raw_model_answer", "raw_response")),
            ("Finish reason", ("finish_reason",)),
            ("Error", ("evaluation_error",)),
            ("Asset", ("asset_path",)),
        ):
            value = next((row[key] for key in keys if row.get(key)), None)
            if value is not None:
                lines.append(f"    {label}: {_safe(value)}")
    if len(failures) > failure_limit:
        lines.append(f"  Showing {failure_limit}; use --failures {len(failures)} or --json for all failures.")
    if summary.get("warnings"):
        lines.extend(["", "Interpretation"])
        lines.extend(f"  * {_safe(warning)}" for warning in summary["warnings"])
    lines.extend(["", f"Saved files: {_safe(directory)}", "  REPORT.md | score.json | results.csv | failures.csv"])
    journals = [name for name in ("run.json", "events.jsonl", "inputs.csv", "estimate.json") if (directory / name).is_file()]
    if journals:
        lines.append("  " + " | ".join(journals))
    for kind, path in (exports or {}).items():
        lines.append(f"{'PDF' if kind == 'pdf' else 'Markdown'} report: {_safe(path)}")
    return "\n".join(lines)
