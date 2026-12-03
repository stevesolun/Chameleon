"""Readable terminal reports and stable JSON output from saved benchmark runs."""

import csv
import json
import re
from pathlib import Path


def _safe(value):
    """Prevent dataset/model text from injecting terminal control sequences."""
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "", str(value))


def _percent(value):
    return "unavailable" if value is None else f"{100 * value:.1f}%"


def read_report(directory):
    directory = Path(directory)
    if directory.is_file():
        directory = directory.parent
    summary_path = directory / "score.json"
    if not summary_path.is_file():
        raise ValueError(f"No direct benchmark score at {directory}. Run evaluate first, or select a completed run.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    failures = []
    failure_path = directory / "failures.csv"
    if failure_path.is_file():
        with failure_path.open(encoding="utf-8", newline="") as stream:
            failures = list(csv.DictReader(stream))
    return summary, failures


def render_report(directory, *, json_output=False, failure_limit=10):
    """Return a terminal report without requiring Rich or a graphical display."""
    if failure_limit < 0:
        raise ValueError("--failures must be zero or greater.")
    directory = Path(directory)
    if directory.is_file():
        directory = directory.parent
    summary, failures = read_report(directory)
    if json_output:
        return json.dumps({"run_directory": str(directory), "summary": summary, "failures": failures}, indent=2, ensure_ascii=False, allow_nan=False)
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
    if interval:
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
    lines.extend(["", "Accuracy by distortion strength", "μ         Accuracy    Questions"])
    for row in summary.get("accuracy_by_miu", []):
        lines.append(f"{row['miu']:<9g} {_percent(row.get('accuracy')):<11} {row.get('question_count', '')}")
    conditions = summary.get("accuracy_by_condition", [])
    if conditions and design.get("modality") != "text":
        lines.extend(["", "Conditions", "Axis       Question μ  Media μ     Accuracy"])
        for row in conditions:
            lines.append(f"{_safe(row.get('axis', '')):<10} {row.get('question_mu', 0):<11g} {row.get('media_mu', 0):<11g} {_percent(row.get('accuracy'))}")
    subjects = summary.get("score_by_subject", [])
    if subjects:
        lines.extend(["", "Subject scores"])
        for row in subjects:
            subject_score = row.get("chameleon_score")
            shown = "unavailable" if subject_score is None else f"{subject_score:.2f} / 100"
            lines.append(f"  {_safe(row.get('subject', ''))}: {shown} ({row.get('question_count', 0)} questions)")
    lines.extend(["", f"Failures: {len(failures)}"])
    for row in failures[:failure_limit]:
        lines.append(f"  {_safe(row.get('question_id', ''))} | μ={_safe(row.get('miu', ''))} | {_safe(row.get('failure_type', row.get('evaluation_status', 'incorrect')))}")
        for label, keys in (
            ("Original", ("question_text", "original_question")),
            ("Variant", ("distorted_question", "variant_question")),
            ("Expected", ("answer", "correct_answer")),
            ("Received", ("model_answer", "target_model_answer", "raw_model_answer", "raw_response")),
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
    return "\n".join(lines)
