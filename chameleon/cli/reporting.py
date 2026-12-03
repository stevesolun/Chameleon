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
