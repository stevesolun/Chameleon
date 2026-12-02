"""Explainable, question-balanced Chameleon Score and portable run reports.

This score is versioned separately from historical row-weighted CRI reports.
It measures performance on the supplied rewrites, not proof of understanding.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from chameleon.evaluation.direct import validate_benchmark_data

SCORE_VERSION = "chameleon-balanced-v1"


def _correctness(value):
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        if pd.isna(value):
            return None
        if value in (0, 1):
            return bool(value)
    if isinstance(value, str):
        token = value.strip().lower()
        if token in ("true", "1"):
            return True
        if token in ("false", "0"):
            return False
        if token in ("", "none", "nan", "<na>"):
            return None
    raise ValueError(f"Invalid is_correct value: {value!r}; expected true, false, or blank.")


def _results(df):
    data = validate_benchmark_data(df)
    if "target_model_name" not in data or data["target_model_name"].nunique(dropna=False) != 1:
        raise ValueError("Summarize one named model per run.")
    model = data["target_model_name"].iloc[0]
    if pd.isna(model) or not str(model).strip():
        raise ValueError("A target model name is required.")
    if "target_provider" in data and data["target_provider"].nunique(dropna=False) != 1:
        raise ValueError("Summarize one target provider per run.")
    if "is_correct" not in data:
        data["is_correct"] = None
    data["is_correct"] = pd.array(data["is_correct"].map(_correctness), dtype="boolean")
    if "evaluation_status" not in data:
        data["evaluation_status"] = np.where(data["is_correct"].notna(), "completed", "missing")
    for column in ["target_model_answer", "raw_model_answer", "evaluation_error"]:
        if column not in data:
            data[column] = ""
        data[column] = data[column].fillna("").astype(str)
    scored = data["evaluation_status"].isin(["completed", "invalid_answer"])
    # Explicit error statuses override stale correctness columns from earlier runs.
    data.loc[~scored, "is_correct"] = pd.NA
    for _, row in data[data["is_correct"].notna()].iterrows():
        if row["evaluation_status"] == "invalid_answer":
            if bool(row["is_correct"]):
                raise ValueError("An invalid model response cannot be marked correct.")
        elif row["evaluation_status"] == "completed":
            label = row["target_model_answer"].strip().upper()
            if label not in json.loads(row["options_json"]):
                raise ValueError("Completed rows need one valid target_model_answer; use invalid_answer for format failures.")
            if bool(row["is_correct"]) != (label == row["answer"]):
                raise ValueError("is_correct disagrees with the supplied model answer and fixed answer key.")
    return data


def _failure_rows(data):
    baseline = data[data["miu"].eq(0)].set_index("question_id")
    records = []
    for _, row in data.iterrows():
        if pd.notna(row["is_correct"]) and bool(row["is_correct"]):
            continue
        base = baseline.loc[row["question_id"]]
        if pd.isna(row["is_correct"]):
            kind = "request_failed_or_missing"
        elif row["evaluation_status"] == "invalid_answer":
            kind = "invalid_answer_format"
        elif row["miu"] == 0:
            kind = "baseline_wrong"
        elif pd.isna(base["is_correct"]):
            kind = "rewrite_wrong_baseline_unavailable"
        elif bool(base["is_correct"]):
            kind = "correct_at_baseline_wrong_after_rewrite"
        else:
            kind = "wrong_at_baseline_and_rewrite"
        records.append({
            "question_id": row["question_id"],
            "subject": row["subject"],
            "miu": float(row["miu"]),
            "distortion_id": row["distortion_id"],
            "failure_type": kind,
            "original_question": row["question_text"],
            "distorted_question": row["distorted_question"],
            "options_json": row["options_json"],
            "correct_answer": row["answer"],
            "baseline_model_answer": base["target_model_answer"],
            "model_answer": row["target_model_answer"],
            "raw_model_answer": row["raw_model_answer"],
            "evaluation_error": row["evaluation_error"],
            "semantic_review": row["semantic_review"],
        })
    columns = [
        "question_id", "subject", "miu", "distortion_id", "failure_type",
        "original_question", "distorted_question", "options_json", "correct_answer",
        "baseline_model_answer", "model_answer", "raw_model_answer", "evaluation_error",
        "semantic_review",
    ]
    return pd.DataFrame.from_records(records, columns=columns)


def summarize_results(df: pd.DataFrame, bootstrap_samples: int = 1000, seed: int = 42) -> Dict[str, Any]:
    """Return a JSON-serializable score, coverage, CI, and failure breakdown.

    Missing or failed requests withhold the headline score rather than making
    a partly evaluated run look strong. Invalid response formats count wrong.
    CI resamples original questions, keeping every associated rewrite together.
    """
    if not isinstance(bootstrap_samples, int) or bootstrap_samples < 100:
        raise ValueError("bootstrap_samples must be an integer of at least 100.")
    data = _results(df)
    levels = sorted(float(value) for value in data["miu"].unique())
    weights = np.exp(2 * np.asarray(levels))
    weights /= weights.sum()
    count = len(data)
    completed = int(data["is_correct"].notna().sum())
    variants = data[data["miu"].ne(0)]
    approved = int(variants["semantic_review"].eq("approved").sum())
    rejected = int(variants["semantic_review"].eq("rejected").sum())
    fingerprint_columns = [
        "question_id", "question_text", "options_json", "answer",
        "distorted_question", "distortion_id", "miu",
    ]
    fingerprint = data[fingerprint_columns].sort_values(
        ["question_id", "miu", "distortion_id"]
    ).to_json(orient="records", force_ascii=False, double_precision=15)
    warnings = [
        "The score measures correctness under the supplied wording changes, not proof of understanding.",
        "Compare runs only with the same questions, rewrites, μ grid, scoring version, prompt, and generation settings.",
        "μ is requested distortion intensity, not a calibrated linguistic distance.",
    ]
    if approved != len(variants):
        warnings.append("Some paraphrases lack human semantic approval; treat the score as provisional.")
    if len(data["question_id"].unique()) < 30:
        warnings.append("This is a small question sample; confidence intervals may be unstable or degenerate.")
    if completed != count:
        warnings.append("No headline score: failed or missing target requests leave incomplete coverage.")
    if rejected:
        warnings.append("No headline score: rejected paraphrases remain in the run.")
    demo_dataset = "data_source" in data and data["data_source"].astype(str).eq("synthetic_demo").any()
    synthetic = demo_dataset and (
        "response_source" not in data or data["response_source"].ne("target_evaluation").any()
    )
    if synthetic:
        warnings.insert(0, "SYNTHETIC DEMO: these fixture answers are not evidence of real model performance.")
    elif demo_dataset:
        warnings.insert(0, "This run re-evaluates the demonstration question set; its small curated sample is not representative of a domain.")
    failures = _failure_rows(data)
    summary = {
        "score_version": SCORE_VERSION,
        "model": str(data["target_model_name"].iloc[0]),
        "dataset_sha256": hashlib.sha256(fingerprint.encode("utf-8")).hexdigest(),
        "synthetic_demo": bool(synthetic),
        "demo_dataset": bool(demo_dataset),
        "question_count": int(data["question_id"].nunique()),
        "row_count": count,
        "miu_levels": levels,
        "weights": [{"miu": level, "weight": float(weight)} for level, weight in zip(levels, weights)],
        "formula": "100 * mean_questions(sum_miu(exp(2*miu)/sum(exp(2*miu)) * mean_variant_correctness))",
        "chameleon_score": None,
        "confidence_interval_95": None,
        "bootstrap": {
            "unit": "original question (all associated variants kept together)",
            "method": "percentile", "samples": bootstrap_samples, "seed": seed,
            "scope": "question-sampling uncertainty on this fixed dataset; not model or paraphrase-generation randomness",
        },
        "coverage": {"completed": completed, "expected": count, "fraction": completed / count},
        "semantic_review": {"approved": approved, "expected": len(variants), "rejected": rejected},
        "status": "incomplete" if completed != count else ("rejected_paraphrases" if rejected else "complete"),
        "baseline_accuracy": None,
        "answer_retention_on_baseline_correct": None,
        "answer_agreement_with_baseline": None,
        "accuracy_by_miu": [],
        "score_by_subject": [],
        "failure_counts": {str(key): int(value) for key, value in failures["failure_type"].value_counts().items()},
        "warnings": warnings,
    }
    if completed != count or rejected:
        return summary
    values = data.assign(_correct=data["is_correct"].astype(float))
    matrix = values.groupby(["question_id", "miu"])["_correct"].mean().unstack().reindex(columns=levels)
    if matrix.isna().any().any():
        raise ValueError("Every original question must have evaluated results at every level.")
    question_scores = matrix.to_numpy(dtype=float).dot(weights) * 100
    score = float(question_scores.mean())
    rng = np.random.default_rng(seed)
    # Bound temporary memory for large datasets; no huge samples×questions array.
    bootstrap_means = np.array([
        rng.choice(question_scores, size=len(question_scores), replace=True).mean()
        for _ in range(bootstrap_samples)
    ])
    interval = np.quantile(bootstrap_means, [0.025, 0.975])
    summary["chameleon_score"] = score
    summary["confidence_interval_95"] = [float(interval[0]), float(interval[1])]
    summary["baseline_accuracy"] = float(matrix[0.0].mean())
    correct_at_baseline = matrix[0.0].eq(1)
    if correct_at_baseline.any():
        summary["answer_retention_on_baseline_correct"] = float(
            matrix.loc[correct_at_baseline, [level for level in levels if level > 0]].mean(axis=1).mean()
        )
    baseline_answers = data[data["miu"].eq(0)].set_index("question_id")["target_model_answer"]
    nonzero = data[data["miu"].ne(0)].copy()
    baseline_labels = nonzero["question_id"].map(baseline_answers)
    nonzero["_agrees"] = (
        nonzero["target_model_answer"].eq(baseline_labels)
        & nonzero["target_model_answer"].ne("")
        & nonzero["evaluation_status"].eq("completed")
    )
    summary["answer_agreement_with_baseline"] = float(
        nonzero.groupby(["question_id", "miu"])["_agrees"].mean().groupby("question_id").mean().mean()
    )
    summary["accuracy_by_miu"] = [
        {"miu": level, "accuracy": float(matrix[level].mean()), "question_count": len(matrix)}
        for level in levels
    ]
    subjects = values.groupby("question_id")["subject"].first().reindex(matrix.index)
    per_question = pd.DataFrame({"subject": subjects, "score": question_scores})
    summary["score_by_subject"] = [
        {"subject": str(subject), "chameleon_score": float(group["score"].mean()), "question_count": len(group)}
        for subject, group in per_question.groupby("subject", sort=True)
    ]
    if approved != len(variants):
        summary["status"] = "complete_unreviewed"
    return summary


def _md(value) -> str:
    # Dataset and model output are untrusted text, never Markdown/HTML markup.
    text = str(value).replace("&", "&amp;").replace("<", "&lt;").replace(
        ">", "&gt;"
    ).replace("\n", " ").replace("\r", " ").replace("\\", "\\\\")
    for character in "`*_[]()|!":
        text = text.replace(character, "\\" + character)
    return text


def write_benchmark_report(df: pd.DataFrame, output_dir) -> Dict[str, Path]:
    """Write a portable, auditable report without storing runtime credentials."""
    data = _results(df)
    summary = summarize_results(data)
    metadata = df.attrs.get("run_metadata", {})
    summary["run_metadata"] = {
        key: metadata[key]
        for key in ["model", "provider", "adapter", "routed_model", "prompt_version", "max_retries", "generation_settings"]
        if key in metadata
    }
    # Column-level provenance survives exporting/reloading the results CSV.
    for key in ["prompt_version", "adapter", "target_provider", "routed_model", "benchmark_module", "generation_settings", "evaluated_at"]:
        if key in data and data[key].nunique(dropna=False) == 1:
            metadata_key = "provider" if key == "target_provider" else key
            summary["run_metadata"][metadata_key] = str(data[key].iloc[0])
    summary["created_at"] = datetime.now(timezone.utc).isoformat()
    failures = _failure_rows(data)
    score = summary["chameleon_score"]
    label = "Withheld: incomplete or rejected data" if score is None else f"{score:.2f} / 100"
    lines = [
        "# Chameleon Benchmark Report", "",
        f"**Chameleon Score: {label}**", "",
        f"Model: {_md(summary['model'])}  ",
        f"Provider: {_md(summary['run_metadata'].get('provider', 'not recorded'))}  ",
        f"Scoring version: `{SCORE_VERSION}`  ",
        f"Dataset fingerprint: `{summary['dataset_sha256']}`", "",
        f"Coverage: {summary['coverage']['completed']} / {summary['coverage']['expected']} requests.",
        f"Original questions: {summary['question_count']}. μ levels: {', '.join(map(str, summary['miu_levels']))}.",
        f"Human-approved paraphrases: {summary['semantic_review']['approved']} / {summary['semantic_review']['expected']}.", "",
    ]
    if summary["synthetic_demo"]:
        lines[2:2] = ["**SYNTHETIC DEMO. Fixture answers, not a real model benchmark.**", ""]
    if score is not None:
        low, high = summary["confidence_interval_95"]
        lines += [f"95% question-bootstrap interval: **{low:.2f} to {high:.2f}**.", ""]
        lines += [f"Baseline accuracy: {summary['baseline_accuracy']:.1%}."]
        retention = summary["answer_retention_on_baseline_correct"]
        lines += [
            "Answer retention among baseline-correct questions: "
            + (f"{retention:.1%}." if retention is not None else "undefined (no baseline-correct questions)."),
            f"Answer agreement with baseline (correct or wrong): {summary['answer_agreement_with_baseline']:.1%}.",
            "", "## Accuracy by distortion", "",
            "| μ | Accuracy | Original questions |", "|---|---:|---:|",
        ]
        for item in summary["accuracy_by_miu"]:
            lines.append(f"| {item['miu']:g} | {item['accuracy']:.1%} | {item['question_count']} |")
        lines += ["", "## Performance by subject", "", "| Subject | Chameleon Score | Questions |", "|---|---:|---:|"]
        for item in summary["score_by_subject"]:
            lines.append(f"| {_md(item['subject'])} | {item['chameleon_score']:.2f} | {item['question_count']} |")
    lines += ["", "## How the score works", "",
        "For each original question and μ level, average correctness across its rewrites. "
        "Weight these level accuracies by exp(2μ), normalize the weights to sum to one, "
        "then average questions equally and multiply by 100. Baseline is included. "
        "This balances questions even when they have different numbers of rewrites.", "",
        "The 95% interval uses 1,000 bootstrap samples of original questions (seed 42). "
        "All rewrites belonging to a question stay together. It measures question-sampling "
        "uncertainty for this fixed test set, not variability across repeated model or generator runs.", "",
        "## Failure evidence", "",
        "These are observed answer changes and format/request failures. They do not establish "
        "the model's internal reason for an error. Review semantic equivalence and answer ambiguity "
        "before attributing a failure to lack of understanding. Every failure, including the fixed "
        "choices and original/reworded pair, is exported in `failures.csv`.", "",
    ]
    if failures.empty:
        lines.append("No observed incorrect or missing responses in this run.")
    else:
        for kind, count in summary["failure_counts"].items():
            lines.append(f"- {_md(kind)}: {count}")
        for _, item in failures.head(20).iterrows():
            lines += ["", f"### {_md(item['question_id'])}, μ={item['miu']:g}", "",
                f"- Failure: {_md(item['failure_type'])}",
                f"- Original: {_md(item['original_question'])}",
                f"- Reworded: {_md(item['distorted_question'])}",
                f"- Choices: {_md(item['options_json'])}",
                f"- Correct answer: {_md(item['correct_answer'])}",
                f"- Baseline model answer: {_md(item['baseline_model_answer']) or '(missing)'}",
                f"- Reworded model answer: {_md(item['model_answer']) or '(missing/invalid)'}",
                f"- Raw response: {_md(item['raw_model_answer']) or '(empty)'}",
                f"- Semantic review: {_md(item['semantic_review'])}",
            ]
        if len(failures) > 20:
            lines += ["", f"Showing 20 of {len(failures)} failures. See failures.csv for the full set."]
    lines += ["", "## Interpretation and validation limits", ""]
    lines += [f"- {warning}" for warning in summary["warnings"]]
    lines += ["", "## Run artifacts", "",
        "- `results.csv`: every question, paraphrase, answer, and request status.",
        "- `score.json`: precise score, weights, coverage, confidence interval, and provenance.",
        "- `failures.csv`: all failed or missing responses with their baseline pair.", "",
    ]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {"results": output_dir / "results.csv", "score": output_dir / "score.json",
             "report": output_dir / "REPORT.md", "failures": output_dir / "failures.csv"}
    data.to_csv(paths["results"], index=False, encoding="utf-8")
    failures.to_csv(paths["failures"], index=False, encoding="utf-8")
    paths["score"].write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    paths["report"].write_text("\n".join(lines), encoding="utf-8")
    return paths
