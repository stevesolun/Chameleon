"""Direct, provider-neutral evaluation of a fixed multiple-choice benchmark.

The target receives question text and choices only. Ground truth never enters
the prompt. Every request is independent; transport failures remain unscored.
"""

import json
import re
from datetime import datetime, timezone
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd

from chameleon.models.providers import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    create_target_adapter,
    validate_endpoint,
)
from chameleon.models.answers import ANSWER_PARSER_VERSION, ANSWER_POLICIES, parse_choice


def _text(value) -> str:
    if value is None or value is pd.NA:
        return ""
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return ""
    return str(value).strip()


def _float_or_nan(value):
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return np.nan


def _level_token(value):
    value = float(value)
    short = format(value, "g")
    return short if float(short) == value else repr(value)


def _options(value, location: str) -> Dict[str, str]:
    def unique_keys(pairs):
        parsed = {}
        for key, item in pairs:
            if key in parsed:
                raise ValueError(f"{location}: duplicate option label {key!r}.")
            parsed[key] = item
        return parsed

    try:
        options = json.loads(value, object_pairs_hook=unique_keys) if isinstance(value, str) else value
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{location}: options_json must be a JSON object.") from exc
    if not isinstance(options, dict) or not 2 <= len(options) <= 8:
        raise ValueError(f"{location}: provide 2 to 8 answer options labeled A-H.")
    normalized = {}
    for key, text in options.items():
        label = _text(key).upper()
        if label not in "ABCDEFGH" or len(label) != 1 or label in normalized:
            raise ValueError(f"{location}: option labels must be unique letters A-H.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{location}: option {label} must contain nonempty text.")
        normalized[label] = text
    return normalized


def validate_benchmark_data(df: pd.DataFrame, *, allow_incomplete: bool = False) -> pd.DataFrame:
    """Validate structural invariants, not semantic equivalence of paraphrases.

    Each question needs one unchanged μ=0 baseline and at least one nonzero
    level. All questions must cover the same levels. Repeated nonzero variants
    are allowed; scoring averages them before averaging questions.

    ``allow_incomplete`` is for saving drafts only: missing nonzero stems or
    transformed asset hashes are allowed, while IDs, original facts, baselines,
    choices and grid shape stay validated. Modality modules must still validate
    every present asset. Review, evaluation and reporting use the strict default.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Provide a nonempty benchmark table.")
    required = {
        "question_id", "question_text", "options_json", "answer",
        "distorted_question", "miu",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError("Missing benchmark columns: " + ", ".join(sorted(missing)))
    if df.columns.duplicated().any():
        raise ValueError("Benchmark columns must have unique names.")
    result = df.copy().reset_index(drop=True)
    for column in ["question_id", "question_text", "distorted_question", "answer"]:
        result[column] = result[column].map(_text)
        if result[column].eq("").any() and not (allow_incomplete and column == "distorted_question"):
            row = int(result.index[result[column].eq("")][0]) + 2
            message = f"Row {row}: {column} must not be blank."
            if column == "distorted_question":
                message += " Fill every missing rewrite before reviewing or evaluating; wording edits can be saved one at a time."
            raise ValueError(message)
    result["answer"] = result["answer"].str.upper()
    result["miu"] = result["miu"].map(_float_or_nan)
    if not (np.isfinite(result["miu"]) & result["miu"].between(0, 1)).all():
        raise ValueError("Every miu must be a finite number between 0 and 1.")
    levels = set(result["miu"])
    if 0.0 not in levels or len(levels) < 2:
        raise ValueError("A robustness benchmark needs μ=0 and at least one nonzero level.")
    result["options_json"] = [
        json.dumps(_options(value, f"Row {i + 2}"), ensure_ascii=False, sort_keys=True)
        for i, value in enumerate(result["options_json"])
    ]
    modality_column = "modality" if "modality" in result else "benchmark_module" if "benchmark_module" in result else None
    modalities = set(result[modality_column].map(_text)) if modality_column else {"text"}
    if len(modalities) != 1 or not modalities <= {"text", "image", "audio", "video", "time_series", "sensor"}:
        raise ValueError("Each benchmark table must contain one supported modality.")
    media = modalities != {"text"}
    if media:
        media_columns = {"question_mu", "media_mu", "axis", "asset_sha256", "original_asset_sha256"}
        if not media_columns <= set(result):
            raise ValueError("Media benchmarks require columns: " + ", ".join(sorted(media_columns)))
        for column in ("question_mu", "media_mu"):
            result[column] = result[column].map(_float_or_nan)
            if not (np.isfinite(result[column]) & result[column].between(0, 1)).all():
                raise ValueError(f"Every {column} must be a finite number between 0 and 1.")
        for column in ("asset_sha256", "original_asset_sha256"):
            valid_hash = result[column].map(lambda value: bool(re.fullmatch(r"[0-9a-f]{64}", str(value))))
            if allow_incomplete and column == "asset_sha256":
                valid_hash |= result[column].eq("") & result["media_mu"].gt(0)
            if not valid_hash.all():
                raise ValueError(f"Every {column} must be a SHA-256 content hash.")
        for _, row in result.iterrows():
            qmu, mmu, mu = row.question_mu, row.media_mu, row.miu
            expected_axis = "joint" if qmu and mmu else "question" if qmu else "media" if mmu else "baseline"
            if row.axis != expected_axis or max(qmu, mmu) != mu or (qmu and qmu != mu) or (mmu and mmu != mu):
                raise ValueError("Media axis and strengths must follow the configured common μ sweep.")
            if (row.distorted_question != row.question_text) != bool(qmu):
                raise ValueError("Question wording changes must match question_mu.")
            if (row.asset_sha256 != row.original_asset_sha256) != bool(mmu):
                raise ValueError("Media content changes must match media_mu; μ=0 preserves the original bytes.")
    for _, row in result.iterrows():
        if row["answer"] not in json.loads(row["options_json"]):
            raise ValueError(
                f"Question {row['question_id']}: answer must be exactly one supplied option label."
            )
    for qid, group in result.groupby("question_id", sort=False):
        baseline = group[group["miu"].eq(0)]
        if len(baseline) != 1:
            raise ValueError(f"Question {qid}: exactly one μ=0 baseline is required.")
        if set(group["miu"]) != levels:
            raise ValueError(f"Question {qid}: missing distortion levels; all questions need the same levels.")
        for column in ["question_text", "options_json", "answer"]:
            if group[column].nunique(dropna=False) != 1:
                raise ValueError(f"Question {qid}: {column} changed between variants.")
        if baseline.iloc[0]["distorted_question"] != baseline.iloc[0]["question_text"]:
            raise ValueError(f"Question {qid}: μ=0 wording must equal the original question.")
        variants = group[group["miu"].ne(0)]
        if not media and variants["distorted_question"].eq(group.iloc[0]["question_text"]).any():
            raise ValueError(f"Question {qid}: nonzero μ must change the question wording.")
        identity = ["miu", "distorted_question"] + (["asset_sha256"] if media else [])
        if media and group.original_asset_sha256.nunique(dropna=False) != 1:
            raise ValueError(f"Question {qid}: original asset changed between variants.")
        if allow_incomplete:
            populated = variants.distorted_question.ne("")
            if media:
                populated &= variants.asset_sha256.ne("")
            completed_variants = variants[populated]
        else:
            completed_variants = variants
        if completed_variants.duplicated(identity).any():
            raise ValueError(f"Question {qid}: duplicate rewrites at one μ level would bias the score.")
    if "distortion_id" not in result:
        indexes = result.groupby(["question_id", "miu"], sort=False).cumcount()
        result["distortion_id"] = [
            f"{qid}_d{idx}_m{_level_token(level)}"
            for qid, idx, level in zip(result["question_id"], indexes, result["miu"])
        ]
    else:
        result["distortion_id"] = result["distortion_id"].map(_text)
        if result["distortion_id"].eq("").any():
            raise ValueError("distortion_id must not be blank.")
    if result.duplicated(["question_id", "miu", "distortion_id"]).any():
        raise ValueError("Duplicate question/miu/distortion_id combinations would distort the score.")
    if "subject" not in result:
        result["subject"] = "Uncategorized"
    result["subject"] = result["subject"].map(_text).replace("", "Uncategorized")
    if result.groupby("question_id")["subject"].nunique().gt(1).any():
        raise ValueError("A question's subject must stay fixed across its variants.")
    if "semantic_review" not in result:
        result["semantic_review"] = "unreviewed"
    result["semantic_review"] = result["semantic_review"].map(_text).str.lower()
    result.loc[result["miu"].eq(0), "semantic_review"] = "baseline"
    if not result["semantic_review"].isin(["baseline", "approved", "rejected", "unreviewed"]).all():
        raise ValueError("semantic_review must be approved, rejected, or unreviewed for variants.")
    if result.loc[result["miu"].ne(0), "semantic_review"].eq("baseline").any():
        raise ValueError("Only μ=0 may have baseline review status.")
    if "trial_index" in result:
        # Validate supplied identity before review or any target request. Never
        # postpone malformed trial detection until the reporting stage.
        from chameleon.core.design import ensure_trial_indices
        result = ensure_trial_indices(result)
    return result


def run_direct_project(
    project_dir,
    model: str,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    provider: str = "openai",
    require_review: bool = False,
):
    """Compatibility entry point; orchestration lives in the shared kernel."""
    from pathlib import Path

    from chameleon.core.project import Project
    from chameleon.kernel import BenchmarkKernel

    project = Project.load(Path(project_dir))
    return BenchmarkKernel(project.project_dir.parent).evaluate(
        project, model=model, provider=provider, base_url=base_url, api_key=api_key,
        progress_callback=progress_callback, require_review=require_review,
    )


def _model_answer(raw: str, options: Dict[str, str], answer_policy: str = "strict") -> str:
    """Compatibility wrapper; historical callers keep strict label parsing."""
    return parse_choice(raw, options, answer_policy).label


def evaluate_dataframe(
    df: pd.DataFrame,
    model: str,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    answer_fn: Optional[Callable[[str, Dict[str, str]], str]] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    provider: str = "openai",
    answer_policy: str = "strict",
) -> pd.DataFrame:
    """Evaluate rows through a provider adapter or Python callable.

    `answer_fn(question, options)` is useful for local Python models and tests.
    An HTTP endpoint gets isolated chat requests with no hidden retry or model
    discovery. API failures have null correctness and block the headline score.
    Invalid model output counts as an incorrect format response, separately
    identified from transport failures. Credentials are never put into results.
    """
    if answer_policy not in ANSWER_POLICIES:
        raise ValueError("answer_policy must be strict or choice.")
    result = validate_benchmark_data(df)
    for column in ("modality", "benchmark_module"):
        if column in result and result[column].ne("text").any():
            raise ValueError("Use BenchmarkKernel.evaluate for media input so assets reach the model.")
    if result["semantic_review"].eq("rejected").any():
        raise ValueError("Remove or repair rejected paraphrases before evaluation.")
    model = _text(model)
    if not model:
        raise ValueError("Provide the target model name.")
    adapter = create_target_adapter(
        model=model, provider=provider, base_url=base_url, api_key=api_key, answer_fn=answer_fn,
    )

    records = []
    try:
        for position, row in result.iterrows():
            options = json.loads(row["options_json"])
            record = {
                "target_model_name": model,
                "target_model_answer": "",
                "raw_model_answer": "",
                "is_correct": None,
                "evaluation_status": "api_error",
                "evaluation_error": "",
                "answer_format_valid": None,
                "answer_parse_status": "not_evaluated",
            }
            try:
                raw = adapter(row["distorted_question"], options)
                if not isinstance(raw, str):
                    raise TypeError("Target adapter must return a string")
                parsed = parse_choice(raw, options, answer_policy)
                answer = parsed.label
                record.update(
                    raw_model_answer=raw,
                    target_model_answer=answer,
                    is_correct=answer == row["answer"],
                    evaluation_status="completed" if answer else "invalid_answer",
                    answer_format_valid=parsed.format_compliant,
                    answer_parse_status=parsed.status,
                )
            except Exception as exc:
                # SDK messages may contain headers/URLs; store only the class name.
                record["evaluation_error"] = type(exc).__name__
            records.append(record)
            if progress_callback is not None:
                progress_callback(position + 1, len(result))
    finally:
        adapter.close()
    for column in records[0]:
        result[column] = [record[column] for record in records]
    result["is_correct"] = pd.array(result["is_correct"], dtype="boolean")
    result["answer_format_valid"] = pd.array(result["answer_format_valid"], dtype="boolean")
    result["answer_policy"] = answer_policy
    result["answer_parser_version"] = ANSWER_PARSER_VERSION
    result["prompt_version"] = PROMPT_VERSION
    result["evaluated_at"] = datetime.now(timezone.utc).isoformat()
    result["response_source"] = "target_evaluation"
    result["adapter"] = adapter.metadata["adapter"]
    result["target_provider"] = adapter.metadata["provider"]
    result["routed_model"] = adapter.metadata.get("routed_model", model)
    result["generation_settings"] = adapter.metadata["generation_settings"]
    result.attrs["run_metadata"] = {**adapter.metadata, "answer_policy": answer_policy,
                                    "answer_parser_version": ANSWER_PARSER_VERSION}
    return result
