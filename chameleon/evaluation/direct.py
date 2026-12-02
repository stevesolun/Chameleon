"""Direct, provider-neutral evaluation of a fixed multiple-choice benchmark.

The target receives question text and choices only. Ground truth never enters
the prompt. Every request is independent; transport failures remain unscored.
"""

import json
import os
import re
from datetime import datetime, timezone
from typing import Callable, Dict, Optional
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

PROMPT_VERSION = "chameleon-single-choice-v1"
SYSTEM_PROMPT = (
    "Answer the multiple-choice question. Select exactly one of the supplied "
    "option labels. Return only that label, without explanation."
)


def _text(value) -> str:
    if value is None or value is pd.NA:
        return ""
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return ""
    return str(value).strip()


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
        normalized[label] = text.strip()
    return normalized


def validate_benchmark_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate structural invariants, not semantic equivalence of paraphrases.

    Each question needs one unchanged μ=0 baseline and at least one nonzero
    level. All questions must cover the same levels. Repeated nonzero variants
    are allowed; scoring averages them before averaging questions.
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
        if result[column].eq("").any():
            row = int(result.index[result[column].eq("")][0]) + 2
            raise ValueError(f"Row {row}: {column} must not be blank.")
    result["answer"] = result["answer"].str.upper()
    result["miu"] = pd.to_numeric(result["miu"], errors="coerce")
    if not (np.isfinite(result["miu"]) & result["miu"].between(0, 1)).all():
        raise ValueError("Every miu must be a finite number between 0 and 1.")
    levels = set(result["miu"])
    if 0.0 not in levels or len(levels) < 2:
        raise ValueError("A robustness benchmark needs μ=0 and at least one nonzero level.")
    result["options_json"] = [
        json.dumps(_options(value, f"Row {i + 2}"), ensure_ascii=False, sort_keys=True)
        for i, value in enumerate(result["options_json"])
    ]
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
        if variants["distorted_question"].eq(group.iloc[0]["question_text"]).any():
            raise ValueError(f"Question {qid}: nonzero μ must change the question wording.")
        if variants.duplicated(["miu", "distorted_question"]).any():
            raise ValueError(f"Question {qid}: duplicate rewrites at one μ level would bias the score.")
    if "distortion_id" not in result:
        indexes = result.groupby(["question_id", "miu"], sort=False).cumcount()
        result["distortion_id"] = [
            f"{qid}_d{idx}_m{level:g}"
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
    return result


def run_direct_project(
    project_dir,
    model: str,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
):
    """Evaluate a project's completed paraphrases and export a direct report."""
    from pathlib import Path
    from uuid import uuid4

    from chameleon.benchmark import write_benchmark_report

    project_dir = Path(project_dir)
    source = project_dir / "distorted_data" / "distortions_complete.csv"
    if not source.is_file():
        raise FileNotFoundError(f"Generate and review paraphrases first. Missing: {source}")
    data = pd.read_csv(source, dtype={"question_id": str}, keep_default_na=False)
    results = evaluate_dataframe(
        data, model=model, base_url=base_url, api_key=api_key,
        progress_callback=progress_callback,
    )
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
    return write_benchmark_report(results, project_dir / "results" / "direct" / run_id)


def validate_endpoint(base_url: Optional[str]) -> Optional[str]:
    if base_url is None:
        return None
    base_url = base_url.strip().rstrip("/")
    parsed = urlsplit(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("base_url must be an http(s) URL, such as http://localhost:11434/v1.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Do not put credentials, query strings, or fragments in base_url.")
    return base_url


def _model_answer(raw: str, options: Dict[str, str]) -> str:
    # A strict format requirement makes ambiguous/multiple answers observable.
    # Accept harmless presentation punctuation without interpreting explanations.
    candidate = raw.strip().upper()
    match = re.fullmatch(r"[\s`*\[\(]*([A-H])[\s`*\]\)\.:]*", candidate)
    return match.group(1) if match and match.group(1) in options else ""


def evaluate_dataframe(
    df: pd.DataFrame,
    model: str,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    answer_fn: Optional[Callable[[str, Dict[str, str]], str]] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> pd.DataFrame:
    """Evaluate each row with an OpenAI-compatible endpoint or Python callable.

    `answer_fn(question, options)` is useful for local Python models and tests.
    An HTTP endpoint gets isolated chat requests with no hidden retry or model
    discovery. API failures have null correctness and block the headline score.
    Invalid model output counts as an incorrect format response, separately
    identified from transport failures. Credentials are never put into results.
    """
    result = validate_benchmark_data(df)
    if result["semantic_review"].eq("rejected").any():
        raise ValueError("Remove or repair rejected paraphrases before evaluation.")
    model = _text(model)
    if not model:
        raise ValueError("Provide the target model name.")
    base_url = validate_endpoint(base_url)
    client = None
    if answer_fn is None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("Install the API client with: pip install 'chameleon-eval[openai]'") from exc
        # A custom server must never receive an unrelated ambient OpenAI secret.
        key = (api_key or "not-required") if base_url else (api_key or os.getenv("OPENAI_API_KEY"))
        if not key:
            raise ValueError("Set OPENAI_API_KEY or supply api_key for the OpenAI endpoint.")
        kwargs = {"api_key": key, "timeout": 60.0, "max_retries": 0}
        if base_url:
            kwargs["base_url"] = base_url
        client = OpenAI(**kwargs)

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
            }
            try:
                if answer_fn is not None:
                    raw = answer_fn(row["distorted_question"], dict(options))
                else:
                    options_text = "\n".join(f"{key}: {value}" for key, value in options.items())
                    response = client.chat.completions.create(
                        model=model,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": f"{row['distorted_question']}\n\n{options_text}"},
                        ],
                    )
                    raw = response.choices[0].message.content or ""
                if not isinstance(raw, str):
                    raise TypeError("Target adapter must return a string")
                answer = _model_answer(raw, options)
                record.update(
                    raw_model_answer=raw,
                    target_model_answer=answer,
                    is_correct=answer == row["answer"],
                    evaluation_status="completed" if answer else "invalid_answer",
                )
            except Exception as exc:
                # SDK messages may contain headers/URLs; store only the class name.
                record["evaluation_error"] = type(exc).__name__
            records.append(record)
            if progress_callback is not None:
                progress_callback(position + 1, len(result))
    finally:
        if client is not None:
            client.close()
    for column in records[0]:
        result[column] = [record[column] for record in records]
    result["is_correct"] = pd.array(result["is_correct"], dtype="boolean")
    result["prompt_version"] = PROMPT_VERSION
    result["evaluated_at"] = datetime.now(timezone.utc).isoformat()
    result["response_source"] = "target_evaluation"
    result["adapter"] = "python-callable" if answer_fn is not None else "openai-compatible"
    result["generation_settings"] = "provider defaults; independent request for every row"
    result.attrs["run_metadata"] = {
        "model": model,
        "adapter": result["adapter"].iloc[0],
        "endpoint": base_url or ("python-callable" if answer_fn is not None else "https://api.openai.com/v1"),
        "prompt_version": PROMPT_VERSION,
        "max_retries": 0,
        "generation_settings": result["generation_settings"].iloc[0],
    }
    return result
