"""Explainable, question-balanced Chameleon Score and portable run reports.

This score is versioned separately from historical row-weighted CRI reports.
It measures performance on the supplied rewrites, not proof of understanding.
"""

import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from chameleon.evaluation.direct import validate_benchmark_data
from chameleon.models.answers import parse_answer, answer_is_correct, REFERENCE_MATCH_RULE
from chameleon.models.usage import FINISH_REASONS, OUTPUT_LIMIT_REASONS
from chameleon.wording import audit_note, wording_audit

SCORE_VERSION = "chameleon-balanced-v1"
REPEATED_SCORE_VERSION = "chameleon-repeated-v2"
FINGERPRINT_VERSION = "chameleon-inputs-v3"
DESIGN_VERSION = "chameleon-experiment-v1"
MEDIA_COLUMNS = [
    "asset_path", "asset_sha256", "original_asset_path", "original_asset_sha256",
    "invariants", "transform", "provenance_json", "generator_provider", "generator_model",
    "question_origin",
]


def _safe_settings(settings):
    """Keep experiment design, never credentials or arbitrary runtime config."""
    if not isinstance(settings, dict):
        raise ValueError("Experiment settings must be a JSON object.")
    allowed = {"axis", "transform", "seed", "parameters", "miu_values", "mu_values", "levels",
               "distortions_per_question", "variants", "modality", "scoring", "mu_generation"}

    def clean(value):
        if isinstance(value, dict):
            return {
                str(key): clean(item) for key, item in value.items()
                if not any(token in str(key).lower() for token in ("secret", "password", "token", "api_key", "credential", "authorization"))
            }
        if isinstance(value, (tuple, list)):
            return [clean(item) for item in value]
        return value

    filtered = {key: clean(value) for key, value in settings.items() if key in allowed}
    if "transport" in settings:
        from chameleon.models.multimodal import normalize_transport_settings
        transport = settings["transport"]
        if not isinstance(transport, dict):
            raise ValueError("Transport settings must be a JSON object.")
        accepted_transport = {"max_asset_bytes", "max_table_chars", "video_fps", "units"}
        filtered["transport"] = normalize_transport_settings({
            key: value for key, value in transport.items() if key in accepted_transport
        })
    # Reject NaN, arbitrary Python objects and other nonportable values.
    return json.loads(json.dumps(filtered, ensure_ascii=False, sort_keys=True, allow_nan=False))


def _design_rows(data):
    """Normalize report coordinates and reject pooling incompatible experiments."""
    result = data.copy()
    if "modality" not in result:
        result["modality"] = result.get("benchmark_module", "text")
    if result["modality"].isna().any() or result["modality"].nunique() != 1:
        raise ValueError("Summarize one modality per run; do not pool different modality benchmarks.")
    modality = str(result["modality"].iloc[0])
    if modality not in {"text", "image", "audio", "video", "time_series", "sensor"}:
        raise ValueError("Unknown benchmark modality: " + modality)
    if "benchmark_module" in result and not result["benchmark_module"].eq(modality).all():
        raise ValueError("benchmark_module and modality must agree.")
    if "question_mu" not in result:
        result["question_mu"] = result["miu"]
    if "media_mu" not in result:
        result["media_mu"] = 0.0
    for column in ("question_mu", "media_mu"):
        try:
            result[column] = result[column].map(float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Every {column} must be finite and in [0, 1].") from exc
        if not (np.isfinite(result[column]) & result[column].between(0, 1)).all():
            raise ValueError(f"Every {column} must be finite and in [0, 1].")
    expected_axis = np.select(
        [result.question_mu.gt(0) & result.media_mu.gt(0), result.question_mu.gt(0), result.media_mu.gt(0)],
        ["joint", "question", "media"], default="baseline",
    )
    if "axis" not in result:
        result["axis"] = expected_axis
    if not result["axis"].eq(expected_axis).all():
        raise ValueError("The perturbation axis must match question_mu and media_mu.")
    if not result["miu"].eq(result[["question_mu", "media_mu"]].max(axis=1)).all():
        raise ValueError("miu must equal the common sweep strength max(question_mu, media_mu).")
    variants = result[result.miu.ne(0)]
    if variants["axis"].nunique() != 1:
        raise ValueError("Summarize one perturbation axis per run; compare question, media, and joint runs separately.")
    if modality == "text" and variants["axis"].iloc[0] != "question":
        raise ValueError("Text benchmarks use question perturbations only.")
    # These runs implement a common μ sweep, not an unlabeled factorial design.
    joint = result[result.axis.eq("joint")]
    if not joint.question_mu.eq(joint.media_mu).all():
        raise ValueError("Joint runs require equal question_mu and media_mu at each sweep level.")
    settings = result.attrs.get("experiment_settings")
    if settings is not None:
        encoded = json.dumps(_safe_settings(settings), sort_keys=True, ensure_ascii=False, allow_nan=False)
        if "experiment_settings_json" in result and not result["experiment_settings_json"].eq(encoded).all():
            raise ValueError("Stored experiment settings disagree with this run's settings.")
        result["experiment_settings_json"] = encoded
    if "experiment_settings_json" in result:
        canonical = []
        for value in result["experiment_settings_json"]:
            try:
                canonical.append(json.dumps(_safe_settings(json.loads(value)), sort_keys=True, ensure_ascii=False, allow_nan=False))
            except (TypeError, json.JSONDecodeError) as exc:
                raise ValueError("experiment_settings_json must contain a JSON object.") from exc
        if len(set(canonical)) != 1:
            raise ValueError("Summarize one experiment configuration per run.")
        result["experiment_settings_json"] = canonical
    return result


def _experimental_design(data):
    variants = data[data.miu.ne(0)]
    design = {
        "version": DESIGN_VERSION,
        "modality": str(data.modality.iloc[0]),
        "axis": str(variants.axis.iloc[0]),
        "question_mu_levels": sorted(float(value) for value in data.question_mu.unique()),
        "media_mu_levels": sorted(float(value) for value in data.media_mu.unique()),
        "transforms": sorted(str(value) for value in variants.get("transform", pd.Series(dtype=str)).dropna().unique() if str(value).strip()),
        "coordinate_policy": "one common μ sweep; joint question_mu equals media_mu",
    }
    if "experiment_settings_json" in data:
        design["settings"] = json.loads(data.experiment_settings_json.iloc[0])
    if "generator_provider" in variants or "generator_model" in variants:
        generators = set()
        for _, row in variants.iterrows():
            provider, model = row.get("generator_provider", ""), row.get("generator_model", "")
            provider = "not recorded" if pd.isna(provider) or not str(provider).strip() else str(provider)
            model = "not recorded" if pd.isna(model) or not str(model).strip() else str(model)
            generators.add((provider, model))
        design["observed_generators"] = [{"provider": provider, "model": model} for provider, model in sorted(generators)]
    if "question_origin" in variants:
        origins = variants.question_origin.fillna("").astype(str).replace("", "not recorded")
        design["question_origins"] = {str(origin): int(count) for origin, count in origins.value_counts().items()}
    return design


def _condition_summary(data):
    records = []
    for (axis, question_mu, media_mu, miu), rows in data.groupby(["axis", "question_mu", "media_mu", "miu"], sort=True):
        completed = int(rows.is_correct.notna().sum())
        accuracy = None
        if completed == len(rows) and not rows.semantic_review.eq("rejected").any():
            accuracy = float(rows.assign(_correct=rows.is_correct.astype(float)).groupby("question_id")._correct.mean().mean())
        records.append({
            "axis": str(axis), "question_mu": float(question_mu), "media_mu": float(media_mu),
            "miu": float(miu), "accuracy": accuracy, "question_count": int(rows.question_id.nunique()),
            "completed": completed, "expected": len(rows),
        })
    return sorted(records, key=lambda item: (item["miu"], item["axis"]))


def _scoring_settings(data):
    from chameleon.core.design import normalize_scoring
    settings = json.loads(data.experiment_settings_json.iloc[0]) if "experiment_settings_json" in data else {}
    configured = settings.get("scoring")
    scoring = normalize_scoring(configured)
    if "answer_policy" in data:
        policies = data.answer_policy.drop_duplicates().tolist()
        if len(policies) != 1:
            raise ValueError("Summarize one answer policy per run.")
        if configured is not None and policies[0] != scoring["answer_policy"]:
            raise ValueError("Recorded answer policy disagrees with this run's scoring settings.")
        scoring = normalize_scoring({**scoring, "answer_policy": policies[0]})
    # Project settings normalize a missing historical scoring block before the
    # evaluation reaches this module. Version the numerical semantics, not
    # whether equivalent defaults happened to be written into the run config.
    legacy = scoring == {
        "aggregation": "mean", "weighting": "severity", "answer_policy": "strict",
    }
    return scoring, legacy


def _trial_matrices(data, levels, *, require_trials=False):
    """Keep explicit trial assignments fixed when resampling original questions."""
    matrices = {}
    question_ids = sorted(data.question_id.unique())
    has_trials = "trial_index" in data
    if require_trials and not has_trials:
        raise ValueError("Trial-median scoring requires saved trial_index values. Save/import the variants through the kernel before evaluating.")
    if has_trials:
        indexes = pd.to_numeric(data.trial_index, errors="coerce")
        if not (np.isfinite(indexes) & indexes.ge(0) & indexes.eq(np.floor(indexes))).all():
            raise ValueError("Every trial_index must be a nonnegative integer.")
        if not indexes[data.miu.eq(0)].eq(0).all() or not indexes[data.miu.gt(0)].ge(1).all():
            raise ValueError("Baseline trial_index is 0; nonzero μ trials start at 1.")
        data = data.assign(trial_index=indexes.astype(int))
        if data.duplicated(["question_id", "miu", "trial_index"]).any():
            raise ValueError("Each question/μ/trial_index combination must be unique.")
    for level, rows in data.groupby("miu", sort=True):
        if level == 0:
            matrix = rows.set_index("question_id")["is_correct"].reindex(question_ids).to_numpy(dtype=float, na_value=np.nan)[:, None]
            matrices[level] = (matrix, [0])
        elif has_trials:
            matrix = rows.assign(_correct=rows.is_correct.astype("Float64")).pivot(
                index="question_id", columns="trial_index", values="_correct",
            ).reindex(index=question_ids)
            labels = [int(value) for value in matrix.columns]
            counts = rows.groupby("question_id").trial_index.nunique()
            rectangular = (counts.eq(len(labels)).all() and len(counts) == len(question_ids)
                           and labels == list(range(1, len(labels) + 1)))
            if not rectangular:
                if require_trials:
                    raise ValueError("Trial-median scoring requires the same complete trial_index set 1..N for every question at each μ.")
                continue
            matrices[level] = (matrix.to_numpy(dtype=float, na_value=np.nan), labels)
    return question_ids, matrices


def _level_reducer(matrix, aggregation, counts=None):
    """Aggregate a complete questions × trials matrix using a named rule."""
    if counts is None:
        counts = np.ones(matrix.shape[0], dtype=float)
    denominator = float(counts.sum())
    if aggregation == "question_median":
        return float(np.dot(counts, np.median(matrix, axis=1)) / denominator)
    trial_accuracies = np.dot(counts, matrix) / denominator
    return float(np.median(trial_accuracies) if aggregation == "trial_median" else trial_accuracies.mean())


def _level_details(data, levels, weights, scoring, matrices):
    details = []
    level_weights = dict(zip(levels, weights))
    for level, rows in data.groupby("miu", sort=True):
        weight = level_weights[level]
        completed = int(rows.is_correct.notna().sum())
        ready = completed == len(rows) and not rows.semantic_review.eq("rejected").any()
        counts = rows.groupby("question_id").size()
        trial_count = int(counts.iloc[0]) if counts.nunique() == 1 else None
        mean_accuracy = question_median = median_accuracy = selected = None
        trials = []
        if ready:
            values = rows.assign(_correct=rows.is_correct.astype(float))
            mean_accuracy = float(values.groupby("question_id")._correct.mean().mean())
            question_median = float(values.groupby("question_id")._correct.median().mean())
            selected = mean_accuracy if scoring["aggregation"] == "mean" else question_median
        if level in matrices:
            matrix, labels = matrices[level]
            for position, label in enumerate(labels):
                values = matrix[:, position]
                observed = int(np.isfinite(values).sum())
                trial_ready = observed == len(values) and not rows.semantic_review.eq("rejected").any()
                trials.append({"trial_index": label, "accuracy": float(values.mean()) if trial_ready else None,
                               "correct": int(np.nansum(values)), "completed": observed, "expected": len(values)})
            if ready:
                median_accuracy = float(np.median(matrix.mean(axis=0)))
                selected = _level_reducer(matrix, scoring["aggregation"])
        correct = int(rows.is_correct.fillna(False).sum())
        formatting = _format_summary(rows)
        details.append({
            "miu": level, "accuracy": selected, "mean_accuracy": mean_accuracy,
            "median_accuracy": median_accuracy, "question_median_accuracy": question_median,
            "question_count": int(rows.question_id.nunique()), "trial_count": trial_count,
            "variants_per_question": 1 if level == 0 else trial_count,
            "completed": completed, "expected": len(rows), "correct": correct,
            "incorrect": completed - correct, "invalid_answers": int(rows.evaluation_status.eq("invalid_answer").sum()),
            "request_errors": len(rows) - completed, "weight": float(weight),
            "weighted_contribution": None if selected is None else 100 * float(weight) * selected,
            "format_compliant": formatting["compliant"], "format_completed": formatting["completed"],
            "format_fraction": formatting["fraction"], "correct_noncompliant": formatting["scored_correct_noncompliant"],
            "trials": trials,
        })
    return details


def _format_summary(data):
    if "question_type" in data:
        data = data[data.question_type.eq("multiple_choice")]
    if "answer_format_valid" not in data:
        return {"compliant": None, "completed": int(data.is_correct.notna().sum()),
                "fraction": None, "scored_correct_noncompliant": None}
    flags = pd.array(data.answer_format_valid.map(_correctness), dtype="boolean")
    completed = data.is_correct.notna().to_numpy()
    available = completed & pd.notna(flags)
    compliant = int(np.asarray(flags.fillna(False), dtype=bool)[available].sum())
    total = int(available.sum())
    content_correct = np.asarray(data.is_correct.fillna(False), dtype=bool)
    noncompliant_correct = int((available & ~np.asarray(flags.fillna(False), dtype=bool) & content_correct).sum())
    return {"compliant": compliant, "completed": total, "fraction": compliant / total if total else None,
            "scored_correct_noncompliant": noncompliant_correct}


def _response_diagnostics(data):
    """Count paired observations, independently of the selected score reducer."""
    baseline = data.loc[data.miu.eq(0)].set_index("question_id")["is_correct"]
    pairs = []
    for level, rows in data[data.miu.gt(0)].groupby("miu", sort=True):
        before = rows.question_id.map(baseline).astype("boolean")
        after = rows.is_correct
        pairs.append({
            "miu": float(level),
            "retained": int((before & after).sum()),
            "lost": int((before & ~after).sum()),
            "recovered": int((~before & after).sum()),
            "both_incorrect": int((~before & ~after).sum()),
            "unpaired": int((before.isna() | after.isna()).sum()),
        })
    limited = data.finish_reason.isin(OUTPUT_LIMIT_REASONS)
    return {
        "finish_reason_reported": int(data.finish_reason.ne("").sum()),
        "output_limited": int(limited.sum()),
        "invalid_output_limited": int((limited & data.evaluation_status.eq("invalid_answer")).sum()),
        "by_mu": pairs,
    }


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
    data = _design_rows(validate_benchmark_data(df))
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
    if "finish_reason" not in data:
        data["finish_reason"] = ""
    else:
        data["finish_reason"] = data.finish_reason.where(
            data.is_correct.notna() & data.finish_reason.isin(FINISH_REASONS), "")
    if "answer_format_valid" in data and _scoring_settings(data)[0]["answer_policy"] == "strict":
        format_valid = data.answer_format_valid.map(_correctness)
        if (data.question_type.eq("multiple_choice") & data.evaluation_status.eq("completed") & format_valid.eq(False)).any():
            raise ValueError("Strict answer policy cannot mark a noncompliant answer format as completed; use invalid_answer.")
    for _, row in data[data["is_correct"].notna()].iterrows():
        if row["evaluation_status"] == "invalid_answer":
            if bool(row["is_correct"]):
                raise ValueError("An invalid model response cannot be marked correct.")
        elif row["evaluation_status"] == "completed":
            parsed = parse_answer(row["target_model_answer"], json.loads(row["options_json"]), row["question_type"])
            if not parsed.valid:
                raise ValueError("Completed rows need a valid target_model_answer; use invalid_answer for invalid or empty responses.")
            if bool(row["is_correct"]) != answer_is_correct(parsed, row["answer"], row["question_type"]):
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
            kind = "empty_reference_response" if row.question_type == "reference_answer" else "invalid_answer_format"
        elif row["miu"] == 0:
            kind = "baseline_wrong"
        elif pd.isna(base["is_correct"]):
            kind = "rewrite_wrong_baseline_unavailable"
        elif bool(base["is_correct"]):
            kind = "correct_at_baseline_wrong_after_rewrite"
        else:
            kind = "wrong_at_baseline_and_rewrite"
        if row["modality"] != "text":
            kind = kind.replace("rewrite", "perturbation")
        record = {
            "question_id": row["question_id"],
            "question_type": row["question_type"],
            "subject": row["subject"],
            "miu": float(row["miu"]),
            "mu": float(row["miu"]),
            "distortion_id": row["distortion_id"],
            "is_correct": row["is_correct"],
            "evaluation_status": row["evaluation_status"],
            "finish_reason": row["finish_reason"],
            "failure_type": kind,
            "original_question": row["question_text"],
            "distorted_question": row["distorted_question"],
            "options_json": row["options_json"],
            "correct_answer": row["answer"],
            "expected_answer": row["answer"],
            "baseline_model_answer": base["target_model_answer"],
            "model_answer": row["target_model_answer"],
            "raw_model_answer": row["raw_model_answer"],
            "evaluation_error": row["evaluation_error"],
            "semantic_review": row["semantic_review"],
            "modality": row["modality"], "axis": row["axis"],
            "question_mu": float(row["question_mu"]), "media_mu": float(row["media_mu"]),
        }
        for column in MEDIA_COLUMNS + ["trial_index", "answer_policy", "answer_format_valid", "answer_parse_status", "answer_parser_version"]:
            if column in data:
                record[column] = row[column]
        records.append(record)
    columns = [
        "question_id", "question_type", "subject", "miu", "mu", "distortion_id", "is_correct", "evaluation_status", "failure_type",
        "original_question", "distorted_question", "options_json", "correct_answer", "expected_answer",
        "baseline_model_answer", "model_answer", "raw_model_answer", "evaluation_error", "finish_reason",
        "semantic_review", "modality", "axis", "question_mu", "media_mu",
    ]
    columns += [column for column in MEDIA_COLUMNS + ["trial_index", "answer_policy", "answer_format_valid", "answer_parse_status", "answer_parser_version"] if column in data]
    return pd.DataFrame.from_records(records, columns=columns)


def _score_percent(value):
    """Remove only floating-point residue at the exact score endpoints."""
    value = float(value)
    if abs(value) < 1e-12:
        return 0.0
    if abs(value - 100) < 1e-12:
        return 100.0
    return value


def summarize_results(df: pd.DataFrame, bootstrap_samples: int = 1000, seed: int = 42) -> Dict[str, Any]:
    """Calculate an auditable score with explicit repetitions and aggregation.

    Baseline is sampled once per question. Each nonzero level can have N saved
    trials. Missing requests withhold the overall score; complete levels still
    expose their own calculations. The bootstrap resamples whole questions and
    recomputes the chosen reducer, including its nonlinearity for trial medians.
    """
    if isinstance(bootstrap_samples, bool) or not isinstance(bootstrap_samples, int) or bootstrap_samples < 100:
        raise ValueError("bootstrap_samples must be an integer of at least 100.")
    data = _results(df)
    scoring, legacy = _scoring_settings(data)
    levels = sorted(float(value) for value in data["miu"].unique())
    weights = np.exp(2 * np.asarray(levels)) if scoring["weighting"] == "severity" else np.ones(len(levels))
    weights /= weights.sum()
    question_ids, matrices = _trial_matrices(data, levels, require_trials=scoring["aggregation"] == "trial_median")
    if "trial_index" in data:
        # The same integer slots may arrive as CSV strings, floats or integers.
        # Their representation must not change the experiment fingerprint.
        data["trial_index"] = pd.to_numeric(data.trial_index).astype(int)
    if scoring["aggregation"] == "trial_median" and "experiment_settings_json" in data:
        settings = json.loads(data.experiment_settings_json.iloc[0])
        configured_levels = next((settings[key] for key in ("levels", "miu_values", "mu_values") if key in settings), None)
        if configured_levels is not None:
            from chameleon.core.design import parse_mu_levels
            if levels != parse_mu_levels(configured_levels):
                raise ValueError("Recorded μ levels do not match the configured experiment grid.")
        configured_n = settings.get("variants", settings.get("distortions_per_question"))
        if configured_n is not None and any(len(matrices[level][1]) != configured_n for level in levels if level > 0):
            raise ValueError("Recorded trial count does not match configured variants per nonzero μ.")
    count = len(data)
    completed = int(data["is_correct"].notna().sum())
    variants = data[data["miu"].ne(0)]
    approved = int(variants["semantic_review"].eq("approved").sum())
    rejected = int(variants["semantic_review"].eq("rejected").sum())
    fingerprint_columns = [
        "question_id", "question_type", "question_text", "options_json", "answer",
        "distorted_question", "distortion_id", "miu",
    ]
    if data.modality.iloc[0] != "text":
        fingerprint_columns += [
            column for column in ["modality", "axis", "question_mu", "media_mu", "asset_sha256",
                                  "original_asset_sha256", "invariants", "transform", "provenance_json"]
            if column in data
        ]
    fingerprint_columns += [column for column in ("generator_provider", "generator_model", "question_origin", "trial_index") if column in data]
    canonical = data[fingerprint_columns].sort_values(["question_id", "miu", "distortion_id"])
    canonical = canonical.astype(object).where(pd.notna(canonical), None)
    # Python JSON preserves round-trippable floats; pandas' 15-digit JSON can
    # collapse distinct user-specified μ coordinates into the same fingerprint.
    fingerprint = json.dumps(canonical.to_dict(orient="records"), ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False,
                             default=lambda value: value.item() if isinstance(value, np.generic) else str(value))
    design = _experimental_design(data)
    design["scoring"] = scoring
    design["fingerprint_version"] = FINGERPRINT_VERSION
    design["question_types"] = sorted(data.question_type.unique())
    if data.question_type.eq("reference_answer").any():
        design["reference_answer_match_rule"] = REFERENCE_MATCH_RULE
    if "trial_index_source" in data:
        design["trial_assignments"] = sorted(str(value) for value in data.trial_index_source.dropna().unique())
    if "answer_parser_version" in data:
        versions = data.answer_parser_version.drop_duplicates().tolist()
        if len(versions) != 1:
            raise ValueError("Summarize one answer parser version per run.")
        design["answer_parser_version"] = str(versions[0])
    dataset_sha256 = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()
    experiment_payload = json.dumps({"dataset_sha256": dataset_sha256, "design": design}, sort_keys=True,
                                    ensure_ascii=False, allow_nan=False)
    warnings = [
        "The score measures correctness under the supplied perturbations, not proof of understanding.",
        "Compare runs only with matching dataset and experiment fingerprints, scoring version, aggregation, answer policy, prompt, and model generation settings.",
        "μ is requested distortion intensity within this transform configuration; equal μ does not mean equal difficulty across modalities or transforms.",
    ]
    if data.question_type.eq("reference_answer").any():
        warnings.append("Reference answers use normalized exact text matching, not semantic grading; equivalent wording, units or explanations can be marked incorrect.")
    if design["modality"] != "text":
        warnings += [
            "Media transformations may alter answer-relevant evidence. Task-aware semantic review is required; structural validation does not prove semantic equivalence.",
            "A report preserves asset hashes and provenance but does not re-open or re-validate the local media files.",
        ]
    if approved != len(variants):
        warnings.append("Some variants lack semantic review approval; treat the score as provisional.")
    if len(question_ids) == 1:
        warnings.append("One original question cannot measure variation across questions. Use this run to check the workflow.")
    elif len(question_ids) < 30:
        warnings.append("This is a small question sample; confidence intervals may be unstable or degenerate.")
    if completed != count:
        warnings.append("No headline score: failed or missing target requests leave incomplete coverage.")
    if rejected:
        warnings.append("No headline score: rejected variants remain in the run.")
    demo_dataset = "data_source" in data and data["data_source"].astype(str).eq("synthetic_demo").any()
    synthetic = demo_dataset and ("response_source" not in data or data["response_source"].ne("target_evaluation").any())
    if synthetic:
        warnings.insert(0, "SYNTHETIC DEMO: these fixture answers are not evidence of real model performance.")
    elif demo_dataset:
        warnings.insert(0, "This run re-evaluates the demonstration question set; its small curated sample is not representative of a domain.")
    failures = _failure_rows(data)
    level_details = _level_details(data, levels, weights, scoring, matrices)
    counts = variants.groupby(["question_id", "miu"]).size()
    n = int(counts.iloc[0]) if counts.nunique() == 1 else None
    q, m = len(question_ids), len(levels) - 1
    plan = {"questions": q, "nonzero_mu_count": m, "variants_per_nonzero_mu": n,
            "baseline_requests": q, "distorted_requests": count - q, "total_requests": count,
            "formula": "Q * (1 + M * N)" if n is not None else "Q + sum of per-question nonzero variant counts",
            "substitution": f"{q} * (1 + {m} * {n}) = {count}" if n is not None else f"{q} + {count - q} = {count}"}
    reducer_formulas = {
        "trial_median": "A(mu,t) = sum_q(correct(q,mu,t)) / Q; S(mu) = median_t(A(mu,t))",
        "mean": "S(mu) = mean_q(mean_variants(correct(q,mu,variant)))",
        "question_median": "S(mu) = mean_q(median_variants(correct(q,mu,variant)))",
    }
    weight_formula = "w(mu) = 1 / (M + 1)" if scoring["weighting"] == "uniform" else "w(mu) = exp(2*mu) / sum_levels(exp(2*mu))"
    formula = "100 * sum_mu(w(mu) * S(mu))"
    summary = {
        "score_version": SCORE_VERSION if legacy else REPEATED_SCORE_VERSION,
        "fingerprint_version": FINGERPRINT_VERSION, "scoring": scoring,
        "model": str(data["target_model_name"].iloc[0]),
        "dataset_sha256": dataset_sha256,
        "experiment_sha256": hashlib.sha256(experiment_payload.encode("utf-8")).hexdigest(),
        "experimental_design": design, "synthetic_demo": bool(synthetic), "demo_dataset": bool(demo_dataset),
        "question_count": q, "row_count": count, "sample_plan": plan, "miu_levels": levels,
        "weights": [{"miu": level, "weight": float(weight)} for level, weight in zip(levels, weights)],
        "formula": formula, "calculation": {"per_mu": reducer_formulas[scoring["aggregation"]],
            "weights": weight_formula, "final": formula, "baseline": "S(0) = mean_q(correct(q,0)); one baseline response per question",
            "median_tie": "For an even number of trials, median is the arithmetic mean of the two central trial accuracies."},
        "chameleon_score": None, "confidence_interval_95": None,
        "bootstrap": {"unit": "original question (all associated variants kept together)",
            "method": "percentile; recompute the configured level reducer in each resample",
            "samples": bootstrap_samples, "seed": seed,
            "scope": "question-sampling uncertainty on this fixed dataset; not model or paraphrase-generation randomness"},
        "coverage": {"completed": completed, "expected": count, "fraction": completed / count},
        "semantic_review": {"approved": approved, "expected": len(variants), "rejected": rejected},
        "answer_format": _format_summary(data),
        "response_diagnostics": _response_diagnostics(data),
        "question_types": {str(kind): int(rows.question_id.nunique()) for kind, rows in data.groupby("question_type")},
        "answer_rules": {"multiple_choice": scoring["answer_policy"], "reference_answer": REFERENCE_MATCH_RULE},
        "status": "incomplete" if completed != count else ("rejected_paraphrases" if rejected else "complete"),
        "baseline_accuracy": level_details[0]["mean_accuracy"],
        "answer_retention_on_baseline_correct": None, "answer_agreement_with_baseline": None,
        "accuracy_by_miu": level_details, "accuracy_by_condition": _condition_summary(data),
        "score_by_subject": [],
        "failure_counts": {str(key): int(value) for key, value in failures["failure_type"].value_counts().items()},
        "warnings": warnings,
    }
    for condition, detail in zip(summary["accuracy_by_condition"], level_details):
        condition["accuracy"] = detail["accuracy"]
        condition["mean_accuracy"] = detail["mean_accuracy"]
        condition["median_accuracy"] = detail["median_accuracy"]
    audit = wording_audit(data)
    if audit:
        summary["wording_audit"] = audit
    if completed != count or rejected:
        return summary
    values = data.assign(_correct=data["is_correct"].astype(float))
    mean_matrix = values.groupby(["question_id", "miu"])["_correct"].mean().unstack().reindex(index=question_ids, columns=levels)
    if mean_matrix.isna().any().any():
        raise ValueError("Every original question must have evaluated results at every level.")
    score = float(sum(item["weighted_contribution"] for item in level_details))
    rng = np.random.default_rng(seed)
    if q == 1:
        # Resampling one cluster always reproduces the point estimate.
        bootstrap_samples = 0
        summary["bootstrap"].update(samples=0, reason="Only one original question.")
    if scoring["aggregation"] == "trial_median":
        # Bound temporary storage: resample counts, not a bootstrap×Q×M×N tensor.
        bootstrap_scores = []
        for _ in range(bootstrap_samples):
            counts_sample = np.bincount(rng.integers(0, q, size=q), minlength=q)
            bootstrap_scores.append(100 * sum(float(weight) * _level_reducer(matrices[level][0], "trial_median", counts_sample)
                                              for level, weight in zip(levels, weights)))
    else:
        reducer = "median" if scoring["aggregation"] == "question_median" else "mean"
        balanced = values.groupby(["question_id", "miu"])["_correct"].agg(reducer).unstack().reindex(index=question_ids, columns=levels)
        question_scores = balanced.to_numpy(dtype=float).dot(weights) * 100
        bootstrap_scores = [rng.choice(question_scores, size=q, replace=True).mean() for _ in range(bootstrap_samples)]
    summary["chameleon_score"] = _score_percent(score)
    if bootstrap_scores:
        interval = np.quantile(bootstrap_scores, [0.025, 0.975])
        summary["confidence_interval_95"] = [_score_percent(interval[0]), _score_percent(interval[1])]
    correct_at_baseline = mean_matrix[0.0].eq(1)
    if correct_at_baseline.any():
        summary["answer_retention_on_baseline_correct"] = float(
            mean_matrix.loc[correct_at_baseline, [level for level in levels if level > 0]].mean(axis=1).mean())
    baseline_answers = data[data["miu"].eq(0)].set_index("question_id")["target_model_answer"]
    nonzero = data[data["miu"].ne(0)].copy()
    baseline_labels = nonzero["question_id"].map(baseline_answers)
    nonzero["_agrees"] = (nonzero["target_model_answer"].eq(baseline_labels) & nonzero["target_model_answer"].ne("")
                           & nonzero["evaluation_status"].eq("completed"))
    summary["answer_agreement_with_baseline"] = float(
        nonzero.groupby(["question_id", "miu"])["_agrees"].mean().groupby("question_id").mean().mean())
    subjects = values.groupby("question_id")["subject"].first().reindex(question_ids)
    for subject in sorted(subjects.unique()):
        mask = subjects.eq(subject).to_numpy()
        if scoring["aggregation"] == "trial_median":
            subject_score = 100 * sum(float(weight) * _level_reducer(matrices[level][0][mask], "trial_median")
                                      for level, weight in zip(levels, weights))
        else:
            subject_score = float(question_scores[mask].mean())
        summary["score_by_subject"].append({"subject": str(subject), "chameleon_score": _score_percent(subject_score), "question_count": int(mask.sum())})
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


def _accounting_table(summary):
    """Distinguish partial provider telemetry from a measured zero charge."""
    usage = summary.get("usage") or {}
    coverage = summary.get("usage_coverage") or {}
    cost = summary.get("cost") or {}
    attempts = coverage.get("requests", "unknown")
    lines = ["| Target evaluation | Amount | Attempts with data |", "|---|---:|---:|"]
    for key, label in (("input_tokens", "Input tokens"), ("output_tokens", "Output tokens"),
                       ("total_tokens", "Total tokens"), ("cache_read_tokens", "Cache reads"),
                       ("cache_write_tokens", "Cache writes"), ("reasoning_tokens", "Reasoning tokens")):
        value = usage.get(key)
        if value is None and key not in ("input_tokens", "output_tokens", "total_tokens"):
            continue
        amount = "Unknown" if value is None else f"{value:,}"
        lines.append(f"| {label} | {amount} | {coverage.get(key, 'unknown')} / {attempts} |")
    for kind, label in (("reported", "Provider charge"), ("estimated", "Estimated cost")):
        value = cost.get(kind + "_usd")
        amount = "Unknown" if value is None else f"USD {value:,.8f}"
        lines.append(f"| {label} | {amount} | {cost.get(kind + '_requests', 'unknown')} / {attempts} |")
    return lines


def explain_responses(summary):
    """Separate pooled answer counts from the weighted per-level score."""
    levels = summary.get("accuracy_by_miu") or []
    if not levels or any("correct" not in row or "completed" not in row for row in levels):
        return ""
    correct = sum(row["correct"] for row in levels)
    completed = sum(row["completed"] for row in levels)
    if not completed:
        return "No completed responses to score."
    parts = [f"Raw accuracy across completed responses is {correct}/{completed} ({correct / completed:.1%})."]
    invalid = sum(row.get("invalid_answers", 0) for row in levels)
    diagnostics = summary.get("response_diagnostics") or {}
    if invalid:
        parts.append(f"{invalid} of {completed} responses could not be parsed and counted as incorrect. "
                     f"Other incorrect answers: {completed - correct - invalid}.")
    reported = diagnostics.get("finish_reason_reported", 0)
    if diagnostics.get("output_limited"):
        parts.append(f"The provider reported {diagnostics['output_limited']} output cutoffs "
                     f"among {reported} replies with a finish reason. "
                     f"Unparseable replies among those cutoffs: {diagnostics['invalid_output_limited']}.")
    if invalid and reported < completed:
        parts.append(f"Finish reasons are missing for {completed - reported} replies. Token counts alone cannot confirm truncation.")
    score = summary.get("chameleon_score")
    if score is not None and abs(score - 100 * correct / completed) > 0.005:
        method = summary.get("scoring", {}).get("aggregation")
        if method == "trial_median" and score in (0, 100) and all(
                row.get("accuracy") == score / 100 for row in levels):
            parts.append(f"Every μ had a trial median of {score:.0f}%, so the weighted score is {score:.2f}/100.")
        else:
            reducer = {"trial_median": "trial medians", "question_median": "means of question medians",
                       "mean": "mean accuracies"}.get(method, "accuracies")
            parts.append(f"The Chameleon Score weights the per-μ {reducer}. Raw accuracy counts each response equally.")
    if score is not None and summary.get("question_count") == 1:
        parts.append("A 95% confidence interval is unavailable with one original question.")
    return " ".join(parts)


PAIR_LABELS = {
    "miu": "μ", "retained": "Stayed correct", "lost": "Correct to wrong",
    "recovered": "Wrong to correct", "both_incorrect": "Both wrong", "unpaired": "Unpaired",
}
PAIR_NOTE = ("Each variant is paired with its original answer. Invalid replies count as wrong. "
             "A missing response on either side leaves the pair unpaired. These counts do not change the score.")


def write_benchmark_report(df: pd.DataFrame, output_dir) -> Dict[str, Path]:
    """Write a portable, auditable report without storing runtime credentials."""
    data = _results(df)
    summary = summarize_results(data)
    metadata = df.attrs.get("run_metadata", {})
    summary["run_metadata"] = {
        key: metadata[key]
        for key in ["model", "provider", "adapter", "routed_model", "prompt_version", "max_retries", "generation_settings",
                    "answer_policy", "answer_parser_version",
                    "endpoint", "modality", "input_representation", "transport", "video_sampling", "video_fps",
                    "max_asset_bytes", "max_table_chars"]
        if key in metadata
    }
    # Column-level provenance survives exporting/reloading the results CSV.
    for key in ["prompt_version", "adapter", "target_provider", "routed_model", "benchmark_module", "generation_settings", "evaluated_at",
                "input_representation", "transport", "video_sampling", "video_fps", "max_asset_bytes", "max_table_chars",
                "answer_policy", "answer_parser_version"]:
        if key in data and data[key].nunique(dropna=False) == 1:
            metadata_key = "provider" if key == "target_provider" else key
            summary["run_metadata"][metadata_key] = str(data[key].iloc[0])
    execution = df.attrs.get("execution")
    if execution:
        from chameleon.runs import _public
        summary["execution"] = _public(execution)
        for field in ("usage", "usage_coverage", "usage_sources", "cost"):
            summary[field] = summary["execution"].get(field)
    summary["created_at"] = datetime.now(timezone.utc).isoformat()
    failures = _failure_rows(data)
    score = summary["chameleon_score"]
    label = "Withheld: incomplete or rejected data" if score is None else f"{score:.2f} / 100"
    lines = [
        "# Chameleon Benchmark Report", "",
        f"**Chameleon Score: {label}**", "",
        explain_responses(summary), "",
        "| Original questions | Completed requests | Correct | Incorrect | Unanswered |",
        "|---:|---:|---:|---:|---:|",
        f"| {summary['question_count']:,} | {summary['coverage']['completed']:,} / {summary['coverage']['expected']:,} "
        f"| {int(data.is_correct.sum()):,} | {int(data.is_correct.eq(False).sum()):,} | {int(data.is_correct.isna().sum()):,} |", "",
        f"Model: {_md(summary['model'])}  ",
        f"Provider: {_md(summary['run_metadata'].get('provider', 'not recorded'))}  ",
        f"Modality: {_md(summary['experimental_design']['modality'])}. Perturbation axis: {_md(summary['experimental_design']['axis'])}.  ",
        f"Scoring version: `{summary['score_version']}`  ",
        f"Dataset fingerprint: `{summary['dataset_sha256']}`  ",
        f"Experiment fingerprint: `{summary['experiment_sha256']}`", "",
        f"Coverage: {summary['coverage']['completed']} / {summary['coverage']['expected']} requests.",
        f"Original questions: {summary['question_count']}. μ levels: {', '.join(map(str, summary['miu_levels']))}.",
        f"Reviewer-approved variants: {summary['semantic_review']['approved']} / {summary['semantic_review']['expected']}.", "",
    ]
    if execution:
        lines += ["## Execution and request accounting", "",
                  f"Run `{execution['run_id']}` · **{execution['status']}** · {execution['resume_count']} resumes · "
                  f"{execution['skipped_completed']} reused responses · {execution.get('request_seconds', 0):.3f} seconds across attempts.", "",
                  *_accounting_table(summary), "",
                  "The table covers target requests, including retries. Generation and connection probes are recorded separately. "
                  "Totals cover only attempts with data. Price estimates use measured tokens at base rates without cache discounts. "
                  "Keep estimates separate from provider charges.", "",
                  "See `events.jsonl` for request history and `inputs.csv` for the fixed inputs. "
                  "If a request reached the provider before its response was saved, resuming can repeat that request.", ""]
    plan = summary["sample_plan"]
    lines += ["## Sample counts", "",
        f"Target requests per model: `{plan['substitution']}` using `{plan['formula']}`.",
        f"Q = {plan['questions']} original questions; M = {plan['nonzero_mu_count']} nonzero μ levels; "
        f"N = {plan['variants_per_nonzero_mu'] if plan['variants_per_nonzero_mu'] is not None else 'varies by question or level'}.",
        f"The baseline runs once per question: {plan['baseline_requests']} baseline requests and {plan['distorted_requests']} distorted requests.", "",
        f"Aggregation: `{summary['scoring']['aggregation']}`. Level weighting: `{summary['scoring']['weighting']}`. "
        f"Multiple-choice answer policy: `{summary['scoring']['answer_policy']}`.", "",
    ]
    formats = summary["answer_format"]
    if summary["question_types"].get("reference_answer", 0):
        lines += [f"Reference-answer questions: {summary['question_types']['reference_answer']}. "
                  f"Matching rule: {REFERENCE_MATCH_RULE}",
                  "The literal reference is used only after inference. Equivalent wording, alternative units and explanations can fail this exact-match rule. "
                  "Label-format compliance applies only to multiple-choice questions.", ""]
    if formats["fraction"] is not None:
        lines += [f"Strict label-format compliance: {formats['compliant']} / {formats['completed']} multiple-choice responses ({formats['fraction']:.1%}). "
                  f"Correct answers accepted despite extra answer text: {formats['scored_correct_noncompliant']}. "
                  "Content correctness and strict output-format compliance are reported separately.", ""]
    if summary["synthetic_demo"]:
        lines[2:2] = ["**SYNTHETIC DEMO. Fixture answers, not a real model benchmark.**", ""]
    lines += ["## Experiment settings", "",
        f"Question μ levels: {_md(summary['experimental_design']['question_mu_levels'])}.",
        f"Media μ levels: {_md(summary['experimental_design']['media_mu_levels'])}.",
        f"Transforms: {_md(', '.join(summary['experimental_design']['transforms']) or 'question wording')}.",
        "Joint runs apply the same requested μ to question and media. The score is conditional on this design.",
        "",
    ]
    for name, value in summary["experimental_design"].get("settings", {}).items():
        lines.append(f"- {_md(name)}: {_md(json.dumps(value, ensure_ascii=False, sort_keys=True))}")
    for generator in summary["experimental_design"].get("observed_generators", []):
        lines.append(f"- Observed generator: {_md(generator['provider'])} / {_md(generator['model'])}")
    for origin, count in summary["experimental_design"].get("question_origins", {}).items():
        lines.append(f"- Question wording origin: {_md(origin)} ({count} variants)")
    for name in ["input_representation", "transport", "video_sampling", "video_fps", "max_asset_bytes", "max_table_chars"]:
        if name in summary["run_metadata"]:
            lines.append(f"- {_md(name)}: {_md(summary['run_metadata'][name])}")
    if summary.get("wording_audit"):
        audit = summary["wording_audit"]
        lines += ["", "## Observed wording changes", "", audit_note(audit), "",
                  "The table shows median character trigram Dice distance from the original. "
                  "These diagnostics do not change the Chameleon Score.", "",
                  "| Requested μ | Questions and variants | Median distance | Reused from lower μ |",
                  "|---:|---:|---:|---:|"]
        for level in audit["by_mu"]:
            lines.append(f"| {level['mu']} | {level['variants']} | {level['median_distance']:.1%} | {level['reused_from_lower_mu']} |")
    lines += ["", "## Coverage and accuracy by condition", "",
              "| Axis | Question μ | Media μ | Accuracy | Completed / expected | Questions |",
              "|---|---:|---:|---:|---:|---:|"]
    for item in summary["accuracy_by_condition"]:
        accuracy = "withheld" if item["accuracy"] is None else f"{item['accuracy']:.1%}"
        lines.append(f"| {_md(item['axis'])} | {item['question_mu']} | {item['media_mu']} | {accuracy} | {item['completed']} / {item['expected']} | {item['question_count']} |")
    lines += ["", "## Accuracy by distortion", "",
              "| μ | Trials per question | Correct / expected | Completed | Mean | Trial median | Selected | Weight | Contribution / 100 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for item in summary["accuracy_by_miu"]:
        percentage = lambda value: "withheld" if value is None else f"{value:.2%}"
        contribution = "withheld" if item["weighted_contribution"] is None else f"{item['weighted_contribution']:.8g}"
        lines.append(f"| {item['miu']} | {item['trial_count'] if item['trial_count'] is not None else 'varies'} | "
                     f"{item['correct']} / {item['expected']} | {item['completed']} | {percentage(item['mean_accuracy'])} | "
                     f"{percentage(item['median_accuracy'])} | {percentage(item['accuracy'])} | {item['weight']:.8g} | {contribution} |")
    lines += ["", "## Changes from baseline", "", PAIR_NOTE, "",
              "| " + " | ".join(PAIR_LABELS.values()) + " |", "|---|---:|---:|---:|---:|---:|"]
    for item in summary["response_diagnostics"]["by_mu"]:
        lines.append("| " + " | ".join(str(item[key]) for key in PAIR_LABELS) + " |")
    if formats["fraction"] is not None:
        lines += ["", "## Answer format by distortion", "",
                  "| μ | Strict label-format compliant / measured | Compliance | Correct despite extra answer text |",
                  "|---|---:|---:|---:|"]
        for item in summary["accuracy_by_miu"]:
            fraction = "unavailable" if item["format_fraction"] is None else f"{item['format_fraction']:.2%}"
            lines.append(f"| {item['miu']} | {item['format_compliant']} / {item['format_completed']} | {fraction} | {item['correct_noncompliant']} |")
    lines += ["", "## Trial accuracy calculations", "",
              "Each trial uses one saved variation of every original question. Trial accuracy is correct answers divided by original questions. "
              "Trial assignments are saved as `trial_index` in results.csv; baseline uses trial 0. "
              "A missing response withholds its trial accuracy rather than reducing the denominator.", ""]
    for item in summary["accuracy_by_miu"]:
        if not item["trials"]:
            lines.append(f"- μ={item['miu']}: trial assignments unavailable in this legacy dataset; question-balanced mean remains available.")
            continue
        parts = [f"t={trial['trial_index']}: {trial['correct']}/{trial['expected']}="
                 + ("withheld" if trial["accuracy"] is None else f"{trial['accuracy']:.8g}") for trial in item["trials"]]
        lines.append(f"- μ={item['miu']}: " + "; ".join(parts))
    lines += [""]
    if score is not None:
        if summary["confidence_interval_95"]:
            low, high = summary["confidence_interval_95"]
            lines += [f"95% question-bootstrap interval: **{low:.2f} to {high:.2f}**.", ""]
        lines += [f"Baseline accuracy: {summary['baseline_accuracy']:.1%}."]
        retention = summary["answer_retention_on_baseline_correct"]
        lines += [
            "Answer retention among baseline-correct questions: "
            + (f"{retention:.1%}." if retention is not None else "undefined (no baseline-correct questions)."),
            f"Answer agreement with baseline (correct or wrong): {summary['answer_agreement_with_baseline']:.1%}.",
            "",
        ]
        lines += ["", "## Performance by subject", "", "| Subject | Chameleon Score | Questions |", "|---|---:|---:|"]
        for item in summary["score_by_subject"]:
            lines.append(f"| {_md(item['subject'])} | {item['chameleon_score']:.2f} | {item['question_count']} |")
    lines += ["", "## How the score works", "",
        f"Per-level calculation: `{summary['calculation']['per_mu']}`.",
        f"Weights: `{summary['calculation']['weights']}`.",
        f"Final score: `{summary['calculation']['final']}`.",
        summary["calculation"]["baseline"] + ".",
        summary["calculation"]["median_tie"], "",
        "The final score is the sum of the Contribution column above. "
        "Every original question receives equal weight within a trial. Every configured μ, including the baseline, "
        "contributes its selected accuracy using the stated normalized weight. "
        "Each report covers one model, modality and perturbation axis; different experiments are not pooled.", "",
        "When available, the 95% interval uses 1,000 bootstrap samples of original questions (seed 42). "
        "All variants belonging to a question stay together, and the configured mean or median is recomputed in each resample. It measures question-sampling "
        "uncertainty for this fixed test set, not variability across repeated model or generator runs.", "",
        "## Failure evidence", "",
        "These are observed answer changes and format/request failures. They do not establish "
        "the model's internal reason for an error. Review semantic equivalence and answer ambiguity "
        "before attributing a failure to lack of understanding. Every failure, including the fixed "
        "choices, original/presented pair, media hashes and transformation provenance where available, "
        "is exported in `failures.csv`. Asset references are retained; media bytes are not embedded in this report.", "",
    ]
    if failures.empty:
        lines.append("No observed incorrect or missing responses in this run.")
    else:
        for kind, count in summary["failure_counts"].items():
            lines.append(f"- {_md(kind)}: {count}")
        for _, item in failures.head(20).iterrows():
            presented_label = "Reworded" if item["modality"] == "text" else "Presented"
            trial = f", trial={int(item['trial_index'])}" if "trial_index" in item else ""
            lines += ["", f"### {_md(item['question_id'])}, μ={item['miu']}{trial}", "",
                f"- Failure: {_md(item['failure_type'])}",
                f"- Original: {_md(item['original_question'])}",
                f"- {presented_label}: {_md(item['distorted_question'])}",
                (f"- Choices: {_md(item['options_json'])}" if item["question_type"] == "multiple_choice" else "- Question type: reference answer (normalized exact match)."),
                f"- Correct answer: {_md(item['correct_answer'])}",
                f"- Baseline model answer: {_md(item['baseline_model_answer']) or '(missing)'}",
                f"- {presented_label} model answer: {_md(item['model_answer']) or '(missing/invalid)'}",
                f"- Raw response: {_md(item['raw_model_answer']) or '(empty)'}",
                f"- Semantic review: {_md(item['semantic_review'])}",
            ]
            if item["modality"] != "text":
                lines += [
                    f"- Axis: {_md(item['axis'])}; question μ={item['question_mu']}; media μ={item['media_mu']}",
                ]
                for column in MEDIA_COLUMNS:
                    if column in item and pd.notna(item[column]):
                        lines.append(f"- {_md(column)}: {_md(item[column])}")
        if len(failures) > 20:
            lines += ["", f"Showing 20 of {len(failures)} failures. See failures.csv for the full set."]
    lines += ["", "## Interpretation and validation limits", ""]
    lines += [f"- {warning}" for warning in summary["warnings"]]
    lines += ["", "## Run artifacts", "",
        "- `results.csv`: every question, variant, answer, request status, and recorded media provenance.",
        "- `score.json`: precise score, weights, coverage, confidence interval, and provenance.",
        "- `failures.csv`: all failed or missing responses with their baseline pair.", "",
        "Results contain one row per μ × question × distortion. `mu` is the distortion level "
        "(`miu` is retained for compatibility), `question_id` identifies the source question, "
        "and `distortion_id` / `trial_index` identify the variation. The baseline uses μ=0 and trial 0.", "",
        "`expected_answer` is the fixed answer key; `model_answer` is the parsed response. "
        "`is_correct` is **1 for correct**, **0 for incorrect**, and **blank for unanswered or failed requests**. "
        "Always inspect `evaluation_status` and `evaluation_error` alongside correctness. "
        "The full response is retained as `raw_model_answer`. A blank `finish_reason` means unavailable.", "",
    ]
    output_dir = Path(output_dir)
    from chameleon.runs import _safe_report_paths
    _safe_report_paths(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {"results": output_dir / "results.csv", "score": output_dir / "score.json",
             "report": output_dir / "REPORT.md", "failures": output_dir / "failures.csv"}
    # Keep nullable booleans for scoring, but expose a portable binary CSV contract.
    exported = data.copy()
    exported["mu"] = exported["miu"]
    exported["expected_answer"] = exported["answer"]
    exported["model_answer"] = exported["target_model_answer"]
    exported["is_correct"] = pd.array(exported["is_correct"], dtype="Int64")
    failures["is_correct"] = pd.array(failures["is_correct"], dtype="Int64")
    score_json = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
    final_report = output_dir / "final_report"
    final_report.mkdir(exist_ok=True)
    paths["final_report"] = final_report / "REPORT.md"
    paths["final_score"] = final_report / "score.json"
    # Relative links work when the complete run folder is moved or downloaded.
    markdown = "\n".join(lines) + "\n"
    report_text = markdown
    for name in ("results.csv", "failures.csv", "events.jsonl", "inputs.csv"):
        report_text = report_text.replace(f"`{name}`", f"[{name}](../{name})")
    report_text = report_text.replace("`score.json`", "[score.json](score.json)")
    # Prepare full files before replacing a prior (possibly interrupted) run.
    # A PDF is an optional snapshot. Never serve it with a later revision.
    with tempfile.TemporaryDirectory(dir=output_dir, prefix=".report-") as scratch:
        staging = Path(scratch)
        exported.to_csv(staging / "results", index=False, encoding="utf-8")
        failures.to_csv(staging / "failures", index=False, encoding="utf-8")
        for key, content in (("score", score_json), ("report", markdown),
                             ("final_report", report_text), ("final_score", score_json)):
            (staging / key).write_text(content, encoding="utf-8")
        _safe_report_paths(output_dir)
        (final_report / "REPORT.pdf").unlink(missing_ok=True)
        for key in ("results", "failures", "report", "final_report", "final_score", "score"):
            (staging / key).replace(paths[key])
    return paths
