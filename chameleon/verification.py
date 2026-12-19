"""Offline consistency checks for a saved direct evaluation.

The verifier reads the run as data. It never opens a model, follows media
paths, repairs a journal, rewrites a report or calls the production scorer.
Agreement among files cannot prove who created them or validate semantics.
"""

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean, median

import numpy as np
import pandas as pd

from chameleon.core.experiment import INPUT_FIELDS, REVIEW_FIELDS, variant_fingerprint
from chameleon.models.answers import ANSWER_PARSER_VERSION, answer_is_correct, parse_answer
from chameleon.models.usage import OUTPUT_LIMIT_REASONS, finish_reason
from chameleon.runs import SUCCESS_STATUSES, _dump, _input_records, _safe_artifacts, row_identity


class _Mismatch(ValueError):
    """Only these messages, never untrusted file contents, reach the UI."""


def _require(valid, message):
    if not valid:
        raise _Mismatch(message)


def _matches(actual, expected, context):
    for key, value in expected.items():
        found = actual.get(key)
        if isinstance(value, float):
            equal = type(found) in (int, float) and math.isclose(found, value, rel_tol=1e-12, abs_tol=1e-12)
        else:
            equal = type(found) is type(value) and found == value
        _require(key in actual and equal, f"{context} disagrees on {key}.")


def _digest(value):
    return hashlib.sha256(_dump(value).encode()).digest()


def _chunks(path):
    # Preserve literal answers like 001 and NA. The C parser supports long
    # model replies without changing the process-wide CSV field limit.
    with pd.read_csv(path, dtype=str, keep_default_na=False, chunksize=1024, engine="c") as reader:
        yield from reader


def _array_digest(records, prefix=b"", suffix=b""):
    # Hash the compact JSON array incrementally rather than materializing it
    # again. The input journal's canonical form requires a global sort.
    digest = hashlib.sha256(prefix + b"[")
    for index, record in enumerate(records):
        if index:
            digest.update(b",")
        digest.update(record)
    digest.update(b"]" + suffix)
    return digest.hexdigest()


def _inputs(directory, manifest):
    config = manifest["configuration"]
    payload, inputs = [], {}
    columns = (*INPUT_FIELDS, *REVIEW_FIELDS, "trial_index_source", "question_origin",
               "generator_provider", "generator_model")
    for chunk in _chunks(directory / "inputs.csv"):
        fields = [key for key in columns if key in chunk]
        payload.extend(_dump(record).encode() for record in _input_records(chunk))
        for row in chunk.to_dict("records"):
            identity = row_identity(row)
            _require(identity not in inputs, "Duplicate request identity in inputs.csv.")
            inputs[identity] = _digest([row[k] for k in fields])
            if row["semantic_review"] in ("approved", "rejected"):
                valid = (row["review_fingerprint"] == variant_fingerprint(row)
                         and row["reviewer"].strip() and row["review_reason"].strip())
                _require(valid, "A review decision no longer matches its input.")
            if config["require_review"] and float(row["miu"]) != 0:
                _require(row["semantic_review"] == "approved", "An input lacks required approval.")
    _require(inputs, "The input snapshot is empty.")
    payload.sort()
    _require(_array_digest(payload) == manifest["input_fingerprint"], "The inputs.csv fingerprint changed.")
    prefix = b'{"configuration":' + _dump(config).encode() + b',"inputs":'
    _require(_array_digest(payload, prefix, b"}") == manifest["fingerprint"], "The run configuration or inputs changed.")
    return inputs, fields


def _events(directory, manifest, inputs):
    """Replay only the row states and compact response digests, including retries."""
    state, committed = {}, {}
    digest = hashlib.sha256()
    count = attempts = resumes = 0
    with (directory / "events.jsonl").open("rb") as stream:
        for count, line in enumerate(stream, start=1):
            digest.update(line.rstrip(b"\r\n") + b"\n")
            event = json.loads(line)
            kind, key = event["event"], event.get("row_id")
            _require(event["run_id"] == manifest["run_id"] and event["kind"] == "evaluation",
                     "The journal contains an event from another run.")
            _require((count == 1) == (kind == "started"), "Missing or repeated start of the journal.")
            if kind == "resumed":
                resumes += 1
            if not kind.startswith("row_"):
                continue
            _require(key in inputs, "A journal row is absent from inputs.csv.")
            if kind == "row_started":
                _require(state.get(key) not in SUCCESS_STATUSES, "A saved response was requested twice.")
                state[key] = "indeterminate"
                committed.pop(key, None)
                continue
            _require(state.get(key) == "indeterminate", "A journal row lacks a matching request.")
            if kind in ("row_completed", "row_failed"):
                result = event["result"]
                status = result["evaluation_status"]
                _require((kind == "row_completed" and status in SUCCESS_STATUSES)
                         or (kind == "row_failed" and status == "api_error"),
                         "Journal status conflicts with its response.")
                reason = finish_reason(event.get("telemetry")) if status in SUCCESS_STATUSES else ""
                state[key], committed[key] = status, (_digest(result), reason)
                attempts += 1
            elif kind == "row_deferred":
                state.pop(key)
            else:
                _require(kind == "row_indeterminate", "Unknown journal event.")
    final = "completed" if manifest["status"] == "complete" else manifest["status"]
    _require(count and event["event"] == final and resumes == manifest["resume_count"],
             "The journal is unfinished or inconsistent with run.json.")
    _require(attempts == manifest["usage_coverage"]["requests"], "The journal request count changed.")
    if "journal_event_count" in manifest or "journal_sha256" in manifest:
        _matches(manifest, {"journal_event_count": count, "journal_sha256": digest.hexdigest()}, "Journal")
    _require(all(manifest.get(k) == v for k, v in event["snapshot"].items()),
             "The final journal snapshot disagrees with run.json.")
    return state, committed


def _response(row, config, status):
    """Derive the canonical response from raw text, even for a strict invalid answer."""
    scored = status in SUCCESS_STATUSES
    parsed = None
    if scored:
        parsed = parse_answer(row["raw_model_answer"], json.loads(row["options_json"]),
                              row["question_type"], config["answer_policy"])
        correct = answer_is_correct(parsed, row["answer"], row["question_type"])
        _require(parsed.valid == (status == "completed"), "A response has the wrong evaluation status.")
    else:
        correct = None
        _require(not row["raw_model_answer"], "An unanswered request contains a response.")
    expected = {
        "target_model_name": config["model"], "evaluation_status": status,
        "raw_model_answer": row["raw_model_answer"], "target_model_answer": parsed.value if parsed else "",
        "is_correct": correct, "answer_format_valid": parsed.format_compliant if parsed else None,
        "answer_parse_status": parsed.status if parsed else "not_evaluated",
        "evaluation_error": row["evaluation_error"] if status == "api_error" else (
            "InterruptedBeforeCommit" if status == "indeterminate" else ""),
    }
    cells = {k: "" if v is None else str(v) for k, v in expected.items()}
    cells.update(is_correct=str(int(correct)) if scored else "", model_answer=expected["target_model_answer"],
                 expected_answer=row["answer"], mu=row["miu"], response_source="target_evaluation",
                 answer_policy=config["answer_policy"], answer_parser_version=config["answer_parser_version"])
    _matches(row, cells, "A results.csv row")
    return expected


def _dataset_record(row, media):
    # Reconstruct the v3 dataset fingerprint using the original JSON field
    # types. In particular, numeric-looking answers and IDs stay strings.
    keys = ["question_id", "question_type", "question_text", "options_json", "answer",
            "distorted_question", "distortion_id", "miu", "generator_provider", "generator_model",
            "question_origin", "trial_index"]
    if media:
        keys.extend(("modality", "axis", "question_mu", "media_mu", "asset_sha256",
                     "original_asset_sha256", "invariants", "transform", "provenance_json"))
    data = {key: row[key] for key in keys if key in row}
    if "trial_index" in data:
        data["trial_index"] = int(data["trial_index"])
    for key in ("miu", "question_mu", "media_mu"):
        if key in data:
            data[key] = float(data[key])
    return (data["question_id"], data["miu"], data["distortion_id"], _dump(data).encode())


def _check_provenance(manifest, summary):
    """Cross-check runtime facts without assuming the requested and routed model IDs coincide."""
    config, adapter = manifest["configuration"], manifest.get("adapter_metadata", {})
    design, metadata = summary["experimental_design"], summary["run_metadata"]
    experiment = config["experiment"]
    _matches(design, {key: experiment[key] for key in ("modality", "axis")}, "Experiment design")
    _matches(design["settings"], {**experiment, "scoring": config["scoring"]}, "Experiment settings")
    expected = {key: config[key] for key in ("prompt_version", "answer_policy", "answer_parser_version")}
    expected["benchmark_module"] = experiment["modality"]
    from chameleon.media.local import PROTOCOL
    if config["prompt_version"] == PROTOCOL:
        # Use the original run settings so future model upgrades do not
        # invalidate a prior verified experiment.
        expected.update(generation_settings=config["generation_settings"]["sampling"],
                        endpoint=config["base_url"])
    # An injected adapter can omit model and provider metadata. The writer
    # uses "unknown" for an absent provider and falls back to the requested
    # model for an absent route. Sampling descriptions are adapter-specific.
    if "model" in metadata or "model" in adapter:
        expected["model"] = config["model"]
    if "modality" in metadata or "modality" in adapter:
        expected["modality"] = experiment["modality"]
    if "provider" in adapter or metadata["provider"] != "unknown":
        expected["provider"] = config["provider"]
    _matches(metadata, expected, "Run metadata")
    if "adapter_metadata" in manifest:
        recorded = {key: adapter[key] for key in (
            "provider", "model", "prompt_version", "max_retries", "endpoint", "modality", "transport",
            "input_representation", "video_sampling", "video_fps", "max_asset_bytes", "max_table_chars"
        ) if key in adapter}
        recorded.update(adapter=adapter.get("adapter", "unknown"),
                        generation_settings=adapter.get("generation_settings", "Independent requests"),
                        routed_model=adapter.get("routed_model", config["model"]))
        _matches(metadata, recorded, "Recorded adapter")


class _Diagnostics:
    """Accumulate diagnostics independently of row order, keeping only answer hashes."""

    def __init__(self):
        self.baselines = {}
        self.replies = Counter()
        self.formats = defaultdict(Counter)
        self.subjects = defaultdict(list)
        self.types = Counter()
        self.failures = {}
        self.finish = Counter(finish_reason_reported=0, output_limited=0, invalid_output_limited=0)

    def add(self, row, identity, level, result):
        key = row["question_id"]
        answer = _digest(result["target_model_answer"])
        if not level:
            self.baselines[key] = answer, result["is_correct"]
            self.subjects[row["subject"]].append(key)
            self.types[row["question_type"]] += 1
        elif result["evaluation_status"] == "completed":
            self.replies[key, answer] += 1
        compliant = result["answer_format_valid"]
        if compliant is not None:
            counts = self.formats[level]
            counts["completed"] += 1
            counts["compliant"] += int(compliant)
            counts["scored_correct_noncompliant"] += int(not compliant and result["is_correct"])
        if row.get("finish_reason"):
            self.finish["finish_reason_reported"] += 1
            if row["finish_reason"] in OUTPUT_LIMIT_REASONS:
                self.finish["output_limited"] += 1
                self.finish["invalid_output_limited"] += int(result["evaluation_status"] == "invalid_answer")
        if not result["is_correct"]:
            self.failures[identity] = _failure_digest(row)

    def check_answers(self, summary, levels, scored):
        if "response_diagnostics" in summary:
            labels = {(True, True): "retained", (True, False): "lost",
                      (False, True): "recovered", (False, False): "both_incorrect"}
            pairs = []
            for mu in sorted(levels)[1:]:
                counts = Counter(labels.get((self.baselines[key][1], correct), "unpaired")
                                 for key, rows in levels[mu].items() for correct in rows.values())
                pairs.append({"miu": mu, **{k: counts[k] for k in (*labels.values(), "unpaired")}})
            _require(_digest(summary["response_diagnostics"]) == _digest({**self.finish, "by_mu": pairs}),
                     "Response diagnostics disagree with saved completions or baseline pairs.")
        _require(summary["question_types"] == dict(self.types), "Question type counts changed.")
        totals = sum(self.formats.values(), Counter())
        completed = totals["completed"]
        _matches(summary["answer_format"], {
            "completed": completed, "compliant": totals["compliant"],
            "fraction": totals["compliant"] / completed if completed else None,
            "scored_correct_noncompliant": totals["scored_correct_noncompliant"],
        }, "Answer format")
        agreement = retention = None
        if scored:
            # The rectangular Q × M × N plan has already been checked.
            variants = summary["row_count"] - len(self.baselines)
            agreement = sum(self.replies[k, value] for k, (value, _) in self.baselines.items()) / variants
            correct = [k for k, (_, right) in self.baselines.items() if right]
            if correct:
                retention = float(mean(value for mu, rows in levels.items() if mu
                                       for key in correct for value in rows[key].values()))
        _matches(summary, {"answer_retention_on_baseline_correct": retention,
                           "answer_agreement_with_baseline": agreement}, "Baseline diagnostics")


def _results(directory, manifest, inputs, fields, states, committed, summary):
    config = manifest["configuration"]
    design, metadata = summary["experimental_design"], summary["run_metadata"]
    provenance = {key: metadata[key] for key in (
        "adapter", "prompt_version", "routed_model", "benchmark_module", "generation_settings", "evaluated_at"
    )}
    provenance.update(target_provider=metadata["provider"], modality=design["modality"])
    data = []
    levels = defaultdict(lambda: defaultdict(dict))
    statuses, reviews, diagnostics = Counter(), Counter(), _Diagnostics()
    for chunk in _chunks(directory / "results.csv"):
        _require(("finish_reason" in chunk) == ("response_diagnostics" in summary),
                 "Response diagnostics and finish reasons must be saved together.")
        for row in chunk.to_dict("records"):
            identity = row_identity(row)
            _require(inputs.pop(identity, None) == _digest([row[key] for key in fields]),
                     "Duplicate, changed or unexpected input in results.csv.")
            _matches(row, provenance, "A results.csv row")
            _require(json.loads(row["experiment_settings_json"]) == design["settings"],
                     "Experiment settings in results.csv changed.")
            level = float(row["miu"])
            axis = design["axis"] if level else "baseline"
            _require(row["axis"] == axis
                     and float(row["question_mu"]) == (level if axis in ("question", "joint") else 0)
                     and float(row["media_mu"]) == (level if axis in ("media", "joint") else 0),
                     "Perturbation coordinates in results.csv disagree with the saved design.")
            data.append(_dataset_record(row, design["modality"] != "text"))
            status = states.get(identity, "not_started")
            result = _response(row, config, status)
            saved, reason = committed.get(identity, (None, ""))
            if saved is not None:
                _require(_digest(result) == saved, "A results.csv answer differs from its journal.")
            # Some older journals recorded finish reasons before the CSV and summary exposed them.
            if "finish_reason" in row:
                _require(row["finish_reason"] == reason, "A finish reason differs from its journal.")
            question = levels[level][row["question_id"]]
            trial = int(row.get("trial_index", len(question) + 1 if level else 0))
            _require(trial not in question, "Duplicate question, μ and trial in results.csv.")
            question[trial] = result["is_correct"]
            statuses[status] += 1
            if status == "invalid_answer":
                statuses["invalid_answer", level] += 1
            if level:
                reviews[row["semantic_review"]] += 1
                if row["semantic_review"] == "rejected":
                    reviews["rejected", level] += 1
            diagnostics.add(row, identity, level, result)
    _require(not inputs, "Missing request rows in results.csv.")
    data.sort()
    dataset = _array_digest(record[-1] for record in data)
    _require(dataset == summary["dataset_sha256"], "Dataset fingerprint does not match the response rows.")
    experiment = json.dumps({"dataset_sha256": dataset, "design": design}, sort_keys=True,
                            ensure_ascii=False, allow_nan=False)
    _require(hashlib.sha256(experiment.encode()).hexdigest() == summary["experiment_sha256"],
             "Experiment fingerprint does not match the saved design.")
    return levels, statuses, reviews, diagnostics


def _failure_digest(row):
    fields = ("question_type", "subject", "miu", "mu", "distorted_question", "options_json",
              "expected_answer", "model_answer", "raw_model_answer", "evaluation_status", "evaluation_error",
              "is_correct", "semantic_review", "modality", "axis", "question_mu", "media_mu", "answer_policy",
              "answer_format_valid", "answer_parse_status", "answer_parser_version", "finish_reason", "asset_path",
              "asset_sha256", "original_asset_path", "original_asset_sha256", "invariants", "transform",
              "provenance_json", "generator_provider", "generator_model", "question_origin")
    return _digest([row.get(key) for key in fields] + [row.get("original_question", row.get("question_text")),
                                                      row.get("correct_answer", row.get("answer"))])


def _failure_type(row, baseline_correct):
    if not row["is_correct"]:
        return "request_failed_or_missing"
    if row["evaluation_status"] == "invalid_answer":
        return "invalid_answer_format" if row["question_type"] == "multiple_choice" else "empty_reference_response"
    if not float(row["miu"]):
        return "baseline_wrong"
    change = "rewrite" if row["modality"] == "text" else "perturbation"
    if baseline_correct is None:
        return f"{change}_wrong_baseline_unavailable"
    if baseline_correct:
        return f"correct_at_baseline_wrong_after_{change}"
    return f"wrong_at_baseline_and_{change}"


def _failures(directory, diagnostics, summary):
    counts = Counter()
    for chunk in _chunks(directory / "failures.csv"):
        for row in chunk.to_dict("records"):
            _require(diagnostics.failures.pop(row_identity(row), None) == _failure_digest(row),
                     "A failures.csv row disagrees with results.csv.")
            answer, correct = diagnostics.baselines[row["question_id"]]
            _require(_digest(row["baseline_model_answer"]) == answer
                     and row["failure_type"] == _failure_type(row, correct),
                     "A failure classification or baseline answer disagrees with results.csv.")
            counts[row["failure_type"]] += 1
    _require(not diagnostics.failures and dict(counts) == summary["failure_counts"], "Failure counts do not match.")


def _check_distributions(summary, levels, subjects, aggregate, scored):
    """Reproduce direct reports' fixed question bootstrap without the production reducer."""
    # Prior releases emitted a degenerate [score, score] interval for Q=1.
    single = len(levels[0]) == 1
    samples = 0 if single and scored and summary["bootstrap"]["samples"] == 0 else 1000
    seed = 42
    _matches(summary["bootstrap"], {"samples": samples, "seed": seed}, "Bootstrap")
    if not scored:
        _matches(summary, {"confidence_interval_95": None, "score_by_subject": []}, "Withheld score")
        return

    def reduce_rows(rows):
        # Last two axes are original questions and trials, respectively.
        if aggregate == "trial_median":
            return np.median(rows.mean(axis=-2), axis=-1)
        if aggregate == "question_median":
            return np.median(rows, axis=-1).mean(axis=-1)
        return rows.mean(axis=(-2, -1))

    indices = {key: i for i, key in enumerate(sorted(levels[0]))}
    groups = {name: [indices[key] for key in keys] for name, keys in subjects.items()}
    totals, draws = Counter(), np.zeros(samples)
    for item in summary["weights"]:
        cells = levels[item["miu"]]
        matrix = np.array([[cells[k][i] for i in sorted(cells[k])] for k in indices], dtype=np.uint8)
        weight = 100 * item["weight"]
        for name, rows in groups.items():
            totals[name] += weight * float(reduce_rows(matrix[rows]))
        if single:
            draws += weight * reduce_rows(matrix)
            continue
        # Replay identical draws at every μ. Limit the temporary selection
        # to roughly a million cells (or one resample for a larger matrix).
        rng = np.random.default_rng(seed)
        batch = max(1, 1_000_000 // matrix.size)
        for start in range(0, samples, batch):
            part = draws[start:start + batch]
            sampled = rng.integers(len(matrix), size=(len(part), len(matrix)))
            part += weight * reduce_rows(matrix[sampled])
    interval = summary["confidence_interval_95"]
    if not samples:
        _require(interval is None, "An unsampled run cannot have a question-bootstrap interval.")
    else:
        _require(isinstance(interval, list) and len(interval) == 2, "Missing question-bootstrap interval.")
        for bound, expected in zip(interval, np.quantile(draws, [0.025, 0.975])):
            _require(type(bound) in (int, float) and math.isclose(bound, expected, rel_tol=1e-12, abs_tol=1e-12),
                     "The question-bootstrap interval disagrees with the saved responses.")
    _require(len(summary["score_by_subject"]) == len(groups), "Subject counts do not match.")
    for name, item in zip(sorted(groups), summary["score_by_subject"]):
        _matches(item, {"subject": name, "question_count": len(groups[name]),
                        "chameleon_score": totals[name]}, "Subject score")


def _score(summary, config, levels, statuses, reviews, diagnostics, output, has_trials):
    """Recompute on fixed trial slots without the kernel's matrix reducers."""
    aggregate, weighting = config["scoring"]["aggregation"], config["scoring"]["weighting"]
    _require(aggregate in ("mean", "trial_median", "question_median") and weighting in ("uniform", "severity"),
             "This scoring method is unsupported.")
    ordered = sorted(levels)
    _require(ordered == config["experiment"]["levels"] == summary["miu_levels"] and ordered[0] == 0,
             "The μ grid differs from the saved plan.")
    _require(len(summary["accuracy_by_miu"]) == len(summary["accuracy_by_condition"])
             == len(summary["weights"]) == len(ordered),
             "Wrong number of μ calculations.")
    q = len(levels[0.0])
    n = config["experiment"]["variants"]
    total = sum(count for key, count in statuses.items() if isinstance(key, str))
    completed = sum(statuses[s] for s in SUCCESS_STATUSES)
    output.update(rows=total, completed=completed)
    legacy = (aggregate, weighting, config["answer_policy"]) == ("mean", "severity", "strict")
    _matches(summary, {"score_version": "chameleon-balanced-v1" if legacy else "chameleon-repeated-v2"},
             "Scoring version")
    _matches(summary["sample_plan"], {"questions": q, "nonzero_mu_count": len(ordered) - 1,
                                      "variants_per_nonzero_mu": n, "baseline_requests": q,
                                      "distorted_requests": total - q, "total_requests": total}, "Sample plan")
    _matches(summary["coverage"], {"expected": total, "completed": completed, "fraction": completed / total}, "Coverage")
    _matches(summary["semantic_review"], {"expected": total - q, "approved": reviews["approved"],
                                          "rejected": reviews["rejected"]}, "Review counts")
    raw = [math.exp(2 * level) if weighting == "severity" else 1.0 for level in ordered]
    denominator = math.fsum(raw)
    score, correct = 0.0, 0
    for mu, weight, item, saved_weight, condition in zip(
            ordered, raw, summary["accuracy_by_miu"], summary["weights"], summary["accuracy_by_condition"]):
        weight /= denominator
        cells = levels[mu]
        slots = range(1, n + 1) if mu else range(1)
        context = f"μ = {mu:g}"
        # Older mean and per-question runs have no persisted nonzero trial
        # labels. They can be checked without inventing cross-question trials.
        aligned = has_trials or mu == 0
        _require(cells.keys() == levels[0.0].keys() and len(item["trials"]) == (len(slots) if aligned else 0)
                 and all(len(group) == len(slots) and all(t in group for t in slots) for group in cells.values()),
                 f"Missing or inconsistent trial slots at {context}.")
        _matches(saved_weight, {"miu": mu, "weight": weight}, context)
        rejected = reviews["rejected", mu] > 0
        hits, done, rates = 0, 0, []
        for position, index in enumerate(slots):
            values = [row[index] for row in cells.values()]
            count, right = q - values.count(None), values.count(True)
            rate = right / q if count == q and not rejected else None
            if aligned:
                _matches(item["trials"][position], {"trial_index": index, "correct": right, "expected": q,
                                                    "completed": count, "accuracy": rate}, f"{context} trial {index}")
            hits += right
            done += count
            rates.append(rate)
        correct += hits
        size = q * len(slots)
        average = trial_median = question_median = accuracy = points = None
        if done == size and not rejected:
            average = hits / size
            trial_median = median(rates) if aligned else None
            question_median = float(mean(median(group.values()) for group in cells.values()))
            accuracy = {"mean": average, "trial_median": trial_median, "question_median": question_median}[aggregate]
            points = 100 * weight * accuracy
            score += points
        formatting = diagnostics.formats[mu]
        available = formatting["completed"]
        axis = config["experiment"]["axis"] if mu else "baseline"
        _matches(condition, {"miu": mu, "axis": axis, "question_mu": mu if axis in ("question", "joint") else 0.0,
                            "media_mu": mu if axis in ("media", "joint") else 0.0, "accuracy": accuracy,
                            "question_count": q, "completed": done, "expected": size,
                            "mean_accuracy": average, "median_accuracy": trial_median}, "Condition " + context)
        _matches(item, {"miu": mu, "weight": weight, "accuracy": accuracy, "weighted_contribution": points,
                        "question_count": q, "trial_count": len(slots), "expected": size, "completed": done,
                        "variants_per_question": len(slots), "invalid_answers": statuses["invalid_answer", mu],
                        "correct": hits, "incorrect": done - hits, "request_errors": size - done,
                        "format_completed": available, "format_compliant": formatting["compliant"],
                        "format_fraction": formatting["compliant"] / available if available else None,
                        "correct_noncompliant": formatting["scored_correct_noncompliant"],
                        "mean_accuracy": average, "median_accuracy": trial_median,
                        "question_median_accuracy": question_median}, context)
        if not mu:
            _matches(summary, {"baseline_accuracy": average}, "Baseline")
    state = "incomplete" if completed != total else ("rejected_paraphrases" if reviews["rejected"] else "complete")
    if state == "complete" and reviews["approved"] != total - q:
        state = "complete_unreviewed"
        output["status"] = state
    if abs(score - 100) < 1e-12:
        score = 100.0
    output["score"] = score if state in ("complete", "complete_unreviewed") else None
    _matches(summary, {"question_count": q, "row_count": total, "status": state,
                       "chameleon_score": output["score"]}, "Overall score")
    _matches(summary["execution"], {"total": total, "completed": completed, "correct": correct,
                                    "incorrect": completed - correct, "failed": statuses["api_error"],
                                    "invalid": statuses["invalid_answer"], "pending": statuses["not_started"],
                                    "indeterminate": statuses["indeterminate"]}, "Execution totals")
    scored = output["score"] is not None
    diagnostics.check_answers(summary, levels, scored)
    _check_distributions(summary, levels, diagnostics.subjects, aggregate, scored)


def verify_run(directory):
    """Verify a saved direct run. A consistent incomplete run can pass with a withheld score."""
    result = {"ok": False, "run_id": None, "status": None, "rows": 0, "completed": 0,
              "score": None, "checks": [], "errors": []}
    checks = result["checks"]
    stage = "run folder"
    try:
        root = Path(directory)
        if root.name == "final_report":
            root = root.parent
        _safe_artifacts(root)
        _require((root / "run.json").is_file(),
                 "Select a direct evaluation folder containing run.json. Standalone and legacy reports lack the journal.")
        stage = "run.json"
        manifest = json.loads((root / stage).read_text(encoding="utf-8"))
        _require(manifest["schema_version"] == 1 and manifest["kind"] == "evaluation",
                 "Only version 1 direct evaluation journals are supported.")
        _require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", manifest["run_id"]), "Invalid run identifier.")
        _require(manifest["status"] in ("complete", "paused", "incomplete", "interrupted"),
                 "The run is active or unfinished. Verify after a report has been saved.")
        result.update(run_id=manifest["run_id"], status=manifest["status"])
        config = manifest["configuration"]
        _require(config["answer_parser_version"] == ANSWER_PARSER_VERSION, "Unsupported saved answer parser version.")
        stage = "score.json"
        summary = json.loads((root / stage).read_text(encoding="utf-8"))
        _require("execution" in summary, "A legacy report without execution details cannot be verified.")
        _require(summary.get("fingerprint_version") == "chameleon-inputs-v3",
                 "This report uses an unsupported input fingerprint version.")
        _matches(summary, {"model": config["model"], "scoring": config["scoring"]}, "Run configuration")
        _check_provenance(manifest, summary)
        _matches(summary["execution"], {key: manifest[key] for key in (
            "run_id", "status", "resume_count", "fingerprint", "input_fingerprint", "usage",
            "usage_coverage", "cost")}, "Saved execution")
        _matches(summary, {key: manifest[key] for key in ("usage", "usage_coverage", "cost")}, "Accounting")
        for name in ("estimate", "connection_checks"):
            stage = name + ".json"
            if manifest.get(name + "_file") or (root / stage).exists():
                item = json.loads((root / stage).read_text(encoding="utf-8"))
                _require(_digest(item).hex() == manifest[name + "_sha256"], f"The saved {stage} changed.")
        checks.append("Run configuration and accounting")
        stage = "inputs.csv"
        inputs, fields = _inputs(root, manifest)
        checks.append("Input fingerprint and review decisions")
        stage = "events.jsonl"
        states, commits = _events(root, manifest, inputs)
        checks.append("Request journal and checksum" if "journal_sha256" in manifest
                      else "Request journal replay (legacy journal without a checksum)")
        stage = "results.csv"
        levels, statuses, reviews, diagnostics = _results(root, manifest, inputs, fields, states, commits, summary)
        checks.append("Answers and binary results")
        stage = "score calculations"
        _score(summary, config, levels, statuses, reviews, diagnostics, result, "trial_index" in fields)
        checks.append("Coverage, trial accuracies, μ weights and score")
        checks.append("Answer format, baseline diagnostics, subject scores and question-bootstrap interval")
        stage = "failures.csv"
        _failures(root, diagnostics, summary)
        checks.append("Failure rows, categories and baseline pairs")
        stage = "final_report/score.json"
        _require((root / stage).read_bytes() == (root / "score.json").read_bytes(),
                 "The final report score differs from score.json.")
        label = "Withheld: incomplete or rejected data" if result["score"] is None else f"{summary['chameleon_score']:.2f} / 100"
        for stage in ("REPORT.md", "final_report/REPORT.md"):
            with (root / stage).open(encoding="utf-8") as stream:
                _require(stream.read(256).startswith(f"# Chameleon Benchmark Report\n\n**Chameleon Score: {label}**"),
                         f"The score displayed in {stage} differs from score.json.")
        checks.append("Final score copy and Markdown headlines")
        result["ok"] = True
    except _Mismatch as exc:
        result["errors"].append(str(exc))
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, ArithmeticError, RecursionError):
        result["errors"].append(f"Cannot verify {stage}. Check for missing, unsafe or malformed evidence.")
    if not result["ok"]:
        result["score"] = None
    return result
