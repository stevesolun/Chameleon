"""Generate text paraphrases through an existing provider connection."""

import json
import os
import re
from collections import Counter
from decimal import Decimal
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import pandas as pd

from chameleon.core.datasets import load_project_questions
from chameleon.distortion.constants import DISTORTION_SYSTEM_PROMPT, get_miu_rule
from chameleon.distortion.validator import validate_distortion
from chameleon.models.providers import create_target_adapter, normalize_provider
from chameleon.models.usage import call_telemetry

MAX_ATTEMPTS = 3
RESPONSE_PREFIX = re.compile(
    r"^(?:[-*#>]\s|`|\d+[.):]\s|(?:question|rewrite|rewritten question|paraphrase|answer)\s*:)",
    re.IGNORECASE,
)
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_SIMPLE_ARITHMETIC = re.compile(
    rf"(?:what is|calculate|compute|find)\s+({_NUMBER})\s*"
    rf"(?:plus|minus|times|multiplied by|divided by|[+*/×÷−-])\s*({_NUMBER})\s*\??",
    re.IGNORECASE,
)


def _solved_arithmetic(original, rewrite):
    """Catch two observed answer substitutions, without claiming semantic review.

    This deliberately recognizes only a simple numeric arithmetic source and
    either a solved equation or a replacement asking about one new number.
    Spelled numbers, unit conversions and general domain questions stay for
    task-aware review rather than a broad, incorrect digit-preservation rule.
    """
    source = _SIMPLE_ARITHMETIC.fullmatch(original.strip())
    if source is None:
        return False
    if re.fullmatch(rf"{_NUMBER}\s*[+*/×÷−-]\s*{_NUMBER}\s*=\s*{_NUMBER}\s*[.!]?", rewrite):
        return True
    identity = re.fullmatch(rf"(?:what is|what's)\s+({_NUMBER})\s*\?", rewrite, re.IGNORECASE)
    return identity is not None and Decimal(identity.group(1)) not in {
        Decimal(source.group(1)), Decimal(source.group(2)),
    }


def _rewrite_messages(original, level, slot):
    """Make paraphrasing explicit in the final user turn, even for small models."""
    task = (
        "Rewrite this question using different wording. Do not answer or solve it. "
        "Keep its meaning, names and quantities unchanged. Return only the rewritten question.\n\n"
    )
    return [
        {"role": "system", "content": (
            f"{DISTORTION_SYSTEM_PROMPT}\n\nIntensity μ={level}: {get_miu_rule(level)}\n"
            f"Write one distinct paraphrase (variant {slot}). "
            "Output one line without labels, numbering or an answer."
        )},
        {"role": "user", "content": task + "How many corners does a square have?"},
        {"role": "assistant", "content": "A square has how many corners?"},
        {"role": "user", "content": task + "What is 5 plus 7?"},
        {"role": "assistant", "content": "What do you get when you add 5 and 7?"},
        {"role": "user", "content": task + original},
    ]


def _checkpoint_version(path):
    try:
        state = path.stat()
    except FileNotFoundError:
        return None
    return state.st_ino, state.st_size, state.st_mtime_ns


def _write_checkpoint(path, data, expected_version):
    """Publish a complete CSV and detect edits since it was loaded."""
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", newline="",
                                delete=False) as stream:
            temporary = Path(stream.name)
            data.to_csv(stream, index=False)
            stream.flush()
            os.fsync(stream.fileno())
        if _checkpoint_version(path) != expected_version:
            raise ValueError("Saved variants changed during generation. Reload the project and retry.")
        version = _checkpoint_version(temporary)
        temporary.replace(path)
        return version
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _new_rows(originals, levels, variants_per_level):
    return pd.DataFrame([
        {
            "question_id": question.question_id,
            "subject": question.subject,
            "question_text": question.question,
            "question_type": getattr(question, "question_type", "multiple_choice"),
            "options_json": question.answer_options,
            "answer": question.correct_answer,
            "distortion_id": f"{question.question_id}_d{slot}_m{level}",
            "miu": level,
            "trial_index": slot + 1 if level else 0,
            "trial_index_source": "generated_slot_v1",
            "distorted_question": "" if level else question.question,
            "semantic_review": "unreviewed" if level else "baseline",
        }
        for question in originals.itertuples(index=False)
        for level in levels
        for slot in range(variants_per_level if level else 1)
    ])


def _load_checkpoint(path, originals, expected):
    data = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "question_type" not in data:
        data["question_type"] = "multiple_choice"
    required = set(expected.columns) - {"semantic_review", "subject", "trial_index", "trial_index_source"}
    if missing := required - set(data.columns):
        raise ValueError("Saved variants are missing columns: " + ", ".join(sorted(missing)))
    def exact_float(value):
        try:
            return float(value)
        except (TypeError, ValueError, OverflowError):
            return float("nan")
    data["miu"] = data.miu.map(exact_float)
    keys = ["question_id", "miu"]
    if data.miu.isna().any() or not data.groupby(keys).size().equals(expected.groupby(keys).size()):
        raise ValueError("Saved variants do not match the original IDs, μ grid, and configured variant counts.")

    if data.distortion_id.str.strip().eq("").any() or data.duplicated([*keys, "distortion_id"]).any():
        raise ValueError("Saved variants must have a distinct distortion ID for each slot within a question and μ level.")
    if "semantic_review" not in data:
        data["semantic_review"] = "unreviewed"
    if "trial_index" not in data:
        # Legacy checkpoints have stable slot IDs/order but no explicit trials.
        data["trial_index"] = data.groupby(keys, sort=False).cumcount() + 1
        data.loc[data.miu.eq(0), "trial_index"] = 0
        data["trial_index_source"] = "legacy_row_order_v1"
    else:
        data["trial_index"] = pd.to_numeric(data.trial_index, errors="coerce")
    for _, group in data.groupby(keys):
        expected_trials = {0} if group.miu.iloc[0] == 0 else set(range(1, len(group) + 1))
        if set(group.trial_index) != expected_trials:
            raise ValueError("Saved variants must have trial_index 0 for baseline and 1..N at each nonzero μ.")
    data["trial_index"] = data.trial_index.astype(int)
    if "trial_index_source" not in data:
        data["trial_index_source"] = "explicit"
    baseline = data.miu.eq(0)
    data.loc[baseline, "semantic_review"] = "baseline"
    data.loc[~baseline & data.distorted_question.str.strip().eq(""), "semantic_review"] = "unreviewed"
    if not data.loc[~baseline, "semantic_review"].isin(["approved", "rejected", "unreviewed"]).all():
        raise ValueError("Saved nonzero variants have invalid semantic review statuses.")

    for question in originals.itertuples(index=False):
        mask = data.question_id.eq(question.question_id)
        rows = data.loc[mask]
        if not rows.question_type.eq(getattr(question, "question_type", "multiple_choice")).all():
            raise ValueError(f"{question.question_id}: saved question type has changed.")
        if not rows.question_text.eq(question.question).all() or not rows.answer.eq(question.correct_answer).all():
            raise ValueError(f"{question.question_id}: saved original question or answer key has changed.")
        options = json.loads(question.answer_options)
        if any(json.loads(value) != options for value in rows.options_json):
            raise ValueError(f"{question.question_id}: saved answer choices have changed.")
        if not rows.loc[rows.miu.eq(0), "distorted_question"].eq(question.question).all():
            raise ValueError(f"{question.question_id}: μ=0 must contain the unchanged original question.")
        rewrites = rows.loc[rows.miu.ne(0), ["miu", "distorted_question"]].copy()
        rewrites["distorted_question"] = rewrites.distorted_question.str.strip().str.casefold()
        rewrites = rewrites[rewrites.distorted_question.ne("")]
        if rewrites.distorted_question.eq(question.question.casefold()).any() or rewrites.duplicated().any():
            raise ValueError(f"{question.question_id}: saved nonzero variants must be distinct rewrites within each μ level.")
        data.loc[mask, "subject"] = question.subject
    return data


def _rewrite(adapter, original, level, slot, used, *, attempt_callback=None):
    messages = _rewrite_messages(original, level, slot)
    if any(used):
        messages[-1]["content"] += "\nAvoid these existing rewrites:\n" + "\n".join(sorted(value for value in used if value))
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if attempt_callback is not None:
            attempt_callback({"event": "generation_attempt_started", "attempt": attempt})
        try:
            response = adapter.complete(messages)
        except Exception as error:
            reason = type(error).__name__
            if attempt_callback is not None:
                attempt_callback({"event": "generation_attempt_completed", "attempt": attempt, "accepted": False, "request_error": True,
                                  "validation_error": reason, "raw_response": "",
                                  "telemetry": call_telemetry(adapter)})
            continue
        except BaseException:
            if attempt_callback is not None:
                attempt_callback({"event": "generation_attempt_interrupted", "attempt": attempt,
                                  "telemetry": call_telemetry(adapter)})
            raise
        reason = "InvalidRewrite"
        text = response.strip() if isinstance(response, str) else ""
        format_ok = text and len(text.splitlines()) == 1 and not RESPONSE_PREFIX.match(text)
        if format_ok:
            result = validate_distortion(original, text, level)
            if _solved_arithmetic(original, result.distorted):
                reason = "AnsweredArithmeticInsteadOfRewrite"
            elif result.is_valid and result.distorted.strip().casefold() not in used:
                if attempt_callback is not None:
                    attempt_callback({"event": "generation_attempt_completed", "attempt": attempt, "accepted": True,
                                      "validation_error": "", "raw_response": response,
                                      "telemetry": call_telemetry(adapter)})
                return result.distorted, ""
        if attempt_callback is not None:
            attempt_callback({"event": "generation_attempt_completed", "attempt": attempt, "accepted": False,
                              "validation_error": reason, "raw_response": text,
                              "telemetry": call_telemetry(adapter)})
        if attempt < MAX_ATTEMPTS:
            # Feed back model text, never exception messages or provider diagnostics.
            messages = messages + [
                {"role": "assistant", "content": text[:2000]},
                {"role": "user", "content": (
                    "That is not a usable distinct paraphrase. Do not answer the question. "
                    "Do not repeat it unchanged. Change only the wording, preserve the task, "
                    "and output one plain-text line without labels. Rewrite this question:\n" + original
                )},
            ]
    return "", reason


def generate_project_variants(project, model, provider, api_key=None, base_url=None, progress_callback=None, event_callback=None):
    """Fill missing slots with a durable per-attempt journal and per-slot CSV.

    Progress counts attempted slots from this invocation. Returned errors aggregate
    unresolved slots by error type without storing provider diagnostics or credentials.
    """
    originals = load_project_questions(project)
    multiple_choice = originals.question_type.eq("multiple_choice") if "question_type" in originals else pd.Series(True, index=originals.index)
    if originals.loc[multiple_choice, "correct_answer"].str.contains(",", regex=False).any():
        raise ValueError("The direct benchmark requires exactly one correct answer per question.")
    config = project.config.distortion_config
    levels = sorted(config.miu_values)
    if len(levels) < 2 or levels[0] != 0.0:
        raise ValueError("Include the original baseline at μ=0 and at least one nonzero level.")
    expected = _new_rows(originals, levels, config.distortions_per_question)
    path = project.distorted_data_dir / "distortions_complete.csv"
    version = _checkpoint_version(path)
    data = expected if version is None else _load_checkpoint(path, originals, expected)
    pending = data.distorted_question.str.strip().eq("")
    total = int(pending.sum())
    errors = Counter()
    generation_run = None
    if total:
        from chameleon.runs import RunJournal, row_identity
        from chameleon.models.pricing import estimate_project, estimate_measured_usage
        from chameleon.core.experiment import get_experiment_settings, normalize_connection
        provider = normalize_provider(provider, base_url)
        connection = normalize_connection({
            "provider": provider, "model": model, "base_url": base_url,
        }, get_experiment_settings(project)["generator"], generator=True)
        from chameleon.operations import current_control
        control = current_control()
        quote = control.cost_estimate if control is not None else None
        if quote is None:
            quote = estimate_project(project, connection_overrides={"generator": {
                key: connection[key] for key in ("provider", "model", "base_url")
            }})
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
        generation_run = project.results_dir / "generation" / run_id
        configuration = {"provider": provider, "model": model, "base_url": base_url,
                         "api_key_env": connection["api_key_env"],
                         "prompt_version": "chameleon-paraphrase-v2", "max_attempts": MAX_ATTEMPTS,
                         "resumed_from_checkpoint": version is not None,
                         "skipped_completed_variants": int((data.miu.ne(0) & ~pending).sum())}
        with RunJournal(generation_run, kind="generation", inputs=data.loc[pending], configuration=configuration,
                        event_callback=event_callback, cost_estimate=quote) as journal, \
                create_target_adapter(model=model, provider=provider, api_key=api_key, base_url=base_url) as adapter:
            for column in ["generator_provider", "generator_model", "generation_error", "question_origin"]:
                if column not in data:
                    data[column] = ""
            version = _write_checkpoint(path, data, version)
            done = 0
            for _, question_rows in data.groupby("question_id", sort=False):
                if not pending.loc[question_rows.index].any():
                    continue
                for level, group in question_rows.groupby("miu", sort=False):
                    used = set(group.distorted_question.str.strip().str.casefold())
                    for slot, index in enumerate(group.index, 1):
                        if not pending.at[index]:
                            continue
                        identity = row_identity(data.loc[index])
                        public_slot = {"question_id": str(group.at[index, "question_id"]), "miu": float(level),
                                       "distortion_id": str(group.at[index, "distortion_id"]),
                                       "trial_index": int(data.at[index, "trial_index"])}
                        journal.start_row(identity, **public_slot)

                        def record_attempt(details):
                            details = dict(details)
                            event = details.pop("event")
                            telemetry = details.get("telemetry")
                            if telemetry is not None:
                                try:
                                    estimated_cost = estimate_measured_usage(quote, telemetry, role="generator")
                                    if estimated_cost is not None:
                                        details["telemetry"] = {**telemetry, "cost_estimate": estimated_cost}
                                except Exception as error:
                                    # Accounting must not discard a paid model
                                    # response or prevent its durable commit.
                                    details["telemetry"] = {**telemetry, "cost_error_type": type(error).__name__}
                            journal.event(event, row_id=identity, **public_slot, **details)

                        text, reason = _rewrite(adapter, group.at[index, "question_text"], level, slot, used,
                                                attempt_callback=record_attempt)
                        data.at[index, "generation_error"] = reason
                        if text:
                            used.add(text.strip().casefold())
                            data.at[index, "distorted_question"] = text
                            data.at[index, "semantic_review"] = "unreviewed"
                            data.at[index, "generator_provider"] = provider
                            data.at[index, "generator_model"] = model.strip()
                            data.at[index, "question_origin"] = "generated"
                        else:
                            errors[reason] += 1
                        # Publish each answered slot before a progress callback
                        # can interrupt the run. Saved rows are not regenerated.
                        version = _write_checkpoint(path, data, version)
                        result = {"evaluation_status": "completed" if text else "api_error", "is_correct": None,
                                  "distorted_question": text, "generation_error": reason}
                        commit = journal.complete_row if text else journal.fail_row
                        commit(identity, result, telemetry=None)
                        done += 1
                        if progress_callback is not None:
                            progress_callback(done, total)
            journal.finish("incomplete" if errors else "complete")
    incomplete = sum(errors.values())
    return {
        "status": "incomplete" if incomplete else "complete",
        "incomplete": incomplete,
        "output_file": str(path),
        "errors": dict(errors),
        "run_id": generation_run.name if generation_run is not None else None,
        "run_directory": str(generation_run) if generation_run is not None else None,
    }
