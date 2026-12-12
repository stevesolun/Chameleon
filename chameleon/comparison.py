"""Paired comparisons of two fully reviewed evaluations on the same experiment."""

import json
import math
import sys
from pathlib import Path


def _load_run(directory):
    import pandas as pd
    from chameleon.verification import verify_run

    check = verify_run(directory)
    if not check["ok"]:
        raise ValueError(f"Run {directory.name} failed verification. Use Verify saved run for details.")
    score = json.loads((directory / "score.json").read_text(encoding="utf-8"))
    record = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    if (score.get("status") != "complete" or score.get("synthetic_demo") or
            score["semantic_review"]["approved"] != score["semantic_review"]["expected"] or
            record.get("status") != "complete" or score.get("chameleon_score") is None):
        raise ValueError("Both runs need complete coverage and approved variants.")
    config = record["configuration"]
    keys = ("prompt_version", "prompt_sha256", "answer_parser_version", "generation_settings")
    if not all(config.get(key) for key in keys) or not all(
            score.get(key) for key in ("score_version", "experiment_sha256", "dataset_sha256")):
        raise ValueError("Both runs need saved prompt, scoring and experiment details.")
    table = pd.read_csv(directory / "results.csv", keep_default_na=False, dtype=str,
                        usecols=["question_id", "miu", "trial_index", "is_correct"])
    table["miu"] = table.miu.map(float)
    table["trial_index"] = table.trial_index.map(int)
    table["is_correct"] = table.is_correct.map(int)
    if not record.get("input_fingerprint"):
        raise ValueError("Both runs need a fixed input fingerprint.")
    contract = {key: config[key] for key in keys}
    contract["input_fingerprint"] = record["input_fingerprint"]
    return score, contract, table


def _paired_scores(reference, candidate, scoring, levels, weights, *, samples=1000, seed=42):
    """Draw each question once per bootstrap position and reuse it in both runs."""
    import numpy as np
    from chameleon.benchmark import _level_reducer, _trial_matrices

    questions, left = _trial_matrices(reference, levels, require_trials=True)
    other, right = _trial_matrices(candidate, levels, require_trials=True)
    if (questions != other or set(left) != set(levels) or set(right) != set(levels)
            or any(left[m][1] != right[m][1] for m in levels)):
        raise ValueError("The questions and trial assignments must match.")
    method = scoring["aggregation"]
    details = []
    for m in levels:
        a, b = left[m][0], right[m][0]
        reference_value = _level_reducer(a, method)
        candidate_value = _level_reducer(b, method)
        details.append({"mu": m, "reference_accuracy": reference_value, "candidate_accuracy": candidate_value,
                        "delta_points": 100 * (candidate_value - reference_value),
                        "gained_answers": int((b > a).sum()), "lost_answers": int((b < a).sum())})
    interval = None
    count = len(questions)
    if count > 1:
        rng = np.random.default_rng(seed)
        # Pair whole question clusters. Do not subtract the two marginal CIs.
        deltas = []
        for _ in range(samples):
            draws = np.bincount(rng.integers(0, count, size=count), minlength=count)
            deltas.append(100 * sum(w * (_level_reducer(right[m][0], method, draws) -
                                         _level_reducer(left[m][0], method, draws))
                                    for m, w in zip(levels, weights)))
        interval = np.quantile(deltas, [0.025, 0.975]).tolist()
    return details, interval


def compare_runs(reference, candidate):
    """Compare two direct run directories without accessing any model."""
    reference, candidate = Path(reference), Path(candidate)
    if reference.resolve() == candidate.resolve():
        raise ValueError("Choose two different saved runs.")
    before, contract, first = _load_run(reference)
    after, other_contract, second = _load_run(candidate)
    if before["execution"]["run_id"] == after["execution"]["run_id"]:
        raise ValueError("Both folders contain the same run. Choose two different evaluations.")
    if any(before.get(k) != after.get(k) for k in (
            "dataset_sha256", "experiment_sha256", "score_version", "scoring", "miu_levels", "weights")):
        raise ValueError("Runs use different inputs, trial assignments or scoring. Evaluate the same reviewed experiment.")
    if contract != other_contract:
        raise ValueError("The saved inputs, prompt, parser and generation settings must match.")
    weights = [row["weight"] for row in before["weights"]]
    details, interval = _paired_scores(first, second, before["scoring"], before["miu_levels"], weights)
    for run, key in ((before, "reference_accuracy"), (after, "candidate_accuracy")):
        if not math.isclose(100 * sum(w * row[key] for w, row in zip(weights, details)),
                            run["chameleon_score"], abs_tol=1e-8):
            raise ValueError("Recomputed score disagrees with the saved responses.")
    q = before["question_count"]
    warnings = ["The interval covers sampling of original questions only. Provider defaults may differ across models."]
    if q == 1:
        warnings.append("Only one original question. A question-sampling interval is unavailable.")
    elif q < 30:
        warnings.append("Small question sample. The interval may be unstable or degenerate.")
    return {
        "reference": {"run_id": before["execution"]["run_id"], "model": before["model"], "score": before["chameleon_score"]},
        "candidate": {"run_id": after["execution"]["run_id"], "model": after["model"], "score": after["chameleon_score"]},
        "experiment_sha256": before["experiment_sha256"], "scoring": before["scoring"],
        "delta_points": after["chameleon_score"] - before["chameleon_score"],
        "paired_interval_95": interval, "question_count": q, "paired_responses": len(first),
        "bootstrap": {"unit": "original question", "samples": 1000 if interval else 0, "seed": 42},
        "by_mu": details, "warnings": warnings,
    }


def render_comparison(result):
    from chameleon.cli.reporting import _safe
    interval = result["paired_interval_95"]
    lines = ["CHAMELEON PAIRED COMPARISON"]
    for key in ("reference", "candidate"):
        run = result[key]
        lines.append(f"{key.title()}  {_safe(run['model'])}  {run['score']:.2f}/100  {_safe(run['run_id'])}")
    lines.append(f"Candidate minus reference  {result['delta_points']:+.2f} points")
    if interval:
        lines.append(f"Paired 95% interval  {interval[0]:+.2f} to {interval[1]:+.2f} points")
    lines.extend([f"{result['question_count']} original questions, {result['paired_responses']} paired responses",
                  "μ           Reference  Candidate     Change   Gained    Lost"])
    for row in result["by_mu"]:
        lines.append(f"{row['mu']!s:<10} {row['reference_accuracy']:>9.2%}  {row['candidate_accuracy']:>9.2%}  "
                     f"{row['delta_points']:>+8.2f}  {row['gained_answers']:>7}  {row['lost_answers']:>6}")
    return "\n".join(lines + result["warnings"])


def register_compare(add_command):
    parser = add_command("compare", "Compare two verified runs on the same reviewed variants")
    parser.add_argument("-p", "--project", required=True)
    parser.add_argument("--reference", required=True, metavar="RUN_ID", help="Reference run ID")
    parser.add_argument("--candidate", required=True, metavar="RUN_ID", help="Candidate run ID")
    parser.add_argument("--json", action="store_true", help="Print the complete paired comparison")
    parser.set_defaults(func=cmd_compare)


def cmd_compare(args):
    from chameleon.cli.parity import _project
    from chameleon.cli.validators import ValidationError
    try:
        kernel, project = _project(args)
        result = compare_runs(kernel.latest_report(project, run=args.reference),
                              kernel.latest_report(project, run=args.candidate))
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) if args.json else render_comparison(result))
        return 0
    except (ValueError, OSError, RuntimeError, ValidationError) as exc:
        print(f"Could not compare runs. {exc}", file=sys.stderr)
        return 1


def comparison_panel(st, chosen, reports):
    others = [p.parent for p in reports if p.parent != chosen.parent]
    if not others:
        return
    with st.expander("Compare saved runs"):
        st.caption("The selected result is the candidate. Choose a reference run on the same reviewed inputs. "
                   "No model requests are sent.")
        reference = st.selectbox("Reference run", others, format_func=lambda p: p.name)
        if st.button("Compare runs"):
            try:
                result = compare_runs(reference, chosen.parent)
            except (ValueError, OSError, RuntimeError) as exc:
                st.warning(str(exc))
                return
            st.text(render_comparison(result))
            st.download_button("Download comparison JSON", json.dumps(result, indent=2, ensure_ascii=False),
                               file_name="comparison.json", mime="application/json", on_click="ignore")
