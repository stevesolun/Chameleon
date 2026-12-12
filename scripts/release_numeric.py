"""Opt-in real inference over two small, task-checked numeric CSV fixtures.

Numeric modules use complete CSV text. This does not claim support for raw
sensor streams or native signal tensors.
"""

from collections import Counter
import csv
import io
import json
import math
from pathlib import Path

import pandas as pd

from chameleon.kernel import BenchmarkKernel
from chameleon.pdf_report import render_pdf
from chameleon.verification import verify_run

if __package__:
    from .release_model import BASE_URL, MODEL_ALIAS, sha256, verify_binary_results, verify_report_exports
else:
    from release_model import BASE_URL, MODEL_ALIAS, sha256, verify_binary_results, verify_report_exports


LEVELS = [0.0, 0.5, 1.0]
FIXTURES = {
    "time_series": {
        "csv": "time,temperature\n0,8\n1,28\n2,12\n",
        "units": {"time": "seconds", "temperature": "C"},
        "question": "At which time in seconds is the temperature highest?",
        "choices": {"A": "0", "B": "1", "C": "2"}, "answer": "B",
        "invariant": "The unique maximum temperature occurs at time 1.",
    },
    "sensor": {
        "csv": "time,left,right\n0,42,9\n1,55,6\n2,48,10\n",
        "units": {"time": "seconds", "left": "lux", "right": "lux"},
        "question": "Which light sensor has a higher reading at every recorded time?",
        "choices": {"A": "left", "B": "right"}, "answer": "A",
        "invariant": "At all three timestamps the left reading exceeds the right reading.",
    },
}


def _inspect(modality, table):
    """Check the answer from the actual numbers, independently of the transform."""
    rows = list(csv.reader(io.StringIO(table), strict=True))
    if (len(rows) != 4 or rows[0] != list(FIXTURES[modality]["units"])
            or any(len(r) != len(rows[0]) for r in rows[1:])
            or [r[0] for r in rows[1:]] != ["0", "1", "2"]):
        raise ValueError("Numeric release fixture lost columns or timestamps.")
    signals = [[float(v) for v in r[1:]] for r in rows[1:]]
    if not all(math.isfinite(v) for r in signals for v in r):
        raise ValueError("Nonfinite numeric release fixture.")
    if modality == "time_series":
        valid = signals[1][0] > max(signals[0][0], signals[2][0])
        answer = "1"
    else:
        valid = all(left > right for left, right in signals)
        answer = "left"
    fixture = FIXTURES[modality]
    if not valid or fixture["choices"][fixture["answer"]] != answer:
        raise ValueError("Numeric release fixture changed the correct answer.")
    return signals


def _review(kernel, project, modality, source):
    fixture = FIXTURES[modality]
    variants = kernel.load_variants(project)
    seen = {}
    for row in variants.itertuples():
        path = project.project_dir / row.asset_path
        raw = path.read_bytes()
        signals = _inspect(modality, raw.decode("utf-8"))
        if (row.miu not in LEVELS or row.miu in seen or row.question_mu != 0 or row.media_mu != row.miu
                or row.distorted_question != fixture["question"] or row.answer != fixture["answer"]
                or json.loads(row.options_json) != fixture["choices"] or sha256(path) != row.asset_sha256
                or row.original_asset_sha256 != sha256(source)):
            raise ValueError("Unexpected numeric fixture input or fingerprint.")
        if row.miu == 0:
            if raw != source.read_bytes() or row.semantic_review != "baseline":
                raise ValueError("Baseline must preserve the original CSV bytes.")
        elif row.semantic_review != "unreviewed":
            raise ValueError("Every new numeric distortion requires review.")
        seen[row.miu] = {"asset_sha256": row.asset_sha256, "signals": signals}
    distinct = {tuple(map(tuple, item["signals"])) for item in seen.values()}
    if sorted(seen) != LEVELS or len(distinct) != len(LEVELS):
        raise ValueError("Expected two distinct numerical perturbations of the baseline.")
    kernel.review_variants(project, reviewer="Numeric release fixture check",
                           reason="Read all three tables and independently checked the values. " + fixture["invariant"])
    return seen


def _exercise(directory, modality):
    directory.mkdir(parents=True)
    fixture = FIXTURES[modality]
    source = directory / "measurements.csv"
    source.write_bytes(fixture["csv"].encode())
    questions = pd.DataFrame([{
        "question_id": "readings", "question": fixture["question"], "subject": "Measurement",
        "answer_options": json.dumps(fixture["choices"]), "correct_answer": fixture["answer"],
        "asset_path": str(source), "invariants": fixture["invariant"],
    }])
    kernel = BenchmarkKernel(directory / "projects")
    project = kernel.create_project(questions, "readings", MODEL_ALIAS, LEVELS, variants=1, modality=modality,
                                    provider="openai-compatible", base_url=BASE_URL,
                                    experiment={"axis": "media", "transform": "jitter", "seed": 7})
    project = kernel.configure(project, transport={"units": fixture["units"]})
    generated = kernel.generate_variants(project)
    if generated["status"] != "complete":
        raise ValueError("Numeric fixture generation did not finish.")
    checked_assets = _review(kernel, project, modality, source)
    output = kernel.evaluate(project)
    run = output["score"].parent
    verified = verify_run(run)
    assert verified["ok"] and verified["completed"] == 3, verified
    score = json.loads(output["score"].read_text(encoding="utf-8"))
    assert score["status"] == "complete" and not score["synthetic_demo"]
    assert score["semantic_review"] == {"approved": 2, "expected": 2, "rejected": 0}
    metadata = score["run_metadata"]
    assert metadata["provider"] == "openai-compatible" and metadata["endpoint"] == BASE_URL
    assert metadata["input_representation"] == "complete-csv-text" and metadata["modality"] == modality
    assert score["experimental_design"]["settings"]["transport"]["units"] == fixture["units"]
    rows = verify_binary_results(output["results"].read_text(encoding="utf-8"), expected=3, completed=3)
    outcomes = {}
    for row in rows:
        level = float(row["mu"])
        assert row["target_model_name"] == MODEL_ALIAS and row["response_source"] == "target_evaluation"
        assert row["asset_sha256"] == checked_assets[level]["asset_sha256"]
        outcomes[level] = int(row["is_correct"])
    assert sorted(outcomes) == LEVELS
    assert [r["accuracy"] for r in score["accuracy_by_miu"]] == [outcomes[level] for level in LEVELS]
    calculated = 100 * sum(outcomes.values()) / len(LEVELS)
    assert math.isclose(calculated, score["chameleon_score"], abs_tol=1e-12)
    events = kernel.run_events(project, run.name)
    starts = Counter(e["row_id"] for e in events if e["event"] == "row_started")
    done = [e for e in events if e["event"] == "row_completed"]
    assert len(starts) == 3 and set(starts.values()) == {1} and Counter(e["row_id"] for e in done) == starts
    ids = [e["telemetry"]["response_id"] for e in done]
    assert all(ids) and len(set(ids)) == 3
    usage = {key: sum(e["telemetry"]["usage"][key] for e in done)
             for key in ("input_tokens", "output_tokens", "total_tokens")}
    assert score["usage_coverage"]["reported_requests"] == 3
    assert all(value > 0 and value == score["usage"][key] for key, value in usage.items())
    final = run / "final_report"
    pdf = final / "REPORT.pdf"
    pdf.write_bytes(render_pdf(run))
    exports = verify_report_exports(final / "REPORT.md", pdf, score)
    return {"run_id": run.name, "model": MODEL_ALIAS, "modality": modality, "mu": LEVELS,
            "transport": metadata["input_representation"], "target_responses": len(done), "usage": usage,
            "correct": sum(outcomes.values()), "accuracy_by_mu": outcomes, "score": calculated,
            "reviewed_invariant": fixture["invariant"], "checked_tables": checked_assets,
            "reports": exports, "results_sha256": sha256(output["results"]), "verified": verified["ok"]}


def journey(root):
    """Exercise both numeric modules on the existing llama.cpp release server."""
    directory = Path(root).resolve() / "evidence" / "numeric"
    results = {modality: _exercise(directory / modality, modality) for modality in FIXTURES}
    output = {"model": MODEL_ALIAS, "target_responses": sum(item["target_responses"] for item in results.values()),
              "modules": results}
    (directory / "verification.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print("REAL_NUMERIC_JOURNEY=" + json.dumps(output), flush=True)
    return output
