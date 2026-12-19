"""Exercise installed CLI entry points on the same fixtures as the dashboard."""

import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

from scripts import release_numeric
from scripts.release_model import sha256, verify_binary_results, verify_report_exports


def check_variants(project, manifest, modality, downloaded):
    """Read the actual files referenced by the exported review CSV before approving."""
    rows = pd.read_csv(downloaded, keep_default_na=False).sort_values("miu")
    assert rows.miu.tolist() == [0, 1] and rows.media_mu.tolist() == [0, 1]
    assert rows.semantic_review.tolist() == ["baseline", "unreviewed"]
    assert rows.question_mu.eq(0).all() and rows.distorted_question.eq(manifest["question"]).all()
    assert rows.answer.eq(manifest["correct_answer"]).all()
    assert all(json.loads(v) == json.loads(manifest["answer_options"]) for v in rows.options_json)
    paths = [project / path for path in rows.asset_path]
    hashes = [sha256(path) for path in paths]
    assert hashes == rows.asset_sha256.tolist() and hashes[0] != hashes[1]
    assert hashes[0] == sha256(manifest["asset_path"])
    if modality in release_numeric.FIXTURES:
        signals = [release_numeric._inspect(modality, path.read_text(encoding="utf-8")) for path in paths]
        assert signals[0] != signals[1]
    else:
        from scripts.release_media import inspect_fixture
        original, changed = [inspect_fixture(path, modality, manifest["correct_answer"]) for path in paths]
        assert 0 < changed < original
    return hashes


def measure(csv_text, summary, manifest, modality, hashes, model):
    rows = verify_binary_results(csv_text, expected=2, completed=2)
    rows.sort(key=lambda row: float(row["mu"]))
    assert [float(row["mu"]) for row in rows] == [0, 1]
    assert [row["asset_sha256"] for row in rows] == hashes
    for row in rows:
        assert row["target_model_name"] == model and row["response_source"] == "target_evaluation"
        assert row["expected_answer"] == manifest["correct_answer"]
        if modality not in release_numeric.FIXTURES:
            assert row["model_answer"] in json.loads(manifest["answer_options"])
    # One original, one transformed asset, equal weights, no scored probe.
    bits = [int(row["is_correct"]) for row in rows]
    assert summary["chameleon_score"] == 50 * sum(bits)
    assert [entry["accuracy"] for entry in summary["accuracy_by_miu"]] == bits
    return {"correct": sum(bits), "total": len(bits), "by_mu": bits, "score": summary["chameleon_score"]}


def cli(project, command, *args):
    selection = ["--name", project.name] if command == "init" else ["-p", project.name, "--json"]
    proc = subprocess.run([sys.executable, "-m", "chameleon", "--projects-dir", project.parent,
                           command, *selection, *args], stdin=subprocess.DEVNULL,
                          capture_output=True, encoding="utf-8", timeout=180)
    assert proc.returncode == 0, (command, proc.stdout, proc.stderr)
    if command != "init":
        return json.loads(proc.stdout)


def verify(project, run_id, score):
    verified = cli(project, "verify", "--run", run_id)
    assert verified["ok"] and verified["run_id"] == run_id
    assert verified["completed"] == verified["rows"] == 2 and verified["score"] == score
    return verified


def evaluate(project, destination, manifest, modality, hashes, endpoint, model):
    markdown, pdf = destination.with_suffix(".md"), destination.with_suffix(".pdf")
    report = cli(project, "evaluate", "--mode", "direct", "--markdown", markdown, "--pdf", pdf)
    summary = report["summary"]
    assert summary["status"] == "complete" and not summary["synthetic_demo"]
    assert summary["semantic_review"] == {"approved": 1, "expected": 1, "rejected": 0}
    metadata = summary["run_metadata"]
    assert metadata["modality"] == modality and metadata["endpoint"] == endpoint
    assert metadata["provider"] == "openai-compatible" and metadata["model"] == model
    run_id = summary["execution"]["run_id"]
    verify(project, run_id, summary["chameleon_score"])
    verify_report_exports(markdown, pdf, summary)
    run = Path(report["run_directory"])
    assert run.resolve() == (project / "results" / "direct" / run_id).resolve()
    results = (run / "results.csv").read_text(encoding="utf-8")
    destination.with_suffix(".csv").write_text(results, encoding="utf-8")
    return run_id, measure(results, summary, manifest, modality, hashes, model)


def fresh_project(project, csv, evidence, manifest, modality, hashes, endpoint, model):
    """Recreate the experiment from the input manifest, without saved UI state."""
    target = (["--provider", "openai-compatible", "--model", model] if modality in release_numeric.FIXTURES
              else ["--local-server", "media"])
    cli(project, "init", "--yes", "--data", csv, "--modality", modality, "--base-url", endpoint,
        "--axis", "media", "--mu", "0,1", "--variants", "1", *target)
    assert cli(project, "distort", "--yes")["status"] == "complete"
    exported = evidence / "cli-variants.csv"
    cli(project, "review", "--export", exported)
    assert check_variants(project, manifest, modality, exported) == hashes
    cli(project, "review", "--all", "--approve", "--reviewer", "Decoded fixture check",
        "--reason", manifest["invariants"])
    probe = cli(project, "connect")
    assert probe["status"] == "connected" and probe["modality"] == modality and probe["model"] == model
    assert probe["request_message"] == manifest["question"] and probe["response"].strip()
    return evaluate(project, evidence / "fresh", manifest, modality, hashes, endpoint, model)
