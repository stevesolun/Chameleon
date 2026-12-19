"""Exercise one live local modality per matrix job, outside the text suite."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import zipfile

import pandas as pd

from scripts import release_numeric
from scripts.release_model import sha256, verify_binary_results, verify_report_exports


# Keep this out of the text-only server job. Its gate rejects even skipped
# test cases. Each separate media job must collect and pass this exact test.
__test__ = os.environ.get("CHAMELEON_MEDIA_TEST") == "1"
if __test__:
    from tests.browser import test_workbench as browser
    from tests.browser.test_workbench import expect, workbench  # noqa: F401


def _fixture(scratch, modality):
    if modality in release_numeric.FIXTURES:
        fixture = release_numeric.FIXTURES[modality]
        path = scratch / "measurements.csv"
        path.write_bytes(fixture["csv"].encode())
        return {"question_id": "readings", "subject": "Measurements", "question": fixture["question"],
                "answer_options": json.dumps(fixture["choices"]), "correct_answer": fixture["answer"],
                "asset_path": str(path), "invariants": fixture["invariant"]}
    from scripts.release_media import fixture_rows
    return fixture_rows(scratch, modality)[0]


def _check_variants(project, manifest, modality, downloaded):
    """Read the actual files referenced by the dashboard before approving."""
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


def _check_exports(evidence, manifest, modality, hashes):
    with zipfile.ZipFile(evidence / "run.zip") as archive:
        markdown, pdf = evidence / "REPORT.md", evidence / "REPORT.pdf"
        assert archive.read("REPORT.md") == markdown.read_bytes()
        assert archive.read("final_report/REPORT.pdf") == pdf.read_bytes()
        summary = json.loads(archive.read("score.json"))
        exports = verify_report_exports(markdown, pdf, summary)
        assert summary["status"] == "complete" and not summary["synthetic_demo"]
        assert summary["run_metadata"]["modality"] == modality
        assert summary["run_metadata"]["endpoint"] == browser.ENDPOINT
        assert summary["run_metadata"]["provider"] == "openai-compatible"
        assert summary["semantic_review"] == {"approved": 1, "expected": 1, "rejected": 0}
        probe, = json.loads(archive.read("connection_checks.json"))["receipts"]
        assert probe["modality"] == modality and probe["model"] == browser.MODEL
        assert probe["request_message"] == manifest["question"] and probe["response"].strip()
        events = [json.loads(line) for line in archive.read("events.jsonl").splitlines()]
        ids = [e["telemetry"]["response_id"] for e in events if e["event"] == "row_completed"]
        assert len(ids) == len(set(ids)) == 2 and all(ids)
        rows = verify_binary_results(archive.read("results.csv").decode(), expected=2, completed=2)
        rows.sort(key=lambda row: float(row["mu"]))
        assert [float(row["mu"]) for row in rows] == [0, 1]
        assert [row["asset_sha256"] for row in rows] == hashes
        for row in rows:
            assert row["target_model_name"] == browser.MODEL and row["response_source"] == "target_evaluation"
            assert row["expected_answer"] == manifest["correct_answer"]
            if modality not in release_numeric.FIXTURES:
                assert row["model_answer"] in json.loads(manifest["answer_options"])
        # One original, one transformed asset, equal weights, no scored probe.
        assert summary["chameleon_score"] == 50 * sum(int(row["is_correct"]) for row in rows)
        return summary["execution"]["run_id"], exports


def test_media_benchmark_inference(workbench):
    page, evidence, scratch, _ = workbench
    modality = os.environ["CHAMELEON_MEDIA_MODALITY"]
    name = f"browser-{modality}"
    manifest = _fixture(scratch, modality)
    asset = Path(manifest["asset_path"])
    csv = scratch / "questions.csv"
    pd.DataFrame([dict(manifest, asset_path=asset.name)]).to_csv(csv, index=False)
    titles = {"image": "Images", "audio": "Audio", "video": "Video",
              "time_series": "Time series", "sensor": "Sensor data"}
    browser.check(page, "radio", "All settings")
    browser.select(page, "Modality", titles[modality])
    browser.check(page, "radio", "Custom μ grid")
    browser.enter(page, "μ values", "0,1")
    browser.enter(page, "Variants per question per nonzero μ (N)", "1")
    browser.select(page, "What changes?", "Asset only")
    if modality == "image":
        browser.select(page, "Asset distortion", "Reduced brightness")
    browser.upload(page, "Assets referenced by asset_path (files or ZIP)", asset)
    if modality in release_numeric.FIXTURES:
        browser.create(page, csv, name)
    else:
        browser.upload(page, "Questions CSV", csv)
        browser.enter(page, "Project name", name)
        browser.select(page, "Target provider", "Local / OpenAI-compatible")
        browser.select(page, "Target local server preset", "Chameleon local media")
        expect(page.get_by_label("Target API base URL", exact=True)).to_have_value(browser.ENDPOINT)
        expect(page.get_by_label("Target model name", exact=True)).to_have_value(browser.MODEL)
        page.get_by_role("button", name="Create project", exact=True).click()
        expect(page.get_by_text(f"{name} is selected.", exact=False)).to_be_visible()
    browser.tab(page, "2 · Distortion & review")
    expect(page.get_by_text("Asset-only distortion runs locally.", exact=False)).to_be_visible()
    page.get_by_role("button", name="Generate missing variants", exact=True).click()
    browser.wait_for_operation(page, ["needs_review"])
    browser.select(page, "Variant to inspect", re.compile("μ=1"))
    expect(page.get_by_label("Question presented to the model", exact=True)).to_be_disabled()
    if modality in ("audio", "video"):
        expect(page.locator(modality).filter(visible=True)).to_have_count(2)
    elif modality == "image":
        expect(page.get_by_test_id("stImage").filter(visible=True)).to_have_count(2)
    else:
        # The review table followed by the original and transformed tables.
        expect(page.get_by_test_id("stDataFrame").filter(visible=True).nth(2)).to_be_visible()
    variants = browser.download(page, "Download variants for external review", evidence / "variants.csv")
    hashes = _check_variants(scratch / "Projects" / name, manifest, modality, variants)
    browser.review(page, "Checked both decoded fixtures. " + manifest["invariants"])

    browser.tab(page, "3 · Evaluate")
    page.get_by_role("button", name="Test model connection", exact=True).click()
    expect(page.get_by_text("Connection verified:", exact=False)).to_be_visible(timeout=120000)
    browser.settled(page)
    run = page.get_by_role("button", name="Run benchmark", exact=True)
    expect(run).to_be_disabled()
    browser.check(page, "checkbox", re.compile("Send the reviewed questions"))
    expect(run).to_be_enabled()
    run.click()
    browser.wait_for_operation(page, ["completed"])
    browser.tab(page, "4 · Results")
    page.get_by_role("button", name="Verify saved run", exact=True).click()
    expect(page.get_by_text("Run evidence verified.", exact=True)).to_be_visible()
    browser.capture_top(page, evidence / "results.png")
    browser.download(page, "Download Markdown", evidence / "REPORT.md")
    page.get_by_role("button", name="Prepare PDF", exact=True).click()
    expect(page.get_by_role("button", name="Download PDF", exact=True)).to_be_enabled(timeout=60000)
    browser.download(page, "Download PDF", evidence / "REPORT.pdf")
    browser.download(page, "Download complete run", evidence / "run.zip")
    run_id, exports = _check_exports(evidence, manifest, modality, hashes)
    cli = subprocess.run([sys.executable, "-m", "chameleon", "--projects-dir", str(scratch / "Projects"),
                          "verify", "-p", name, "--run", run_id, "--json"],
                         text=True, capture_output=True, encoding="utf-8", timeout=90)
    assert cli.returncode == 0, (cli.stdout, cli.stderr)
    verified = json.loads(cli.stdout)
    assert verified["ok"] and verified["run_id"] == run_id
    assert verified["completed"] == verified["rows"] == 2 and verified["score"] == exports["score"]
    # Repeat the reviewed inputs through the installed CLI. A second run may
    # answer differently. Compare inputs and pairings, never force equal scores.
    prefix = [sys.executable, "-m", "chameleon", "--projects-dir", str(scratch / "Projects")]
    repeated = subprocess.run([*prefix, "evaluate", "-p", name, "--mode", "direct", "--json",
                               "--markdown", str(evidence / "repeat.md"), "--pdf", str(evidence / "repeat.pdf")],
                              text=True, capture_output=True, encoding="utf-8", timeout=180)
    assert repeated.returncode == 0, (repeated.stdout, repeated.stderr)
    report = json.loads(repeated.stdout)["summary"]
    second = report["execution"]["run_id"]
    assert second != run_id and report["coverage"]["completed"] == 2
    verify_report_exports(evidence / "repeat.md", evidence / "repeat.pdf", report)
    compared = subprocess.run([*prefix, "compare", "-p", name, "--reference", run_id, "--candidate", second, "--json"],
                              text=True, capture_output=True, encoding="utf-8", timeout=90)
    assert compared.returncode == 0, (compared.stdout, compared.stderr)
    pair = json.loads(compared.stdout)
    assert pair["paired_responses"] == 2 and pair["question_count"] == 1
    result = {"modality": modality, "model": browser.MODEL, "exports": exports,
              "verification": verified, "comparison": pair}
    (evidence / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("REAL_UI_MEDIA_RESULT=" + json.dumps(result))
