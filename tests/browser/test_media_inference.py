"""Exercise one live local modality per matrix job, outside the text suite."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
import os
from pathlib import Path
import re
import zipfile

import pandas as pd

from scripts import release_numeric
from scripts.release_model import sha256, verify_report_exports
from tests.browser import media_cli


# Keep this out of the text-only server job. Its gate rejects even skipped
# test cases. Each separate media job must collect and pass this exact test.
__test__ = os.environ.get("CHAMELEON_MEDIA_TEST") == "1"
if __test__:
    import pytest
    from tests.browser import test_workbench as browser
    from tests.browser.test_workbench import expect, workbench  # noqa: F401


    @pytest.fixture
    def numeric_calls(monkeypatch):
        """Compare the actual JSON sent by both clients to the local text model."""
        endpoint = browser.ENDPOINT
        if os.environ["CHAMELEON_MEDIA_MODALITY"] not in release_numeric.FIXTURES:
            yield None
            return
        if urlsplit(endpoint).hostname not in {"127.0.0.1", "localhost", "::1"}:
            pytest.fail("Numeric release checks require a local model server")
        calls = []

        class Recorder(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                request = Request(endpoint.rstrip("/") + "/chat/completions", body,
                                  {"Content-Type": "application/json", "Authorization": "Bearer local-release"})
                with urlopen(request, timeout=120) as response:
                    payload = response.read()
                    reply = json.loads(payload)["choices"][0]["message"]["content"]
                    calls.append((json.loads(body), reply))
                    self.send_response(response.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Recorder) as proxy:
            thread = threading.Thread(target=proxy.serve_forever, daemon=True)
            thread.start()
            monkeypatch.setattr(browser, "ENDPOINT", f"http://127.0.0.1:{proxy.server_port}/v1")
            try:
                yield calls
            finally:
                proxy.shutdown()
                thread.join(timeout=10)


def _compare_numeric_requests(calls, evidence):
    # A probe, two dashboard answers, two CLI answers, then a fresh CLI probe and two answers.
    assert len(calls) == 8
    groups = [calls[1:3], calls[3:5], calls[6:8]]
    bodies = [[request for request, reply in group] for group in groups]
    assert bodies[0] == bodies[1] == bodies[2], "Scored requests differed across clients"
    assert bodies[0][0]["messages"] != bodies[0][1]["messages"]
    with zipfile.ZipFile(evidence / "run.zip") as bundle:
        data = [bundle.read("results.csv"), (evidence / "repeat.csv").read_bytes(),
                (evidence / "fresh.csv").read_bytes()]
    replies = []
    for group, csv_bytes in zip(groups, data):
        rows = media_cli.verify_binary_results(csv_bytes.decode("utf-8"), expected=2, completed=2)
        observed = [reply.strip() for request, reply in group]
        assert observed == [row["raw_model_answer"].strip() for row in rows]
        replies.append(observed)
    return {"identical_requests": True, "replies_in_run_order": replies}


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
        measured = media_cli.measure(archive.read("results.csv").decode(), summary, manifest,
                                     modality, hashes, browser.MODEL)
        return summary["execution"]["run_id"], exports, measured


def _play_previews(page, modality, hashes, evidence):
    """Test both players, including the download path on Chromium without H.264."""
    if modality == "video":
        for label, digest in zip(("original", "presented"), hashes):
            path = browser.download(page, f"Download {label} asset", evidence / f"{label}.mp4")
            assert sha256(path) == digest
        if not page.evaluate("""() => document.createElement('video').canPlayType('video/mp4; codecs="avc1.64001F"')"""):
            return "download only (H.264 unavailable)"
    players = page.locator(modality).filter(visible=True)
    expect(players).to_have_count(2)
    for player in players.all():
        player.scroll_into_view_if_needed()
        player.evaluate("""el => {
            el.muted = true;
            return Promise.race([el.play(), new Promise((_, reject) =>
                setTimeout(() => reject(new Error("Playback failed to start")), 15000))]);
        }""")
        page.wait_for_function("el => el.error || el.currentTime > 0.1", arg=player.element_handle(), timeout=15000)
        assert player.evaluate("(el) => { el.pause(); return !el.error && Math.abs(el.duration - 2) < 0.1; }")
    return "played"


def test_media_benchmark_inference(workbench, capsys, numeric_calls):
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
    project = scratch / "Projects" / name
    hashes = media_cli.check_variants(project, manifest, modality, variants)
    playback = _play_previews(page, modality, hashes, evidence) if modality in ("audio", "video") else None
    browser.capture_top(page, evidence / "review.png")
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
    run_id, exports, dashboard = _check_exports(evidence, manifest, modality, hashes)
    verified = media_cli.verify(project, run_id, exports["score"])
    # Pair only runs on the same reviewed project. A fresh run may answer differently.
    inputs = (manifest, modality, hashes, browser.ENDPOINT, browser.MODEL)
    second, repeated = media_cli.evaluate(project, evidence / "repeat", *inputs)
    assert second != run_id
    pair = media_cli.cli(project, "compare", "--reference", run_id, "--candidate", second)
    assert pair["paired_responses"] == 2 and pair["question_count"] == 1
    assert pair["reference"]["score"] == dashboard["score"] and pair["candidate"]["score"] == repeated["score"]
    fresh_id, fresh = media_cli.fresh_project(project.with_name(f"cli-{modality}"), csv, evidence, *inputs)
    assert fresh_id not in (run_id, second)
    measured = {"modality": modality, "model": browser.MODEL, "mu": [0, 1],
                "dashboard": dashboard, "repeat_cli": repeated, "fresh_cli": fresh}
    if numeric_calls is not None:
        measured["numeric_inference"] = _compare_numeric_requests(numeric_calls, evidence)
    if playback:
        measured["playback"] = playback
    result = {**measured, "exports": exports, "verification": verified, "comparison": pair,
              "fresh_run_id": fresh_id}
    (evidence / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with capsys.disabled():
        print("REAL_UI_MEDIA_RESULT=" + json.dumps(measured), flush=True)
