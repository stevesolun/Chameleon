"""Opt-in Chromium journeys, including real local-model HTTP inference.

Run with CHAMELEON_BROWSER_TESTS=1 and a running OpenAI-compatible model.
Requires `pip install playwright` and `python -m playwright install chromium`.
Ordinary regression runs neither launch a server nor download a model/browser.
"""

import io
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen
import zipfile

import pandas as pd
import pytest

if os.environ.get("CHAMELEON_BROWSER_TESTS") != "1":
    pytest.skip("Real browser/model release journey is opt-in", allow_module_level=True)

playwright = pytest.importorskip("playwright.sync_api")
expect = playwright.expect
MODEL = os.environ.get("CHAMELEON_MODEL_ID", "chameleon-ci")
ENDPOINT = os.environ.get("CHAMELEON_MODEL_BASE_URL", "http://127.0.0.1:8080/v1")


@pytest.fixture
def workbench(tmp_path, request):
    """Start the installed UI and retain traces, screenshots and downloaded evidence."""
    import chameleon.ui

    evidence = Path(os.environ.get("CHAMELEON_BROWSER_ARTIFACTS", "browser-artifacts")).resolve() / request.node.name
    evidence.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    log = (evidence / "streamlit.log").open("w", encoding="utf-8")
    process = subprocess.Popen([
        sys.executable, "-m", "streamlit", "run", str(Path(chameleon.ui.__file__)),
        "--server.address", "127.0.0.1", "--server.port", str(port),
        "--server.headless", "true", "--browser.gatherUsageStats", "false",
        "--global.e2eTest", "true",
        "--", "--projects-dir", str(tmp_path / "Projects"),
    ], stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if process.poll() is not None:
                pytest.fail("Streamlit exited before becoming healthy; see streamlit.log")
            try:
                with urlopen(url + "/_stcore/health", timeout=2) as response:
                    if response.read().strip() == b"ok":
                        break
            except (URLError, TimeoutError):
                pass
            time.sleep(.25)
        else:
            pytest.fail("Streamlit did not become healthy within 90 seconds")
        with playwright.sync_playwright() as manager:
            browser = manager.chromium.launch(headless=True)
            context = browser.new_context(accept_downloads=True, viewport={"width": 1440, "height": 1100})
            context.tracing.start(screenshots=True, snapshots=True, sources=True)
            page = context.new_page()
            page.set_default_timeout(30000)
            page.goto(url)
            expect(page.get_by_role("heading", name="🦎 Chameleon", exact=True)).to_be_visible()
            settled(page)
            try:
                yield page, evidence, tmp_path
                expect(page.get_by_test_id("stException")).to_have_count(0)
            finally:
                (evidence / "page.html").write_text(page.content(), encoding="utf-8")
                print("BROWSER_FINAL_VISIBLE_TEXT", page.locator("body").inner_text()[-10000:])
                page.screenshot(path=str(evidence / "final-page.png"), full_page=True)
                context.tracing.stop(path=str(evidence / "trace.zip"))
                context.close()
                browser.close()
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
        log.close()


def settled(page):
    """Wait for Streamlit's debounced widget update and finished script render.

    Streamlit's own e2e runner uses these connection/script state attributes:
    https://github.com/streamlit/streamlit/blob/develop/e2e_playwright/conftest.py
    """
    page.wait_for_timeout(250)
    expect(page.get_by_test_id("stApp")).to_have_attribute("data-test-connection-state", "CONNECTED", timeout=30000)
    expect(page.get_by_test_id("stApp")).to_have_attribute("data-test-script-state", "notRunning", timeout=240000)
    expect(page.get_by_test_id("stSkeleton")).to_have_count(0)


def tab(page, name):
    settled(page)
    page.get_by_role("tab", name=name, exact=True).click()


def expander(page, label, expanded=True):
    settled(page)
    container = page.get_by_test_id("stExpander").filter(has=page.get_by_text(label, exact=True))
    details = container.locator("details")
    if (details.get_attribute("open") is not None) != expanded:
        container.locator("summary").click()
    if expanded:
        expect(details).to_have_attribute("open", "")
    else:
        expect(details).not_to_have_attribute("open", "")
    return container


def check(page, role, label):
    # Streamlit uses visually hidden native inputs inside React Aria labels.
    # Click the label a person sees, then verify the native checked state.
    control = page.get_by_role(role, name=label, exact=isinstance(label, str))
    if not control.is_checked():
        page.get_by_text(label, exact=isinstance(label, str)).click()
    settled(page)
    expect(control).to_be_checked()


def select(page, label, option):
    settled(page)
    container = page.get_by_test_id("stSelectbox").filter(has=page.get_by_text(label, exact=True)).filter(visible=True)
    control = container.locator("input")
    dropdown = page.get_by_test_id("stSelectboxVirtualDropdown")
    try:
        # Match Streamlit's own selectbox helper: focus/click followed by
        # ArrowDown opens a freshly mounted searchable dropdown reliably.
        # Only retry opening the menu; never replace or force an option choice.
        for attempt in range(3):
            if control.get_attribute("aria-expanded") != "true":
                control.click()
                if control.get_attribute("aria-expanded") != "true":
                    control.press("ArrowDown")
            try:
                expect(dropdown).to_be_visible(timeout=2000)
                break
            except AssertionError:
                if attempt == 2:
                    raise
                control.press("Escape")
                settled(page)
        if isinstance(option, str):
            control.fill(option)
        dropdown.get_by_role("option", name=option, exact=isinstance(option, str)).click()
    except Exception:
        print("SELECT_DIAGNOSTIC", label, str(option), "options=", page.get_by_role("option").all_text_contents(),
              "widget=", container.inner_text())
        raise
    settled(page)
    expect(control).to_have_value(option)


def enter(page, label, value):
    settled(page)
    control = page.get_by_label(label, exact=True)
    control.fill(value)
    control.press("Tab")
    settled(page)
    expect(control).to_have_value(value)


def upload(page, label, path):
    settled(page)
    page.get_by_test_id("stFileUploader").filter(has=page.get_by_text(label, exact=True)).locator("input[type=file]").set_input_files(str(path))
    settled(page)


def download(page, label, destination):
    settled(page)
    with page.expect_download() as info:
        page.get_by_role("button", name=label, exact=True).click()
    info.value.save_as(str(destination))
    settled(page)
    assert destination.is_file() and destination.stat().st_size > 0
    return destination


def create(page, csv_path, name):
    upload(page, "Questions CSV", csv_path)
    enter(page, "Project name", name)
    select(page, "Target provider", "Local / OpenAI-compatible")
    enter(page, "Target API base URL", ENDPOINT)
    enter(page, "Target model name", MODEL)
    page.get_by_role("button", name="Create project", exact=True).click()
    expect(page.get_by_text(f"{name} is selected.", exact=False)).to_be_visible()


def review(page, reason, decision="Approve this variant"):
    enter(page, "Reviewer name", "Release fixture reviewer")
    enter(page, "Review reason", reason)
    action = page.get_by_role("button", name=decision, exact=True)
    expect(action).to_be_enabled()
    action.click()
    settled(page)
    expect(page.get_by_test_id("stException")).to_have_count(0)


def test_text_upload_generation_review_real_inference_and_downloads(workbench):
    page, evidence, scratch = workbench
    source = pd.DataFrame([{
        "question_id": "q1", "subject": "Arithmetic", "question": "What is 2 plus 2?",
        "answer_options": '{"A":"3","B":"4"}', "correct_answer": "B",
    }])
    csv_path = scratch / "questions.csv"
    source.to_csv(csv_path, index=False)
    download(page, "Download CSV template", evidence / "template.csv")
    expect(page.get_by_label("Variants per question per nonzero μ (N)", exact=True)).to_have_value("10")
    check(page, "radio", "Random μ grid")
    enter(page, "Number of random nonzero μ levels", "2")
    enter(page, "μ sampling seed", "17")
    check(page, "radio", "Range μ grid")
    enter(page, "μ range (start-end:step)", "0-1:1")
    check(page, "radio", "Custom μ grid")
    enter(page, "μ values", "1")
    enter(page, "Variants per question per nonzero μ (N)", "2")
    for choice in ("Mean accuracy", "Mean of per-question medians", "Median of N trial accuracies"):
        select(page, "Accuracy aggregation", choice)
    select(page, "Weight across μ levels", "Severity weighting: exp(2μ)")
    select(page, "Weight across μ levels", "Equal weight for every μ")
    select(page, "Answer matching", "Require the choice label")
    select(page, "Answer matching", "Accept an exact label or matching choice text")
    create(page, csv_path, "browser-real-model")
    tab(page, "Settings · μ & models")
    expect(page.get_by_label("μ grid", exact=True)).to_have_value("0, 1")
    for label in ("Saved settings as JSON", "Generator connection", "Target connection"):
        expander(page, label, False)
        expander(page, label, True)
    page.get_by_role("button", name="Save experiment settings", exact=True).click()
    expect(page.get_by_text("Settings saved. The UI and CLI now use these values.", exact=True)).to_be_visible()

    tab(page, "2 · Distortion & review")
    generate = page.get_by_role("button", name="Generate missing variants", exact=True)
    expect(generate).to_be_disabled()
    check(page, "checkbox", re.compile("Send original question text"))
    expect(generate).to_be_enabled()
    generate.click()
    expect(page.get_by_text("Variant to inspect", exact=True)).to_be_visible(timeout=240000)
    generated = download(page, "Download variants for external review", evidence / "model-generated-variants.csv")
    raw = pd.read_csv(generated, keep_default_na=False)
    assert len(raw) == 3 and set(raw.miu) == {0, 1}
    assert raw.loc[raw.miu.eq(0), "distorted_question"].item() == source.question.item()
    assert set(raw.loc[raw.miu.gt(0), "trial_index"]) == {1, 2}
    variant_ids = raw.loc[raw.miu.gt(0)].sort_values("trial_index").distortion_id.tolist()

    # This authored correction is reviewed by construction. The unmodified model
    # output remains above as evidence, including any failed-generation slot.
    rewrites = ["Calculate the sum of 2 and 2.", "What is the sum of 2 and 2?"]
    for variant_id, rewrite in zip(variant_ids, rewrites):
        select(page, "Variant to inspect", re.compile(re.escape(variant_id)))
        if page.get_by_label("Question presented to the model", exact=True).input_value() != rewrite:
            enter(page, "Question presented to the model", rewrite)
            save = page.get_by_role("button", name="Save wording", exact=True)
            expect(save).to_be_enabled()
            save.click()
    reason = "Authored fixture rewrite: same sum of 2 and 2, same choices, same correct answer B. Original model draft retained separately; not automatically approved."
    for index, variant_id in enumerate(variant_ids):
        select(page, "Variant to inspect", re.compile(re.escape(variant_id)))
        if index == 0:
            review(page, reason, "Reject this variant")
        review(page, reason)
    approved = download(page, "Download variants for external review", evidence / "reviewed-variants.csv")
    rows = pd.read_csv(approved, keep_default_na=False)
    assert rows.loc[rows.miu.gt(0), "semantic_review"].eq("approved").all()

    # Import a changed, valid wording with an old approval fingerprint. The UI
    # must clear the approval and require a fresh decision on the exact text.
    rows.loc[rows.miu.gt(0), "distorted_question"] = ["Which value equals 2 plus 2?", "Find the total of 2 and 2."]
    candidate = scratch / "edited-variants.csv"
    rows.to_csv(candidate, index=False)
    upload(page, "Or import a complete variants CSV", candidate)
    page.get_by_role("button", name="Import variants", exact=True).click()
    expect(page.get_by_text("Imported. New or changed variants require review; imported approval labels are not trusted.", exact=True)).to_be_visible()
    imported = download(page, "Download variants for external review", evidence / "imported-variants.csv")
    assert pd.read_csv(imported).query("miu > 0").semantic_review.eq("unreviewed").all()
    for variant_id in variant_ids:
        select(page, "Variant to inspect", re.compile(re.escape(variant_id)))
        review(page, "Reviewed authored import: asking which value equals 2 plus 2 preserves the sum, choices and answer B.")

    tab(page, "3 · Evaluate")
    page.get_by_role("button", name="Test model connection", exact=True).click()
    expect(page.get_by_text("Connection verified: the selected model returned a text response.", exact=True)).to_be_visible(timeout=120000)
    run = page.get_by_role("button", name="Run benchmark", exact=True)
    expect(run).to_be_disabled()
    check(page, "checkbox", re.compile("Send the reviewed questions"))
    expect(run).to_be_enabled()
    run.click()
    expect(page.get_by_text("Run saved. Open Results for the score, coverage, and failures.", exact=True)).to_be_visible(timeout=180000)
    tab(page, "4 · Results")
    expect(page.get_by_test_id("stMetric").filter(has=page.get_by_text("Chameleon Score", exact=True))).to_be_visible()
    expect(expander(page, "Score details and provenance")).to_contain_text("score_version")
    expect(page.get_by_role("heading", name="Accuracy and score contribution at each μ", exact=True)).to_be_visible()
    expect(expander(page, "Individual trial accuracies").get_by_test_id("stDataFrame")).to_be_visible()
    expect(expander(page, "Every answer and failure").get_by_test_id("stDataFrame")).to_be_visible()
    expander(page, "Complete explanation and report", False)
    expect(expander(page, "Complete explanation and report").get_by_role("heading", name="Chameleon Benchmark Report", exact=True)).to_be_visible()
    bundle = download(page, "Download complete run", evidence / "ui-report.zip")
    with zipfile.ZipFile(bundle) as archive:
        assert {"REPORT.md", "score.json", "results.csv", "failures.csv"} <= set(archive.namelist())
        summary = json.loads(archive.read("score.json"))
        results = pd.read_csv(io.BytesIO(archive.read("results.csv")))
        assert summary["coverage"]["expected"] == summary["coverage"]["completed"] == 3
        assert summary["scoring"] == {"aggregation": "trial_median", "weighting": "uniform", "answer_policy": "choice"}
        assert set(results.loc[results.miu.gt(0), "trial_index"]) == {1, 2}
        assert summary["chameleon_score"] is not None
        assert results.evaluation_status.isin(["completed", "invalid_answer"]).all()
        assert results.target_model_name.eq(MODEL).all()
        assert set(results.miu) == {0, 1}
        (evidence / "score.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Do not require a high score: poor model answers are legitimate benchmark
    # findings. The release gate is complete, real, attributed requests/reporting.
    print("REAL_UI_MODEL_RESULT", json.dumps({"model": MODEL, "score": summary["chameleon_score"], "coverage": summary["coverage"]}))


def test_image_upload_transform_preview_review_and_archive(workbench):
    from PIL import Image, ImageDraw

    page, evidence, scratch = workbench
    image = Image.new("RGB", (96, 64), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((12, 12, 30, 45), fill="red")
    draw.rectangle((55, 12, 73, 45), fill="red")
    image_path = scratch / "two-rectangles.png"
    image.save(image_path)
    asset_zip = scratch / "assets.zip"
    with zipfile.ZipFile(asset_zip, "w") as archive:
        archive.write(image_path, "two-rectangles.png")
    source = pd.DataFrame([{
        "question_id": "image1", "question": "How many red rectangles appear?",
        "answer_options": '{"A":"One","B":"Two"}', "correct_answer": "B",
        "asset_path": "two-rectangles.png", "invariants": "Keep both red rectangles visible and separate.",
    }])
    source_path = scratch / "image-questions.csv"
    source.to_csv(source_path, index=False)
    select(page, "Modality", "Images")
    check(page, "radio", "Custom μ grid")
    enter(page, "μ values", "0,1")
    enter(page, "Variants per question per nonzero μ (N)", "1")
    select(page, "What changes?", "Asset only")
    select(page, "Asset distortion", "Reduced brightness")
    upload(page, "Assets referenced by asset_path (files or ZIP)", asset_zip)
    create(page, source_path, "browser-images")
    tab(page, "2 · Distortion & review")
    expect(page.get_by_text("Asset-only distortion runs locally.", exact=False)).to_be_visible()
    page.get_by_role("button", name="Generate missing variants", exact=True).click()
    expect(page.get_by_text("Variants generated. Review them before evaluation.", exact=True)).to_be_visible()
    select(page, "Variant to inspect", re.compile("μ=1"))
    expect(page.get_by_test_id("stImage")).to_have_count(2)
    expect(expander(page, "Transform and asset provenance")).to_contain_text("asset_sha256")
    expect(page.get_by_label("Question presented to the model", exact=True)).to_be_disabled()
    review(page, "Known authored two-rectangle fixture: brightness changes pixel intensity while retaining both separate rectangles and answer B.")
    csv_path = download(page, "Download variants for external review", evidence / "image-variants.csv")
    rows = pd.read_csv(csv_path)
    transformed = rows.query("miu > 0").iloc[0]
    assert transformed.semantic_review == "approved"
    assert transformed.asset_sha256 != transformed.original_asset_sha256
    assert transformed.question_mu == 0 and transformed.media_mu == 1
    tab(page, "Settings · μ & models")
    enter(page, "μ grid", "0,0.5,1")
    page.get_by_role("button", name="Save experiment settings", exact=True).click()
    expect(page.get_by_text("Changing μ, variants or transforms requires resetting generated variants.", exact=False)).to_be_visible()
    check(page, "checkbox", "Archive existing variants and their reviews if the experiment design changes")
    page.get_by_role("button", name="Save experiment settings", exact=True).click()
    expect(page.get_by_text("Settings saved. The UI and CLI now use these values.", exact=True)).to_be_visible()
    archived = list((scratch / "Projects" / "browser-images" / "variant_history").rglob("distortions_complete.csv"))
    assert len(archived) == 1
