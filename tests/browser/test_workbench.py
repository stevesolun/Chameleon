"""Opt-in Chromium journeys, including real local-model HTTP inference.

Run with CHAMELEON_BROWSER_TESTS=1 and a running OpenAI-compatible model.
Requires `pip install playwright` and `python -m playwright install chromium`.
Ordinary regression runs neither launch a server nor download a model/browser.
"""

import io
import html
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import URLError
from urllib.request import Request, urlopen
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
    command = [
        sys.executable, "-m", "streamlit", "run", str(Path(chameleon.ui.__file__)),
        "--server.address", "127.0.0.1", "--server.port", str(port),
        "--server.headless", "true", "--browser.gatherUsageStats", "false",
        "--global.e2eTest", "true",
        "--", "--projects-dir", str(tmp_path / "Projects"),
    ]
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)

    def healthy():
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

    def restart(page):
        nonlocal process
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        healthy()
        page.goto(url)
        expect(page.get_by_role("heading", name="🦎 Chameleon", exact=True)).to_be_visible()
        settled(page)

    try:
        healthy()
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
                yield page, evidence, tmp_path, restart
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


def capture_top(page, destination):
    """Frame the dashboard from its actual internal scroller, not the last click."""
    settled(page)
    page.get_by_role("heading", name="🦎 Chameleon", exact=True).scroll_into_view_if_needed()
    page.screenshot(path=str(destination), full_page=True)


def expander(page, label, expanded=True):
    settled(page)
    # A rendered Markdown heading can have the same text as an expander.
    # Only the summary element labels its own details, including nested ones.
    details = page.locator("summary").filter(has=page.get_by_text(label, exact=True)).filter(visible=True).locator("xpath=parent::details")
    container = details.locator("..")
    if (details.get_attribute("open") is not None) != expanded:
        details.locator(":scope > summary").click()
    if expanded:
        expect(details).to_have_attribute("open", "")
    else:
        expect(details).not_to_have_attribute("open", "")
    return container


def check(page, role, label, *, scope=None):
    # Streamlit uses visually hidden native inputs inside React Aria labels.
    # Click the label a person sees, then verify the native checked state.
    owner = scope if scope is not None else page
    control = owner.get_by_role(role, name=label, exact=isinstance(label, str))
    if not control.is_checked():
        owner.get_by_text(label, exact=isinstance(label, str)).filter(visible=True).click()
    settled(page)
    expect(control).to_be_checked()


def select(page, label, option):
    settled(page)
    container = page.get_by_test_id("stSelectbox").filter(has=page.get_by_text(label, exact=True)).filter(visible=True)
    control = container.locator("input")
    dropdown = page.get_by_test_id("stSelectboxVirtualDropdown")
    try:
        # Opening the virtual menu and filtering are separate renders. A
        # newly expanded wizard panel can move and close an already visible
        # popup. Wait for the exact option to be actionable before committing
        # one real selection. A missing or disabled choice still fails.
        choice = dropdown.get_by_role("option", name=option, exact=isinstance(option, str))
        for attempt in range(3):
            container.scroll_into_view_if_needed()
            expect(control).to_be_enabled()
            if control.get_attribute("aria-expanded") != "true":
                control.click()
                if control.get_attribute("aria-expanded") != "true":
                    control.press("ArrowDown")
            try:
                expect(dropdown).to_be_visible(timeout=3000)
                if isinstance(option, str):
                    control.fill(option)
                choice.click(trial=True, timeout=4000)
                break
            except (AssertionError, playwright.TimeoutError):
                if attempt == 2:
                    raise
                control.press("Escape")
                settled(page)
        choice.click()
    except Exception:
        print("SELECT_DIAGNOSTIC", label, str(option), "options=", page.get_by_role("option").all_text_contents(),
              "widget=", container.inner_text())
        raise
    settled(page)
    expect(control).to_have_value(option)


def enter(page, label, value, *, scope=None):
    settled(page)
    owner = scope if scope is not None else page
    control = owner.get_by_label(label, exact=True).filter(visible=True)
    control.fill(value)
    control.press("Tab")
    settled(page)
    expect(control).to_have_value(value)


def upload(page, label, path):
    settled(page)
    page.get_by_test_id("stFileUploader").filter(has=page.get_by_text(label, exact=True)).locator("input[type=file]").set_input_files(str(path))
    settled(page)


def download(page, label, destination, *, scope=None):
    settled(page)
    owner = scope if scope is not None else page
    button = owner.get_by_role("button", name=label, exact=True)
    # Finish any pending wizard layout and scroll before the download timer.
    # Require a real click and the browser's download event on the first try.
    button.scroll_into_view_if_needed()
    settled(page)
    expect(button).to_be_enabled()
    with page.expect_download() as info:
        button.click()
    assert info.value.failure() is None, label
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


def wait_for_operation(page, statuses, timeout=240000):
    """Wait for the durable background state, not an early partial CSV render."""
    status = page.get_by_text(re.compile(r"^Operation status:"))
    expect(status).to_contain_text(re.compile(r"Operation status: (" + "|".join(statuses) + r")\b"), timeout=timeout)
    settled(page)
    expect(page.get_by_test_id("stException")).to_have_count(0)


def test_text_upload_generation_review_real_inference_and_downloads(workbench, capsys):
    from scripts.release_model import verify_binary_results, verify_report_exports

    page, evidence, scratch, _ = workbench
    source = pd.DataFrame([{
        "question_id": "q1", "subject": "Arithmetic", "question": "What is 2 plus 2?",
        "answer_options": '{"A":"3","B":"4"}', "correct_answer": "B",
    }])
    csv_path = scratch / "questions.csv"
    source.to_csv(csv_path, index=False)
    download(page, "Download CSV template", evidence / "template.csv")
    upload(page, "Questions CSV", csv_path)
    enter(page, "Project name", "browser-real-model")
    page.get_by_role("button", name="Continue to model connections", exact=True).click()
    settled(page)
    select(page, "Target provider", "Local / OpenAI-compatible")
    enter(page, "Target API base URL", ENDPOINT)
    enter(page, "Target model name", MODEL)
    page.get_by_role("button", name="Back", exact=True).click()
    settled(page)
    expect(page.get_by_label("Project name", exact=True)).to_have_value("browser-real-model")
    page.get_by_role("button", name="Continue to model connections", exact=True).click()
    settled(page)
    expect(page.get_by_label("Target model name", exact=True)).to_have_value(MODEL)
    page.get_by_role("button", name="Continue to experiment settings", exact=True).click()
    settled(page)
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
    page.get_by_role("button", name="Continue to review and launch", exact=True).click()
    settled(page)
    expect(page.get_by_text("3 target responses per model.", exact=False)).to_be_visible()
    expect(page.get_by_role("heading", name="Questions and answers", exact=True)).to_be_visible()
    setup_calculator = expander(page, "Pre-create cost calculator")
    setup_calculator.get_by_role("button", name="Calculate estimate", exact=True).click()
    expect(setup_calculator.get_by_test_id("stMetric").filter(has=page.get_by_text("Estimated experiment cost", exact=True))).to_contain_text("Unavailable")
    download(page, "Download cost estimate", evidence / "pre-create-estimate.json", scope=setup_calculator)
    capture_top(page, evidence / "ui-setup-wizard.png")
    page.get_by_role("button", name="Create project", exact=True).click()
    expect(page.get_by_text("browser-real-model is selected.", exact=False)).to_be_visible()
    tab(page, "Settings · μ & models")
    expect(page.get_by_label("μ grid", exact=True)).to_have_value("0, 1")
    for label in ("Saved settings as JSON", "Generator connection", "Target connection"):
        expander(page, label, False)
        expander(page, label, True)
    page.get_by_role("button", name="Save experiment settings", exact=True).click()
    expect(page.get_by_text("Settings saved. The UI and CLI now use these values.", exact=True)).to_be_visible()
    capture_top(page, evidence / "ui-settings.png")
    expander(page, "Saved settings as JSON")
    configuration = json.loads(download(page, "Download project configuration", evidence / "project-configuration.json").read_text())
    assert configuration["schema_version"] == "chameleon-project-config-v1"
    assert configuration["settings"]["variants"] == 2

    tab(page, "2 · Distortion & review")
    generate = page.get_by_role("button", name="Generate missing variants", exact=True)
    expect(generate).to_be_disabled()
    check(page, "checkbox", re.compile("Send original question text"))
    expect(generate).to_be_enabled()
    generate.click()
    wait_for_operation(page, ["needs_review", "paused"])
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
    calculator = expander(page, "Pre-run cost calculator")
    calculator.get_by_role("button", name="Calculate estimate", exact=True).click()
    expect(calculator.get_by_test_id("stMetric").filter(has=page.get_by_text("Estimated experiment cost", exact=True))).to_contain_text("Unavailable")
    # The metric may already be visible while the old widget tree is
    # being removed. Wait for one usable control after that rerender.
    settled(page)
    refresh = calculator.get_by_role("button", name="Refresh live prices", exact=True)
    expect(refresh).to_have_count(1)
    refresh.click()
    expect(calculator.get_by_text("Pricing refresh requested.", exact=False)).to_be_visible()
    for role in ("target", "generator"):
        check(page, "checkbox", f"Set {role} rates manually", scope=calculator)
        enter(page, f"{role.title()} input rate (USD per million tokens)", "NaN", scope=calculator)
        expect(calculator.get_by_role("button", name="Calculate estimate", exact=True)).to_be_disabled()
        enter(page, f"{role.title()} input rate (USD per million tokens)", "0.2", scope=calculator)
        enter(page, f"{role.title()} output rate (USD per million tokens)", "0.8", scope=calculator)
    calculator.get_by_role("button", name="Calculate estimate", exact=True).click()
    estimate_file = download(page, "Download cost estimate", evidence / "cost-estimate.json", scope=calculator)
    assert json.loads(estimate_file.read_text())["total_estimated_cost"] > 0
    capture_top(page, evidence / "ui-cost-calculator.png")
    expander(page, "Pre-run cost calculator", False)
    run = page.get_by_role("button", name="Run benchmark", exact=True)
    expect(run).to_be_disabled()
    check(page, "checkbox", re.compile("Send the reviewed questions"))
    expect(run).to_be_enabled()
    run.click()
    wait_for_operation(page, ["completed"], timeout=180000)
    tab(page, "4 · Results")
    expect(page.get_by_test_id("stMetric").filter(visible=True).filter(has=page.get_by_text("Chameleon Score", exact=True))).to_be_visible()
    capture_top(page, evidence / "ui-results.png")
    page.get_by_role("button", name="Verify saved run", exact=True).click()
    expect(page.get_by_text("Run evidence verified.", exact=True)).to_be_visible()
    expect(expander(page, "Estimate saved before this run")).to_contain_text("token_assumptions")
    expect(expander(page, "Score details and provenance")).to_contain_text("score_version")
    expect(page.get_by_role("heading", name="Accuracy and score contribution at each μ", exact=True)).to_be_visible()
    expect(expander(page, "Individual trial accuracies").get_by_test_id("stDataFrame")).to_be_visible()
    expect(expander(page, "Changes from baseline").get_by_test_id("stDataFrame")).to_be_visible()
    answers = expander(page, "Every answer and failure")
    expect(answers.get_by_test_id("stDataFrame")).to_be_visible()
    select(page, "Filter responses", "Unanswered")
    expect(answers).to_contain_text("Showing 0 of 3 planned responses")
    select(page, "Filter responses", "All responses")
    expect(answers).to_contain_text("Showing 3 of 3 planned responses")
    expander(page, "Complete explanation and report", False)
    expect(expander(page, "Complete explanation and report").get_by_role("heading", name="Chameleon Benchmark Report", exact=True)).to_be_visible()
    markdown = download(page, "Download Markdown", evidence / "ui-report.md")
    page.get_by_role("button", name="Prepare PDF", exact=True).click()
    expect(page.get_by_role("button", name="Download PDF", exact=True)).to_be_enabled(timeout=60000)
    pdf = download(page, "Download PDF", evidence / "ui-report.pdf")
    bundle = download(page, "Download complete run", evidence / "ui-report.zip")
    with zipfile.ZipFile(bundle) as archive:
        assert {"REPORT.md", "score.json", "results.csv", "failures.csv", "run.json", "inputs.csv", "events.jsonl", "estimate.json",
                "connection_checks.json", "final_report/REPORT.md", "final_report/score.json",
                "final_report/REPORT.pdf"} <= set(archive.namelist())
        assert archive.read("final_report/score.json") == archive.read("score.json")
        assert archive.read("REPORT.md") == markdown.read_bytes()
        assert archive.read("final_report/REPORT.pdf") == pdf.read_bytes()
        summary = json.loads(archive.read("score.json"))
        ui_exports = verify_report_exports(markdown, pdf, summary)
        verify_binary_results(archive.read("results.csv").decode("utf-8"), expected=3, completed=3)
        results = pd.read_csv(io.BytesIO(archive.read("results.csv")))
        assert summary["coverage"]["expected"] == summary["coverage"]["completed"] == 3
        assert summary["scoring"] == {"aggregation": "trial_median", "weighting": "uniform", "answer_policy": "choice"}
        assert set(results.loc[results.miu.gt(0), "trial_index"]) == {1, 2}
        assert summary["chameleon_score"] is not None
        assert summary["confidence_interval_95"] is None
        assert summary["response_diagnostics"]["finish_reason_reported"] == 3
        assert summary["response_diagnostics"]["by_mu"][0]["unpaired"] == 0
        assert results.evaluation_status.isin(["completed", "invalid_answer"]).all()
        assert results.target_model_name.eq(MODEL).all()
        assert set(results.miu) == {0, 1}
        # One original, one μ=0 response and two equally weighted μ=1 trials.
        # Recompute from the exported binary rows, independently of the kernel.
        baseline = results.loc[results.miu.eq(0), "is_correct"].item()
        distorted = results.loc[results.miu.eq(1), "is_correct"].median()
        assert math.isclose(summary["chameleon_score"], 100 * (baseline + distorted) / 2, abs_tol=1e-12)
        assert [level["accuracy"] for level in summary["accuracy_by_miu"]] == [baseline, distorted]
        (evidence / "score.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Reopen this same UI-created run through the installed CLI, with no model
    # calls. Fixture scores from different questions are not a parity test.
    run_id = summary["execution"]["run_id"]
    projects = scratch / "Projects"
    run = projects / "browser-real-model" / "results" / "direct" / run_id
    saved_events = (run / "events.jsonl").read_bytes()
    cli_markdown, cli_pdf = scratch / "cli-report.md", scratch / "cli-report.pdf"
    command = [sys.executable, "-m", "chameleon", "--projects-dir", str(projects),
               "report", "-p", "browser-real-model", "--run", run_id, "--json",
               "--markdown", str(cli_markdown), "--pdf", str(cli_pdf)]
    exported = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=90)
    assert exported.returncode == 0, exported.stderr
    cli_report = json.loads(exported.stdout)
    assert cli_report["summary"] == summary
    assert Path(cli_report["exports"]["markdown"]).resolve() == cli_markdown
    assert Path(cli_report["exports"]["pdf"]).resolve() == cli_pdf
    cli_exports = verify_report_exports(cli_markdown, cli_pdf, summary)
    assert (run / "events.jsonl").read_bytes() == saved_events
    assert cli_markdown.read_bytes() == markdown.read_bytes()
    assert cli_exports["pdf_pages"] == ui_exports["pdf_pages"]
    (evidence / "cli-export-of-ui-run.pdf").write_bytes(cli_pdf.read_bytes())
    (evidence / "cli-export-of-ui-run.md").write_bytes(cli_markdown.read_bytes())
    (evidence / "report-parity.json").write_text(json.dumps({
        "run_id": run_id, "ui": ui_exports, "cli": cli_exports,
        "identical_score_summary": True, "inference_journal_unchanged": True,
    }, indent=2), encoding="utf-8")
    tab(page, "Runs & activity")
    select(page, "Run history", re.compile(" · evaluation · "))
    expect(page.get_by_role("button", name="Resume unfinished requests", exact=True)).to_be_disabled()
    expect(expander(page, "Event details")).to_contain_text("row_completed")
    download(page, "Download event log", evidence / "ui-events.jsonl")
    download(page, "Download run evidence", evidence / "ui-evidence.zip")
    page.get_by_role("button", name="Refresh run history", exact=True).click()
    settled(page)
    capture_top(page, evidence / "ui-run-history.png")
    page.get_by_role("button", name="Load saved run connection", exact=True).click()
    settled(page)
    tab(page, "3 · Evaluate")
    expect(page.get_by_role("checkbox", name=re.compile("Send the reviewed questions"))).not_to_be_checked()
    expect(page.get_by_label("Target API key", exact=True)).to_have_value("")
    # Create a second real evaluation from the CLI on the same three inputs.
    # Reopen the dashboard and compare its download with the terminal output.
    prefix = [sys.executable, "-m", "chameleon", "--projects-dir", str(projects)]
    again = subprocess.run([*prefix, "evaluate", "-p", "browser-real-model", "--mode", "direct", "--json"],
                           capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert again.returncode == 0, again.stderr
    repeat = json.loads(again.stdout)["summary"]
    repeat_id = repeat["execution"]["run_id"]
    assert run_id != repeat_id
    tab(page, "Runs & activity")
    page.get_by_role("button", name="Refresh run history", exact=True).click()
    settled(page)
    tab(page, "4 · Results")
    expander(page, "Observed wording changes")
    comparison = expander(page, "Compare saved runs")
    comparison.get_by_role("button", name="Compare runs", exact=True).click()
    expect(page.get_by_role("button", name="Download comparison JSON", exact=True)).to_be_visible(timeout=30000)
    paired = json.loads(download(page, "Download comparison JSON", evidence / "paired-comparison.json").read_text())
    left, right = paired["reference"]["run_id"], paired["candidate"]["run_id"]
    assert {left, right} == {run_id, repeat_id} and paired["paired_responses"] == 3
    terminal = subprocess.run([*prefix, "compare", "-p", "browser-real-model", "--reference", left,
                               "--candidate", right, "--json"], capture_output=True, text=True,
                              encoding="utf-8", timeout=90)
    assert terminal.returncode == 0 and json.loads(terminal.stdout) == paired
    assert (run / "events.jsonl").read_bytes() == saved_events
    transcript = Path(".release-test/evidence/terminal-report.txt")
    if transcript.is_file():
        transcript_page = page.context.new_page()
        transcript_page.set_content("<html><head><meta charset='utf-8'></head><body style='background:#101820;color:#eaf2f8;padding:32px;font:16px/1.45 monospace'>"
            "<h1 style='font:22px sans-serif'>Captured CLI output from the real local-model run</h1><pre style='white-space:pre-wrap'>"
            + html.escape(transcript.read_text(encoding="utf-8")) + "</pre></body></html>")
        transcript_page.screenshot(path=str(evidence / "cli-report.png"), full_page=True)
        transcript_page.close()
    # Do not require a high score: poor model answers are legitimate benchmark
    # findings. The release gate is complete, real, attributed requests/reporting.
    with capsys.disabled():
        print("REAL_UI_MODEL_RESULT=" + json.dumps({
            "modality": "text", "model": MODEL, "score": summary["chameleon_score"],
            "repeat_score": repeat["chameleon_score"], "correct": int(results.is_correct.sum()),
            "paired_responses": paired["paired_responses"], "same_run_parity": True, "run_id": run_id,
        }), flush=True)


def test_image_upload_transform_preview_review_and_archive(workbench):
    from PIL import Image, ImageDraw

    page, evidence, scratch, _ = workbench
    check(page, "radio", "All settings")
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
    wait_for_operation(page, ["needs_review"])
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
    tab(page, "Runs & activity")
    expect(page.get_by_text("Saved destination: local asset transform.", exact=False)).to_be_visible()
    expect(page.get_by_role("button", name="Load saved run connection", exact=True)).to_be_disabled()
    expect(page.get_by_role("button", name="Resume missing variants", exact=True)).to_be_disabled()
    download(page, "Download run evidence", evidence / "image-generation-evidence.zip")
    tab(page, "Settings · μ & models")
    enter(page, "μ grid", "0,0.5,1")
    page.get_by_role("button", name="Save experiment settings", exact=True).click()
    expect(page.get_by_text("Changing μ, variants or transforms requires resetting generated variants.", exact=False)).to_be_visible()
    check(page, "checkbox", "Archive existing variants and their reviews if the experiment design changes")
    page.get_by_role("button", name="Save experiment settings", exact=True).click()
    expect(page.get_by_text("Settings saved. The UI and CLI now use these values.", exact=True)).to_be_visible()
    archived = list((scratch / "Projects" / "browser-images" / "variant_history").rglob("distortions_complete.csv"))
    assert len(archived) == 1


def test_real_model_failure_history_and_resume_preserve_completed_requests(workbench):
    """Inject one HTTP failure; both successful answers still come from the real model."""
    from chameleon.kernel import BenchmarkKernel

    page, evidence, scratch, _ = workbench
    requests = []

    class OneFailureProxy(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append(json.loads(body))
            if len(requests) == 2:
                payload = json.dumps({"error": {"message": "Release test injected interruption", "type": "release_fixture"}}).encode()
                self.send_response(503)
            else:
                request = Request(ENDPOINT.rstrip("/") + "/chat/completions", body,
                                  {"Content-Type": "application/json", "Authorization": "Bearer local-release"})
                with urlopen(request, timeout=120) as response:
                    payload = response.read()
                    self.send_response(response.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_):
            pass

    proxy = ThreadingHTTPServer(("127.0.0.1", 0), OneFailureProxy)
    thread = threading.Thread(target=proxy.serve_forever, daemon=True)
    thread.start()
    try:
        endpoint = f"http://127.0.0.1:{proxy.server_address[1]}/v1"
        kernel = BenchmarkKernel(scratch / "Projects")
        source = pd.DataFrame([{"question_id": "q1", "question": "What is 2 plus 2?",
            "answer_options": '{"A":"3","B":"4"}', "correct_answer": "B"}])
        project = kernel.create_project(source, "browser-recovery", MODEL, [0, 1], 1,
            provider="openai-compatible", base_url=endpoint)
        rows = pd.DataFrame([{"question_id": "q1", "question_text": source.question.iloc[0],
            "distorted_question": wording, "options_json": source.answer_options.iloc[0], "answer": "B", "miu": mu}
            for mu, wording in [(0, source.question.iloc[0]), (1, "Calculate the sum of 2 and 2.")]])
        kernel.save_variants(project, rows)
        kernel.review_variants(project, reviewer="Release fixture reviewer",
            reason="Authored semantic match: identical sum, answer choices and answer B; no generated wording was approved automatically.")
        page.reload()
        select(page, "Project", "browser-recovery")
        tab(page, "3 · Evaluate")
        enter(page, "Target API key", "local-release-fixture")
        check(page, "checkbox", re.compile("Send the reviewed questions"))
        page.get_by_role("button", name="Run benchmark", exact=True).click()
        wait_for_operation(page, ["paused"], timeout=180000)
        assert len(requests) == 2
        saved = kernel.list_runs(project)
        assert len(saved) == 1 and saved[0]["completed"] == saved[0]["failed"] == 1
        run_id = saved[0]["id"]
        tab(page, "Runs & activity")
        expect(page.get_by_test_id("stMetric").filter(visible=True).filter(has=page.get_by_text("Saved provisional score lower bound", exact=True))).to_be_visible()
        capture_top(page, evidence / "ui-paused-run.png")
        download(page, "Download run evidence", evidence / "paused-evidence.zip")
        page.get_by_role("button", name="Load saved run connection", exact=True).click()
        settled(page)
        expect(page.get_by_role("button", name="Resume unfinished requests", exact=True)).to_be_disabled()
        tab(page, "3 · Evaluate")
        expect(page.get_by_label("Target API key", exact=True)).to_have_value("")
        expect(page.get_by_role("checkbox", name=re.compile("Send the reviewed questions"))).not_to_be_checked()
        check(page, "checkbox", re.compile("Send the reviewed questions"))
        tab(page, "Runs & activity")
        page.get_by_role("button", name="Resume unfinished requests", exact=True).click()
        wait_for_operation(page, ["completed"], timeout=180000)
        settled(page)
        assert len(requests) == 3
        assert requests[0]["messages"] != requests[1]["messages"]
        assert requests[1]["messages"] == requests[2]["messages"]
        assert len(kernel.list_runs(project)) == 1
        complete = kernel.run_status(project, run_id)
        assert complete["status"] == "complete" and complete["completed"] == 2 and complete["failed"] == 0
        expect(page.get_by_role("button", name="Resume unfinished requests", exact=True)).to_be_disabled()
        expect(expander(page, "Event details")).to_contain_text("row_failed")
        log = download(page, "Download event log", evidence / "recovered-events.jsonl")
        assert "local-release-fixture" not in log.read_text(encoding="utf-8")
        download(page, "Download run evidence", evidence / "recovered-evidence.zip")
        (evidence / "recovery-result.json").write_text(json.dumps({"model": MODEL, "real_responses": 2,
            "injected_http_failures": 1, "total_http_attempts": len(requests), "run_id": run_id,
            "completed": complete["completed"], "failed": complete["failed"],
            "baseline_requested_once": True, "only_failed_rewrite_retried": True}, indent=2), encoding="utf-8")
        capture_top(page, evidence / "ui-resumed-run.png")
        tab(page, "4 · Results")
        expect(page.get_by_test_id("stMetric").filter(visible=True).filter(has=page.get_by_text("Response coverage", exact=True))).to_contain_text("2 / 2")
    finally:
        proxy.shutdown()
        proxy.server_close()
        thread.join(timeout=10)


def test_uploaded_wizard_and_encrypted_keys_survive_server_restart(workbench):
    """Restart the actual Streamlit process using the same persistent workspace."""
    from PIL import Image
    from chameleon.storage import DraftStore

    page, evidence, scratch, restart = workbench
    secret, passphrase = "restart-fixture-api-key", "release vault passphrase 123"
    expander(page, "Encrypted API key storage")
    enter(page, "Vault passphrase", passphrase)
    enter(page, "Confirm vault passphrase", passphrase)
    expect(page.get_by_label("Vault passphrase", exact=True)).to_have_value(passphrase)
    expect(page.get_by_label("Confirm vault passphrase", exact=True)).to_have_value(passphrase)
    page.get_by_role("button", name="Create encrypted key vault", exact=True).click()
    settled(page)
    expander(page, "Encrypted API key storage")
    expect(page.get_by_text("Key vault unlocked for this browser session.", exact=True)).to_be_visible()
    select(page, "Saved-key provider", "Local / OpenAI-compatible")
    enter(page, "Saved-key API base URL", ENDPOINT)
    enter(page, "API key to save", secret)
    page.get_by_role("button", name="Save API key", exact=True).click()
    settled(page)
    expander(page, "Encrypted API key storage")
    expect(page.get_by_label("API key to save", exact=True)).to_have_value("")
    expander(page, "Encrypted API key storage", False)

    image_path = scratch / "red.png"
    Image.new("RGB", (24, 24), "red").save(image_path)
    csv_path = scratch / "persistent-questions.csv"
    pd.DataFrame([{"question_id": "q1", "question": "What color is this square?",
        "answer_options": '{"A":"Red","B":"Blue"}', "correct_answer": "A",
        "asset_path": "red.png", "invariants": "Keep the red square visible."}]).to_csv(csv_path, index=False)
    select(page, "Modality", "Images")
    upload(page, "Questions CSV", csv_path)
    upload(page, "Assets referenced by asset_path (files or ZIP)", image_path)
    enter(page, "Project name", "persistent-wizard")
    page.get_by_role("button", name="Continue to model connections", exact=True).click()
    settled(page)
    select(page, "Target provider", "Local / OpenAI-compatible")
    enter(page, "Target API base URL", ENDPOINT)
    enter(page, "Target model name", MODEL)
    page.get_by_role("button", name="Continue to experiment settings", exact=True).click()
    settled(page)
    check(page, "radio", "Custom μ grid")
    enter(page, "μ values", "0.5,1")
    enter(page, "Variants per question per nonzero μ (N)", "2")
    select(page, "What changes?", "Asset only")
    select(page, "Asset distortion", "Reduced brightness")
    store = DraftStore(scratch / "Projects")
    before = store.load()
    assert before["state"]["setup_step"] == 2
    assert before["state"]["new_variants"] == 2
    assert {item["name"] for item in before["uploads"]} == {csv_path.name, image_path.name}
    for path in (scratch / "Projects" / ".chameleon").rglob("*"):
        if path.is_file():
            content = path.read_bytes()
            assert secret.encode() not in content and passphrase.encode() not in content

    restart(page)
    expect(page.get_by_text("Setup draft restored locally", exact=False)).to_be_visible()
    expect(page.get_by_label("μ values", exact=True)).to_have_value("0.5,1")
    expect(page.get_by_label("Variants per question per nonzero μ (N)", exact=True)).to_have_value("2")
    expander(page, "1 · Questions and modality")
    expect(page.get_by_text("Using saved questions file: " + csv_path.name, exact=True)).to_be_visible()
    expect(page.get_by_text("Using saved assets: red.png", exact=True)).to_be_visible()
    expander(page, "1 · Questions and modality", False)
    expander(page, "Encrypted API key storage")
    expect(page.get_by_role("button", name="Unlock saved keys", exact=True)).to_be_visible()
    enter(page, "Vault passphrase", "wrong passphrase 123")
    page.get_by_role("button", name="Unlock saved keys", exact=True).click()
    settled(page)
    expander(page, "Encrypted API key storage")
    expect(page.get_by_text("Unable to unlock the vault.", exact=False)).to_be_visible()
    enter(page, "Vault passphrase", passphrase)
    page.get_by_role("button", name="Unlock saved keys", exact=True).click()
    settled(page)
    expander(page, "Encrypted API key storage")
    select(page, "Saved-key provider", "Local / OpenAI-compatible")
    enter(page, "Saved-key API base URL", ENDPOINT)
    expect(page.get_by_text("A key is saved for this exact provider and endpoint.", exact=True)).to_be_visible()
    enter(page, "Saved-key API base URL", "http://127.0.0.1:9876/v1")
    expect(page.get_by_text("No saved key for this provider and endpoint.", exact=True)).to_be_visible()
    enter(page, "Saved-key API base URL", ENDPOINT)
    page.get_by_role("button", name="Lock saved keys", exact=True).click()
    settled(page)
    expander(page, "Encrypted API key storage", False)
    page.get_by_role("button", name="Continue to review and launch", exact=True).click()
    settled(page)
    page.get_by_role("button", name="Create project", exact=True).click()
    expect(page.get_by_text("persistent-wizard is selected.", exact=False)).to_be_visible()
    settled(page)
    assert store.load() is None
    tab(page, "Settings · μ & models")
    expect(page.get_by_label("μ grid", exact=True)).to_have_value("0, 0.5, 1")
    expect(page.get_by_label("Variants per nonzero μ (N)", exact=True)).to_have_value("2")
    assert store.load() is None
    restart(page)
    assert store.load() is None
    expect(page.get_by_text("Using saved questions file:", exact=False)).to_have_count(0)
    (evidence / "restart-result.json").write_text(json.dumps({"process_restarts": 2, "restored_uploads": 2,
        "restored_step": 2, "restored_variants": 2, "vault_locked_after_restart": True,
        "wrong_passphrase_rejected": True, "endpoint_scope_verified": True,
        "plaintext_secret_absent": True, "draft_cleared_after_create_and_restart": True}, indent=2), encoding="utf-8")
