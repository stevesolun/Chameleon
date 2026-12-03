"""Browser launch and recovery against an explicitly simulated HTTP provider.

This exercises real browser clicks, SDK requests, journals and scoring. The
deterministic HTTP responses are not evidence about a real model's capability.
The separate workbench release journey uses actual local Qwen inference.
"""

import json
import os
from pathlib import Path
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd
import pytest

if os.environ.get("CHAMELEON_BROWSER_TESTS") != "1":
    pytest.skip("Browser launch fixture is opt-in", allow_module_level=True)

from tests.browser.test_workbench import (  # noqa: E402
    check, download, enter, expect, review, select, settled, tab, wait_for_operation, workbench,
)


@pytest.fixture
def simulated_provider():
    state = {"requests": [], "generations": 0, "evaluations": 0,
             "first_generation": threading.Event(), "release_generation": threading.Event()}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = body["messages"][-1]["content"]
            kind = "probe" if prompt == "Reply with the word OK." else "generation" if "Rewrite this question" in prompt else "evaluation"
            with lock:
                state["requests"].append({"kind": kind, "path": self.path, "body": body})
                if kind == "generation":
                    state["generations"] += 1
                    ordinal = state["generations"]
                elif kind == "evaluation":
                    state["evaluations"] += 1
                    ordinal = state["evaluations"]
                else:
                    ordinal = 1
            if kind == "generation" and ordinal == 1:
                state["first_generation"].set()
                if not state["release_generation"].wait(45):
                    self.send_error(504, "Simulated fixture gate timed out")
                    return
            if kind == "evaluation" and ordinal == 2:
                payload = {"error": {"message": "Simulated quota exhausted; fixture refill required.",
                                     "type": "insufficient_quota", "code": "insufficient_quota"}}
                status = 429
            else:
                response = "OK — simulated HTTP provider" if kind == "probe" else "Paris"
                if kind == "generation":
                    response = ["Name the capital city of France.", "Which city is France's capital?"][(ordinal - 1) % 2]
                payload = {"id": f"simulated-{kind}-{ordinal}", "object": "chat.completion", "created": 1,
                           "model": body["model"], "choices": [{"index": 0, "message": {"role": "assistant", "content": response}, "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 13, "completion_tokens": 2, "total_tokens": 15}}
                status = 200
            encoded = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", state
    finally:
        state["release_generation"].set()
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)


def continue_operation(page):
    check(page, "checkbox", "Continue requests to this saved connection. Provider charges may apply.")
    button = page.get_by_role("button", name="Continue operation", exact=True)
    expect(button).to_be_enabled()
    button.click()


def test_manual_reference_launch_pause_continue(workbench, simulated_provider):
    page, evidence, scratch, _ = workbench
    endpoint, provider = simulated_provider
    name = "simulated-reference-launch"
    check(page, "radio", "Build questions manually")
    enter(page, "Project name", name)
    select(page, "Question type", "Reference answer")
    enter(page, "Question ID", "capital")
    enter(page, "Question text", "What is the capital of France?")
    enter(page, "Literal reference answer", "Paris")
    page.get_by_role("button", name="Add question", exact=True).click()
    settled(page)
    page.get_by_role("button", name="Continue to model connections", exact=True).click()
    select(page, "Target provider", "Local / OpenAI-compatible")
    enter(page, "Target API base URL", endpoint)
    enter(page, "Target model name", "simulated-launch-model")
    page.get_by_role("button", name="Continue to experiment settings", exact=True).click()
    check(page, "radio", "Custom μ grid")
    enter(page, "μ values", "1")
    enter(page, "Variants per question per nonzero μ (N)", "2")
    page.get_by_role("button", name="Continue to review and launch", exact=True).click()
    settled(page)
    launch = page.get_by_role("button", name="Launch benchmark", exact=True)
    expect(launch).to_be_disabled()
    document = json.loads(download(page, "Download launch configuration", evidence / "launch-configuration.json").read_text())
    assert document["questions"]["questions"][0]["question_type"] == "reference_answer"
    assert document["questions"]["questions"][0]["correct_answer"] == "Paris"
    assert document["settings"]["levels"] == [0, 1] and document["settings"]["variants"] == 2
    page.get_by_role("button", name="Calculate estimate", exact=True).click()
    settled(page)
    expect(page.get_by_test_id("stMetric").filter(visible=True).filter(has=page.get_by_text("Estimated experiment cost", exact=True))).to_contain_text("Unavailable")
    page.get_by_role("button", name="Check target connection", exact=True).click()
    settled(page)
    expect(page.get_by_text("OK — simulated HTTP provider", exact=True)).to_be_visible()
    check(page, "checkbox", "I reviewed this configuration, the actual connection responses, token assumptions and estimated costs. Launch generation; I will review variants before evaluation.")
    expect(launch).to_be_enabled()
    download(page, "Download cost estimate", evidence / "launch-estimate.json")
    # A tall viewport records the actual expanded review, diagnostic reply and
    # launch control together; no synthetic content is added to this screenshot.
    page.set_viewport_size({"width": 1440, "height": 3400})
    page.get_by_text("4 · Review and launch", exact=True).filter(visible=True).scroll_into_view_if_needed()
    page.screenshot(path=str(evidence / "launch-review.png"), full_page=True)
    page.set_viewport_size({"width": 1440, "height": 1100})
    launch.click()
    assert provider["first_generation"].wait(timeout=20)
    pause = page.get_by_role("button", name="Pause", exact=True)
    expect(pause).to_be_enabled()
    pause.click()
    wait_for_operation(page, ["pausing"])
    provider["release_generation"].set()
    wait_for_operation(page, ["paused"])
    assert provider["generations"] == 1
    from chameleon.kernel import BenchmarkKernel
    from chameleon.operations import operation_status
    kernel = BenchmarkKernel(scratch / "Projects")
    project = kernel.load_project(name)
    first = kernel.load_variants(project)
    assert first.loc[first.miu.astype(float).gt(0), "distorted_question"].astype(str).str.strip().ne("").sum() == 1
    continue_operation(page)
    wait_for_operation(page, ["needs_review"])
    assert provider["generations"] == 2 and provider["evaluations"] == 0
    tab(page, "2 · Distortion & review")
    variants = kernel.load_variants(project)
    for identity in variants.loc[variants.miu.astype(float).gt(0), "distortion_id"]:
        select(page, "Variant to inspect", re.compile(re.escape(identity)))
        review(page, "Public simulated fixture: same request for France's capital, literal reference unchanged; wording inspected before evaluation.")
    continue_operation(page)
    wait_for_operation(page, ["paused"])
    paused = operation_status(project)
    assert paused["stage"] == "evaluation" and provider["evaluations"] == 2
    assert paused["progress"]["completed"] == 1
    run_id = paused["run_id"]
    continue_operation(page)
    wait_for_operation(page, ["completed"])
    finished = operation_status(project)
    assert finished["run_id"] == run_id
    assert provider["evaluations"] == 4
    report = kernel.latest_report(project, run=run_id)
    summary = json.loads((report / "score.json").read_text())
    rows = pd.read_csv(report / "results.csv", keep_default_na=False)
    assert len(rows) == 3 and rows.is_correct.all()
    assert summary["chameleon_score"] == 100
    assert summary["coverage"] == {"completed": 3, "expected": 3, "fraction": 1.0}
    # The target and diagnostic prompts must not expose the reference answer.
    # A generator may independently receive answer-preservation context.
    assert all("Paris" not in json.dumps(request["body"]) for request in provider["requests"]
               if request["kind"] in {"evaluation", "probe"})
    assert all(request["path"] == "/v1/chat/completions" for request in provider["requests"])
    assert len([r for r in provider["requests"] if r["kind"] == "probe"]) == 1
    result = {"fixture": "simulated HTTP provider, not real model capability evidence", "question_type": "reference_answer",
              "requests_by_kind": {kind: sum(r["kind"] == kind for r in provider["requests"]) for kind in ("probe", "generation", "evaluation")},
              "generation_pause_preserved_first_variant": True, "quota_pause_reused_completed_response": True,
              "headline_score": summary["chameleon_score"], "coverage": summary["coverage"]}
    (evidence / "launch-journey-result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
