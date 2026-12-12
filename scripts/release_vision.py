"""Run six scored CPU vision requests and separate diagnostic controls.

The same words and choices have opposite answers on two images. Brightness
changes, but each answer is checked directly against all decoded pixels before
approval. Model correctness is measured, never used as the release threshold.
"""
import argparse
import base64
from collections import Counter
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import urlopen

if __package__:
    from . import release_model as release
else:
    import release_model as release


REPO = "ggml-org/SmolVLM-256M-Instruct-GGUF"
REVISION = "b9e4379657e1450d04d02eec8e345667265b0a00"
WEIGHTS = "SmolVLM-256M-Instruct-Q8_0.gguf"
PROJECTOR = "mmproj-" + WEIGHTS
PINS = {
    WEIGHTS: "2a31195d3769c0b0fd0a4906201666108834848db768af11de1d2cef7cd35e65",
    PROJECTOR: "7e943f7c53f0382a6fc41b6ee0c2def63ba4fded9ab8ed039cc9e2ab905e0edd",
}
MODEL = "smolvlm-256m-q8"
QUESTION = "What color is the image?"
OPTIONS = {"A": "Red", "B": "Blue"}
KEYS = {"tile1": "A", "tile2": "B"}
LEVELS = (0.0, 0.5, 1.0)
OUTPUT_LIMIT = 32
CONTROL_LIMIT = 128
LIMIT_REASONS = {"length", "max_output_tokens", "max_tokens"}


def download(root):
    manifest = {}
    for name, digest in PINS.items():
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
        path = root / "models" / name
        release.download_verified(url, path, digest, 200_000_000)
        manifest[name] = {"source": url, "sha256": digest, "bytes": path.stat().st_size}
    assert sum(entry["bytes"] for entry in manifest.values()) + release.MODEL_BYTES < 1_000_000_000
    return manifest


@contextmanager
def serve(root, log, *, output_limit=OUTPUT_LIMIT):
    # Reuse the CPU runtime verified and extracted by the text release check.
    runtime = root / "llama"
    executable = next((p for name in ("llama-server", "llama-app", "llama")
                       for p in sorted(runtime.rglob(name)) if p.is_file()), None)
    if executable is None:
        raise FileNotFoundError("Run python scripts/release_model.py download first.")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [str(executable)] + ([] if executable.name == "llama-server" else ["serve"])
    command += [
        "--model", str(root / "models" / WEIGHTS), "--mmproj", str(root / "models" / PROJECTOR),
        "--alias", MODEL, "--host", "127.0.0.1", "--port", str(port), "--n-gpu-layers", "0",
        "--ctx-size", "4096", "--threads", "2", "--parallel", "1", "--seed", "42",
        "--temp", "0", "--n-predict", str(output_limit),
    ]
    libraries = {str(path.parent) for path in runtime.rglob("libllama.so*")}
    env = dict(os.environ, LD_LIBRARY_PATH=":".join(sorted(libraries)))
    with log.open("wb") as stream:
        process = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 120
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    with urlopen(url + "/health", timeout=2) as response:
                        if json.load(response).get("status") == "ok":
                            break
                except (URLError, TimeoutError):
                    pass
                time.sleep(1)
            else:
                raise RuntimeError("Vision server did not start. " + log.read_text(errors="replace")[-1600:])
            with urlopen(url + "/props", timeout=5) as response:
                props = json.load(response)
            assert props["modalities"]["vision"], "llama.cpp did not load the vision projector"
            yield url + "/v1"
            assert process.poll() is None, "Vision server exited during evaluation"
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def check_pixels(path, label):
    from PIL import Image

    with Image.open(path) as image:
        assert image.size == (256, 256) and image.format == "PNG"
        channels = image.convert("RGB").getextrema()
        active = {"A": 0, "B": 2}[label]
        assert all(bounds == (0, 0) for i, bounds in enumerate(channels) if i != active)
        low, high = channels[active]
        assert low == high and 140 <= low <= 255
        return high


def prepare(kernel, directory, endpoint):
    import pandas as pd
    from PIL import Image

    questions = []
    for qid, key in KEYS.items():
        source = directory / (qid + ".png")
        Image.new("RGB", (256, 256), (255, 0, 0) if key == "A" else (0, 0, 255)).save(source)
        questions.append({"question_id": qid, "question": QUESTION, "subject": "Vision",
                          "answer_options": json.dumps(OPTIONS), "correct_answer": key,
                          "asset_path": str(source.resolve()), "invariants": "Preserve the original hue."})
    project = kernel.create_project(
        pd.DataFrame(questions), "real-vision", MODEL, list(LEVELS), variants=1,
        modality="image", provider="openai-compatible", base_url=endpoint,
        experiment={"axis": "media", "transform": "brightness", "parameters": {"max_change": 0.4}},
    )
    generated = kernel.generate_variants(project)
    assert generated["status"] == "complete", generated
    variants = kernel.load_variants(project)
    assert len(variants) == variants.asset_sha256.nunique() == len(KEYS) * len(LEVELS)
    assert variants.loc[variants.miu.gt(0), "semantic_review"].eq("unreviewed").all()
    for qid, key in KEYS.items():
        group = variants[variants.question_id == qid].sort_values("miu")
        assert group.miu.tolist() == list(LEVELS)
        intensities = []
        for row in group.itertuples():
            assert row.distorted_question == QUESTION and row.answer == key
            assert json.loads(row.options_json) == OPTIONS
            assert row.question_mu == 0 and row.media_mu == row.miu
            path = project.project_dir / row.asset_path
            assert release.sha256(path) == row.asset_sha256
            intensities.append(check_pixels(path, key))
        assert intensities[0] == 255 and intensities[0] > intensities[1] > intensities[2]
    kernel.review_variants(project, reviewer="Release fixture pixel check",
                           reason="Decoded every pixel. Single-channel hue and answer are unchanged at all levels.")
    return project


def response_audit(rows, completed):
    """Bounded diagnostics only for this script's six public, synthetic swatches."""
    from chameleon.runs import row_identity

    counts = {"correct": 0, "wrong_choice": 0, "invalid_answer": 0}
    details = []
    for row in rows:
        qid = row["question_id"]
        if (qid not in KEYS or row["distorted_question"] != QUESTION
                or json.loads(row["options_json"]) != OPTIONS or len(details) >= 6):
            raise ValueError("Only the public release swatches may be logged.")
        metadata = completed[row_identity(row)]
        tokens = metadata["usage"]["output_tokens"]
        reason = metadata.get("finish_reason")
        # A provider may stop exactly at the cap or apply a lower internal limit.
        # Keep missing finish reasons unknown even when the counters look obvious.
        limited = reason in LIMIT_REASONS if reason else None
        mentions = sorted(set(re.findall(r"\b(?:red|blue)\b", row["raw_model_answer"].casefold())))
        outcome = ("invalid_answer" if row["evaluation_status"] == "invalid_answer" else
                   "correct" if row["is_correct"] == "1" else "wrong_choice")
        counts[outcome] += 1
        details.append({"id": qid, "mu": float(row["mu"]), "outcome": outcome,
                        "parse_status": row["answer_parse_status"], "output_tokens": tokens,
                        "at_cap": tokens >= OUTPUT_LIMIT, "finish_reason": reason,
                        "output_limited": limited, "color_mentions": mentions,
                        "excerpt": row["raw_model_answer"][:120]})
    return {"outcomes": counts, "parse_counts": dict(Counter(r["parse_status"] for r in details)),
            "output_limit": OUTPUT_LIMIT, "at_cap": sum(r["at_cap"] for r in details), "responses": details,
            "finish_counts": dict(Counter(r["finish_reason"] or "unknown" for r in details)),
            "invalid_at_output_limit": sum(r["outcome"] == "invalid_answer" and r["output_limited"] is True
                                           for r in details),
            "note": "Only a reported limit finish reason confirms a cutoff. Color mentions never affect the score."}


def longer_control(root, directory, project, rows, audit):
    """Replay cut-off, invalid replies with just the server's token budget changed."""
    from chameleon.models.answers import parse_choice
    from chameleon.models.multimodal import create_multimodal_adapter
    from chameleon.media.assets import project_asset

    selected = {(r["id"], r["mu"]) for r in audit["responses"]
                if r["outcome"] == "invalid_answer" and r["output_limited"] is True}
    pending = [r for r in rows if (r["question_id"], float(r["mu"])) in selected]
    assert len(pending) == len(selected)
    observations = []
    if pending:
        # The pinned server caps client overrides. Use a separate server and leave
        # the six scored responses, their journal and the score completely intact.
        with serve(root, directory / "longer-control.log", output_limit=CONTROL_LIMIT) as endpoint, \
                create_multimodal_adapter(MODEL, provider="openai-compatible", modality="image",
                                          base_url=endpoint, max_output_tokens=CONTROL_LIMIT) as adapter:
            for row in pending:
                path = project_asset(project, row["asset_path"], row["asset_sha256"])
                text = adapter(QUESTION, OPTIONS, [{"path": str(path), "sha256": row["asset_sha256"]}])
                parsed = parse_choice(text, OPTIONS, policy=row["answer_policy"])
                reason = adapter.last_call["finish_reason"]
                tokens = adapter.last_call["usage"]["output_tokens"]
                assert 0 < tokens <= CONTROL_LIMIT and reason in LIMIT_REASONS | {"stop"}
                observations.append({
                    "id": row["question_id"], "mu": float(row["mu"]), "output_tokens": tokens,
                    "finish_reason": reason, "parse_status": parsed.status, "valid": bool(parsed.label),
                    "prefix_preserved": text.startswith(row["raw_model_answer"]), "end_excerpt": text[-120:],
                })
    return {"scored": False, "requests": len(observations), "output_limit": CONTROL_LIMIT,
            "valid_replies": sum(o["valid"] for o in observations),
            "stopped_but_invalid": sum(o["finish_reason"] == "stop" and not o["valid"] for o in observations),
            "responses": observations}


def color_control(directory, endpoint):
    """Unscored, image-first controls with identical free-response prompts."""
    from openai import OpenAI

    observations = {}
    prompt = QUESTION + " Answer with one word."
    with OpenAI(base_url=endpoint, api_key="local-control", timeout=60, max_retries=0) as client:
        for qid in ("text_only", *KEYS):
            content = [{"type": "text", "text": prompt}]
            if qid in KEYS:
                tile = directory / (qid + ".png")
                check_pixels(tile, KEYS[qid])
                image = base64.b64encode(tile.read_bytes()).decode("ascii")
                content.insert(0, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}})
            reply = client.chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": content}], temperature=0, max_tokens=16,
            )
            choice = reply.choices[0]
            text = choice.message.content or ""
            observations[qid] = {"excerpt": text[:100], "finish_reason": choice.finish_reason,
                                 "input_tokens": reply.usage.prompt_tokens, "output_tokens": reply.usage.completion_tokens}
            if qid in KEYS:
                # A mention in "not red" or a cut-off description is insufficient.
                color = re.fullmatch(r"(red|blue)[.!]?", text.strip().casefold())
                observations[qid]["unique_color_matches"] = bool(
                    color and color[1] == OPTIONS[KEYS[qid]].casefold() and choice.finish_reason == "stop"
                )
    extra = {q: observations[q]["input_tokens"] - observations["text_only"]["input_tokens"] for q in KEYS}
    assert all(amount > 0 for amount in extra.values()), "No extra image tokens reported by the pinned vision server"
    return {"scored": False, "requests": 3, "prompt": prompt, "responses": observations,
            "additional_input_tokens_with_image": extra,
            "both_colors_identified": all(observations[q]["unique_color_matches"] for q in KEYS)}


def check_report(project, directory):
    from chameleon.cli.reporting import export_reports
    from chameleon.verification import verify_run

    expected = len(KEYS) * len(LEVELS)
    checked = verify_run(directory)
    assert checked["ok"] and checked["completed"] == expected, checked
    score = json.loads((directory / "score.json").read_text(encoding="utf-8"))
    assert score["coverage"]["completed"] == score["coverage"]["expected"] == expected, score["coverage"]
    assert score["experimental_design"]["modality"] == "image"
    assert score["experimental_design"]["axis"] == "media"
    assert score["run_metadata"]["input_representation"] == "complete-image-file"
    assert score["semantic_review"]["approved"] == expected - len(KEYS)
    assert score["usage_coverage"]["reported_requests"] == expected
    assert score["usage"]["input_tokens"] > 0 and score["usage"]["output_tokens"] > 0
    rows = release.verify_binary_results((directory / "results.csv").read_text(encoding="utf-8"),
                                         expected=expected, completed=expected)
    assert {(r["question_id"], float(r["mu"])) for r in rows} == {(q, m) for q in KEYS for m in LEVELS}
    for row in rows:
        assert row["target_model_name"] == MODEL and row["target_provider"] == "openai-compatible"
        assert row["response_source"] == "target_evaluation" and row["raw_model_answer"].strip()
        assert row["expected_answer"] == KEYS[row["question_id"]]
        assert release.sha256(project.project_dir / row["asset_path"]) == row["asset_sha256"]
    accuracy = [sum(int(r["is_correct"]) for r in rows if float(r["mu"]) == m) / len(KEYS) for m in LEVELS]
    assert [r["accuracy"] for r in score["accuracy_by_miu"]] == accuracy
    assert math.isclose(score["chameleon_score"], 100 * sum(accuracy) / len(accuracy), abs_tol=1e-12)
    files = export_reports(project, directory, {"markdown": None, "pdf": None})
    exports = release.verify_report_exports(files["markdown"], files["pdf"], score)
    with (directory / "events.jsonl").open(encoding="utf-8") as stream:
        completed = {e["row_id"]: e["telemetry"] for e in map(json.loads, stream) if e["event"] == "row_completed"}
    audit = response_audit(rows, completed)
    assert all(r["finish_reason"] in LIMIT_REASONS | {"stop"} and 0 < r["output_tokens"] <= OUTPUT_LIMIT
               for r in audit["responses"]), "Missing or unexpected vision server completion telemetry"
    return {"target_responses": expected, "mu": LEVELS, "accuracy_by_mu": accuracy,
            "response_audit": audit, "usage": score["usage"], "exports": exports, "run_id": directory.name}, rows


def journey(root):
    from chameleon.kernel import BenchmarkKernel

    root = Path(root).resolve()
    directory = root / "evidence" / "vision"
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {"repo": REPO, "revision": REVISION, "model": MODEL, "files": download(root),
                "llama_release": release.LLAMA_RELEASE, "llama_archive_sha256": release.LLAMA_SHA256,
                "modality": "image", "axis": "media", "transform": "brightness"}
    with serve(root, directory / "server.log") as endpoint:
        kernel = BenchmarkKernel(directory / "projects")
        project = prepare(kernel, directory, endpoint)
        output = kernel.evaluate(project)
        report, rows = check_report(project, output["report"].parent)
        metadata.update(report)
        metadata["unscored_color_control"] = color_control(directory, endpoint)
    metadata["unscored_longer_control"] = longer_control(root, directory, project, rows, report["response_audit"])
    (directory / "journey.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("REAL_VISION_JOURNEY=" + json.dumps(metadata), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".release-test"))
    journey(parser.parse_args().root)
