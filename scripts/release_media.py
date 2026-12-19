"""Verify reviewed local image, audio and video benchmarks through a live server.

Each pair has identical wording and choices. Only the supplied file distinguishes
the two answers. The release check requires six usable predictions per modality
and verifies their scoring independently, without imposing an accuracy target.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import subprocess
import wave

import numpy as np
import pandas as pd

from chameleon.cli.reporting import export_reports
from chameleon.kernel import BenchmarkKernel
from chameleon.media.local import ENDPOINT, MODELS, REVISIONS
from chameleon.runs import RunInterrupted, row_identity
from chameleon.verification import verify_run

if __package__:
    from .release_model import sha256, verify_binary_results, verify_report_exports
    from .release_vision import check_pixels
else:
    from release_model import sha256, verify_binary_results, verify_report_exports
    from release_vision import check_pixels


FIXTURES = {
    "image": {
        "question": "What color is the image?",
        "options": {"A": "Red", "B": "Blue"},
        "extension": ".png", "transform": "brightness", "representation": "complete-image-file",
        "invariant": "The image has the same single hue at every pixel.",
    },
    "audio": {
        "question": "Which sound can you hear?",
        "options": {"A": "A continuous pure tone", "B": "White noise like radio static"},
        "extension": ".wav", "transform": "gain", "representation": "complete-pcm-wav",
        "invariant": "A steady 440 Hz tone remains tonal and broadband noise remains broadband.",
    },
    "video": {
        "question": "What color is the moving square?",
        "options": {"A": "A red square", "B": "A blue square"},
        "extension": ".mp4", "transform": "brightness", "representation": "complete-video-file",
        "invariant": "The same colored square moves to the right throughout the clip.",
    },
}
KEYS = {"item1": "A", "item2": "B"}
LEVELS = [0.0, 0.5, 1.0]
COUNT = len(KEYS) * len(LEVELS)
SAMPLE_RATE = 48000
SIDE = 224
FRAMES = 16


def _write_fixture(path, modality, key):
    from PIL import Image

    color = (255, 0, 0) if key == "A" else (0, 0, 255)
    if modality == "image":
        Image.new("RGB", (256, 256), color).save(path)
    elif modality == "audio":
        size = SAMPLE_RATE * 2
        signal = (np.sin(2 * np.pi * 440 * np.arange(size) / SAMPLE_RATE) if key == "A"
                  else np.random.default_rng(42).uniform(-1, 1, size))
        with wave.open(str(path), "wb") as recording:
            recording.setparams((1, 2, SAMPLE_RATE, size, "NONE", "not compressed"))
            recording.writeframes(np.rint(signal * 24000).astype("<i2").tobytes())
    else:
        frames = np.full((FRAMES, SIDE, SIDE, 3), 112, dtype=np.uint8)
        for index, frame in enumerate(frames):
            x = 3 + 6 * index
            frame[48:176, x:x + 128] = color
        subprocess.run([
            "ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{SIDE}x{SIDE}", "-r", "8", "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-crf", "16", "-threads", "1", str(path),
        ], input=frames.tobytes(), check=True, timeout=30)


def fixture_rows(directory, modality):
    """Build two public test assets suitable for importing via the dashboard or CLI."""
    fixture = FIXTURES[modality]
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for qid, key in KEYS.items():
        path = directory / (qid + fixture["extension"])
        _write_fixture(path, modality, key)
        rows.append({"question_id": qid, "question": fixture["question"], "subject": modality,
                     "answer_options": json.dumps(fixture["options"]), "correct_answer": key,
                     "asset_path": str(path), "invariants": fixture["invariant"]})
    return rows


def _inspect_audio(path, key):
    """Verify both halves independently so a partial substitution cannot pass."""
    with wave.open(str(path), "rb") as recording:
        assert recording.getframerate() == SAMPLE_RATE and recording.getnchannels() == 1
        assert recording.getsampwidth() == 2 and recording.getnframes() == SAMPLE_RATE * 2
        signal = np.frombuffer(recording.readframes(SAMPLE_RATE * 2), dtype="<i2").astype(float)
    for second in signal.reshape(2, SAMPLE_RATE):
        power = np.abs(np.fft.rfft(second)) ** 2
        assert power.sum() > 0, "Silent audio fixture"
        if key == "A":
            assert power[440] / power.sum() > 0.999, "Lost the pure 440 Hz tone"
        else:
            assert power.max() / power.sum() < 0.002, "Expected broadband noise"
            bands = power[1:].reshape(8, -1).sum(axis=1) / power.sum()
            assert np.all((0.09 < bands) & (bands < 0.16)), "Uneven noise spectrum"
    return float(np.sqrt(np.mean(signal ** 2)))


def _inspect_video(path, key):
    """Check hue, area and displacement on every decoded frame in presentation order."""
    result = subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-protocol_whitelist", "file,pipe", "-i", str(path),
        "-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-threads", "1",
        "-f", "rawvideo", "pipe:1",
    ], capture_output=True, check=True, timeout=30)
    frames = np.frombuffer(result.stdout, dtype=np.uint8).reshape(FRAMES, SIDE, SIDE, 3)
    active = 0 if key == "A" else 2
    for index, frame in enumerate(frames):
        dominant = frame[:, :, active].astype(int) - np.max(np.delete(frame, active, axis=2), axis=2)
        y, x = np.where(dominant > 110)
        assert abs(len(x) - 128 ** 2) < 512, "Lost the colored square"
        assert abs(x.mean() - (66.5 + 6 * index)) < 1 and abs(y.mean() - 111.5) < 1, "Unexpected motion"
        assert abs(np.ptp(x) - 127) < 4 and abs(np.ptp(y) - 127) < 4, "Unexpected shape"
    return float(frames.mean())


def inspect_fixture(path, modality, key):
    """Assert the expected answer on decoded fixture bytes and return signal intensity.

    For brightness and gain sweeps each positive-μ intensity must be lower
    than that of the baseline. These checks are specific to fixture_rows().
    """
    inspect = {"image": check_pixels, "audio": _inspect_audio, "video": _inspect_video}[modality]
    assert key in FIXTURES[modality]["options"]
    return inspect(Path(path), key)


def _prepare(kernel, directory, endpoint, modality, model):
    fixture = FIXTURES[modality]
    questions = fixture_rows(directory, modality)
    project = kernel.create_project(
        pd.DataFrame(questions), "media-check", model, LEVELS, variants=1, modality=modality,
        provider="openai-compatible", base_url=endpoint,
        experiment={"axis": "media", "transform": fixture["transform"], "seed": 7},
    )
    generated = kernel.generate_variants(project)
    assert generated["status"] == "complete", generated
    variants = kernel.load_variants(project)
    assert len(variants) == variants.asset_sha256.nunique() == COUNT
    for source in questions:
        qid = source["question_id"]
        group = variants.loc[variants.question_id == qid].sort_values("miu")
        assert group.miu.tolist() == LEVELS
        intensities = []
        for row in group.itertuples():
            assert row.distorted_question == fixture["question"] and row.answer == KEYS[qid]
            assert row.question_mu == 0 and row.media_mu == row.miu
            assert json.loads(row.options_json) == fixture["options"]
            assert row.semantic_review == ("unreviewed" if row.miu else "baseline")
            path = project.project_dir / row.asset_path
            assert sha256(path) == row.asset_sha256
            assert row.original_asset_sha256 == sha256(Path(source["asset_path"]))
            if not row.miu:
                assert row.asset_sha256 == row.original_asset_sha256
            intensities.append(inspect_fixture(path, modality, KEYS[qid]))
        assert intensities[0] > intensities[1] > intensities[2] > 0, "Expected progressively lower intensity"
    kernel.review_variants(project, reviewer="Decoded media fixture check", reason=fixture["invariant"])
    return project


def _interrupt(kernel, project):
    def after_second(completed, total):
        if completed == 2:
            raise KeyboardInterrupt

    try:
        kernel.evaluate(project, progress_callback=after_second)
    except RunInterrupted as interrupted:
        partial = verify_run(interrupted.reports["score"].parent)
        assert partial["ok"] and partial["completed"] == 2 and partial["score"] is None, partial
        return interrupted.run_id
    raise AssertionError("Expected an interrupted run after two committed predictions")


def _check(kernel, project, run, endpoint, modality, model):
    verified = verify_run(run)
    assert verified["ok"] and verified["completed"] == COUNT, verified
    score = json.loads((run / "score.json").read_text(encoding="utf-8"))
    assert score["status"] == "complete" and not score["synthetic_demo"]
    assert score["semantic_review"] == {"approved": 4, "expected": 4, "rejected": 0}
    metadata = score["run_metadata"]
    assert metadata["provider"] == "openai-compatible" and metadata["endpoint"] == endpoint
    assert metadata["modality"] == modality and metadata["model"] == model
    assert metadata["input_representation"] == FIXTURES[modality]["representation"]
    status = kernel.run_status(project, run.name)
    assert status["resume_count"] == 1 and status["skipped_completed"] == 2
    events = kernel.run_events(project, run.name)
    starts = Counter(e["row_id"] for e in events if e["event"] == "row_started")
    done = [e for e in events if e["event"] == "row_completed"]
    assert len(starts) == COUNT and set(starts.values()) == {1} and Counter(e["row_id"] for e in done) == starts
    ids = {e["row_id"]: e["telemetry"]["response_id"] for e in done}
    assert all(ids.values()) and len(set(ids.values())) == COUNT, "Missing or repeated server response ID"
    rows = verify_binary_results((run / "results.csv").read_text(encoding="utf-8"), expected=COUNT, completed=COUNT)
    assert {(r["question_id"], float(r["mu"])) for r in rows} == {(q, m) for q in KEYS for m in LEVELS}
    responses = []
    for row in rows:
        qid = row["question_id"]
        assert row["target_model_name"] == model and row["target_provider"] == metadata["provider"]
        assert row["response_source"] == "target_evaluation" and row["evaluation_status"] == "completed"
        assert row["finish_reason"] == "stop" and row["expected_answer"] == KEYS[qid]
        assert row["raw_model_answer"].strip() == row["model_answer"] in FIXTURES[modality]["options"]
        assert sha256(project.project_dir / row["asset_path"]) == row["asset_sha256"]
        responses.append({"id": qid, "mu": float(row["mu"]), "prediction": row["model_answer"],
                          "answer": KEYS[qid], "is_correct": int(row["is_correct"]),
                          "asset_sha256": row["asset_sha256"], "response_id": ids[row_identity(row)]})
    accuracy = [sum(r["prediction"] == r["answer"] for r in responses if r["mu"] == m) / len(KEYS)
                for m in LEVELS]
    assert [r["accuracy"] for r in score["accuracy_by_miu"]] == accuracy
    calculated = 100 * sum(accuracy) / len(LEVELS)
    assert math.isclose(score["chameleon_score"], calculated, abs_tol=1e-12)
    files = export_reports(project, run, {"markdown": None, "pdf": None})
    reports = verify_report_exports(files["markdown"], files["pdf"], score)
    return {"model": model, "modality": modality, "target_responses": len(responses),
            "correct": sum(r["is_correct"] for r in responses), "score": calculated,
            "verified": verified["ok"], "run_id": run.name, "resume_count": status["resume_count"],
            "transport": metadata["input_representation"], "mu": LEVELS, "accuracy_by_mu": accuracy,
            "responses": responses, "reports": reports, "results_sha256": sha256(run / "results.csv")}


def check_audit(path, report):
    """Join the server's inference log to the saved rows by response ID."""
    responses = {r["response_id"]: r for r in report["responses"]}
    assert len(responses) == COUNT, "Missing or duplicate benchmark response ID"
    comparisons = {}
    revisions = set()
    seen = set()
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            entry = json.loads(line)
            identifier = entry["response_id"]
            if identifier not in responses:
                continue  # An operator may also have probed this model.
            assert identifier not in seen, "Duplicate inference record"
            seen.add(identifier)
            row = responses[identifier]
            assert entry["asset_sha256"] == row["asset_sha256"], "Server saw different asset bytes"
            assert entry["model"] == report["model"] and entry["modality"] == report["modality"]
            assert entry["revision"] == REVISIONS[report["modality"]], "Unexpected model revision"
            revisions.add(entry["revision"])
            logits = entry["logits"]
            assert set(logits) == {"A", "B"}
            assert all(type(v) in (int, float) and math.isfinite(v) for v in logits.values())
            assert entry["prediction"] == row["prediction"] == max(logits, key=logits.get), "Prediction mismatch"
            comparisons[row["mu"], row["answer"]] = logits
            samples = entry["samples"]
            if report["modality"] == "video":
                # Sixteen uniformly timed frames, nearest to eight evenly spaced timestamps.
                assert samples == [0, 2, 4, 6, 9, 11, 13, 15] and all(type(i) is int for i in samples)
            else:
                assert samples is None
    assert seen == set(responses), "Missing server inference records"
    assert len(revisions) == 1, "Model revision changed during the run"
    for level in LEVELS:
        assert comparisons[level, "A"] != comparisons[level, "B"], "Opposite fixtures produced identical logits"
    return {"verified_responses": len(seen), "revision": revisions.pop(),
            "distinct_baseline_predictions": len({r["prediction"] for r in responses.values() if r["mu"] == 0})}


def journey(root, endpoint, modality, model, *, audit=None):
    if not __debug__:
        raise RuntimeError("Release checks require Python assertions to be enabled.")
    if modality not in FIXTURES:
        raise ValueError("Select image, audio or video.")
    directory = Path(root).resolve() / "evidence" / modality
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "projects" / "media-check").exists():
        raise FileExistsError("A media benchmark already exists here. Use --root with a fresh directory.")
    kernel = BenchmarkKernel(directory / "projects")
    endpoint = endpoint.rstrip("/")
    project = _prepare(kernel, directory, endpoint, modality, model)
    run_id = _interrupt(kernel, project)
    recovered = BenchmarkKernel(directory / "projects")
    reopened = recovered.load_project("media-check")
    output = recovered.evaluate(reopened, resume_run_id=run_id)
    run = output["score"].parent
    assert run.name == run_id
    report = _check(recovered, reopened, run, endpoint, modality, model)
    if audit is not None:
        report["audit"] = check_audit(audit, report)
    (directory / "journey.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("REAL_MEDIA_JOURNEY=" + json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".release-test"))
    parser.add_argument("--endpoint", default=ENDPOINT, help=f"Local media server (default {ENDPOINT}).")
    parser.add_argument("--modality", required=True, choices=FIXTURES)
    parser.add_argument("--model", help="Use the bundled model for the chosen modality by default.")
    parser.add_argument("--audit", type=Path, help="Verify the server's independent JSONL inference records.")
    args = parser.parse_args()
    journey(args.root, args.endpoint, args.modality, args.model or MODELS[args.modality], audit=args.audit)
