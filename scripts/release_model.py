"""Opt-in, real CPU model release check. No mock model or hosted credentials.

Run download, serve (in a separate process), then journey. Outputs stay under
.release-test/evidence; the downloaded weights are not part of the package.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import urllib.request


MODEL_REPO = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
MODEL_REVISION = "6dd44a1fb35d11b5d1b28902876ce3cc9e882d0e"
MODEL_FILE = "qwen2.5-0.5b-instruct-q8_0.gguf"
MODEL_SHA256 = "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e"
MODEL_BYTES = 675710816
LLAMA_RELEASE = "b12939"
LLAMA_FILE = "llama-b12939-bin-ubuntu-x64.tar.gz"
LLAMA_SHA256 = "eebe8be35ecdb31d4c34ee1c80bcc3e8b197c5373874a37818e170d60679cdd6"
MODEL_ALIAS = "chameleon-ci"
BASE_URL = "http://127.0.0.1:8080/v1"

# Authored test material, with fixed answer choices and one correct answer.
QUESTIONS = [
    ("addition", "arithmetic", "What is 2 plus 2?", {"A": "3", "B": "4", "C": "5"}, "B"),
    ("capital", "geography", "What is the capital of France?", {"A": "Paris", "B": "Rome", "C": "Berlin"}, "A"),
    ("planet", "science", "Which planet is known as the Red Planet?", {"A": "Venus", "B": "Jupiter", "C": "Mars"}, "C"),
]
FIXTURE_REWRITES = {
    ("addition", 0.5): "What is the sum of 2 and 2?",
    ("addition", 1.0): "Adding 2 to 2 gives which result?",
    ("capital", 0.5): "Which city is France's capital?",
    ("capital", 1.0): "Name the city that serves as the capital of France.",
    ("planet", 0.5): "Which planet has the nickname Red Planet?",
    ("planet", 1.0): "The nickname Red Planet refers to which planet?",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_verified(url, path, expected_hash, max_bytes, expected_size=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and sha256(path) == expected_hash:
        return
    partial = path.with_suffix(path.suffix + ".partial")
    request = urllib.request.Request(url, headers={"User-Agent": "chameleon-release-check"})
    count = 0
    try:
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as output:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                count += len(block)
                if count > max_bytes:
                    raise ValueError("Download exceeds the declared size limit")
                output.write(block)
        if expected_size is not None and count != expected_size:
            raise ValueError(f"Download size mismatch: {count} != {expected_size}")
        if sha256(partial) != expected_hash:
            raise ValueError("Download SHA256 mismatch")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def download(root):
    model = root / "models" / MODEL_FILE
    archive = root / "models" / LLAMA_FILE
    download_verified(
        f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{MODEL_FILE}",
        model, MODEL_SHA256, 1_000_000_000, MODEL_BYTES,
    )
    download_verified(
        f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_RELEASE}/{LLAMA_FILE}",
        archive, LLAMA_SHA256, 100_000_000,
    )
    destination = root / "llama"
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as stream:
        # The digest pins the official archive; data_filter additionally rejects
        # traversal and links which would escape this extraction directory.
        stream.extractall(destination, filter="data")
    evidence = root / "evidence"
    evidence.mkdir(parents=True, exist_ok=True)
    metadata = {
        "repo": MODEL_REPO, "revision": MODEL_REVISION, "filename": MODEL_FILE,
        "sha256": sha256(model), "bytes": model.stat().st_size,
        "model_card_parameters": "0.49 billion", "license": "Apache-2.0",
        "model_card": "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct",
        "weights_source": f"https://huggingface.co/{MODEL_REPO}/blob/{MODEL_REVISION}/{MODEL_FILE}",
        "llama_release": LLAMA_RELEASE, "llama_archive_sha256": LLAMA_SHA256,
        "runtime": "Linux x64 CPU; 2 threads; context 4096; seed 42; temperature 0; max prediction 128",
    }
    (evidence / "model.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata), flush=True)


def serve(root):
    servers = sorted((root / "llama").rglob("llama-server"))
    if servers:
        command = [str(servers[0])]
    else:
        apps = sorted((root / "llama").rglob("llama-app")) + sorted((root / "llama").rglob("llama"))
        apps = [path for path in apps if path.is_file()]
        if not apps:
            raise FileNotFoundError("No llama server executable found in the verified archive")
        command = [str(apps[0]), "serve"]
    command += [
        "--model", str(root / "models" / MODEL_FILE), "--alias", MODEL_ALIAS,
        "--host", "127.0.0.1", "--port", "8080", "--n-gpu-layers", "0",
        "--ctx-size", "4096", "--threads", "2", "--parallel", "1",
        "--seed", "42", "--temp", "0", "--n-predict", "128",
    ]
    print("Starting pinned CPU model: " + " ".join(command), flush=True)
    environment = dict(os.environ)
    libraries = {str(path.parent) for path in (root / "llama").rglob("libllama.so*")}
    environment["LD_LIBRARY_PATH"] = ":".join(sorted(libraries))
    return subprocess.call(command, env=environment)


def write_questions(path):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["question_id", "subject", "question", "answer_options", "correct_answer"])
        writer.writeheader()
        for question_id, subject, question, choices, answer in QUESTIONS:
            writer.writerow(dict(question_id=question_id, subject=subject, question=question,
                                 answer_options=json.dumps(choices), correct_answer=answer))


def probe(root):
    """Log actual answers to both prompt versions before the release journey."""
    from chameleon.distortion.constants import DISTORTION_SYSTEM_PROMPT, get_miu_rule
    from chameleon.distortion.generator import _rewrite_messages, _solved_arithmetic
    from chameleon.models.providers import create_target_adapter
    evidence = root / "evidence"
    evidence.mkdir(parents=True, exist_ok=True)
    observations = []
    with create_target_adapter(MODEL_ALIAS, provider="openai-compatible", base_url=BASE_URL) as model:
        for question_id, _, question, _, _ in QUESTIONS:
            versions = {
                "bare-question": [
                    {"role": "system", "content": DISTORTION_SYSTEM_PROMPT + "\n" + get_miu_rule(0.5)},
                    {"role": "user", "content": question},
                ],
                "explicit-task-and-examples": _rewrite_messages(question, 0.5, 1),
            }
            for version, messages in versions.items():
                response = model.complete(messages)
                record = {"question_id": question_id, "question": question, "prompt_version": version,
                          "response": response, "arithmetic_answer_substitution": _solved_arithmetic(question, response.strip())}
                observations.append(record)
                print("PROMPT_PROBE=" + json.dumps(record, ensure_ascii=False), flush=True)
    (evidence / "prompt-probe.json").write_text(json.dumps(observations, indent=2, ensure_ascii=False), encoding="utf-8")


def journey(root, reviewed=None):
    import pandas as pd
    from chameleon.kernel import BenchmarkKernel

    evidence = root / "evidence"
    evidence.mkdir(parents=True, exist_ok=True)
    projects = evidence / "projects"
    source = evidence / "questions.csv"
    write_questions(source)
    log = evidence / "cli-transcript.txt"

    def cli(*arguments, expected=0):
        command = [sys.executable, "-m", "chameleon", "--projects-dir", str(projects), *map(str, arguments)]
        result = subprocess.run(command, text=True, encoding="utf-8", capture_output=True, timeout=600)
        record = "$ " + " ".join(command) + f"\nexit={result.returncode}\n" + result.stdout + result.stderr
        print(record, flush=True)
        with log.open("a", encoding="utf-8") as stream:
            stream.write(record + "\n")
        if expected is not None and result.returncode != expected:
            raise AssertionError(f"CLI failed: {' '.join(map(str, arguments))}; exit {result.returncode}")
        return result

    cli("validate", "--data", source)
    cli("modules", "--json")
    cli("init", "--name", "real-generated", "--data", source, "--model", MODEL_ALIAS,
        "--provider", "openai-compatible", "--base-url", BASE_URL,
        "--mu", "0,0.5,1", "--distortions-per-question", "1", "--yes")
    cli("settings", "-p", "real-generated", "--json")
    cli("connect", "-p", "real-generated")
    cli("distort", "-p", "real-generated", "--yes", expected=None)
    kernel = BenchmarkKernel(projects)
    project = kernel.load_project("real-generated")
    data = kernel.load_variants(project)
    generated_path = evidence / "generated-variants.csv"
    cli("review", "-p", "real-generated", "--export", generated_path)
    records = json.loads(data.to_json(orient="records", force_ascii=False))
    print("GENERATED_VARIANTS=" + json.dumps(records, ensure_ascii=False), flush=True)
    # The file is exported before any review or fixture edit. It is the actual
    # model generation evidence, including unresolved slots and error labels.
    (evidence / "generated-variants.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    complete = data.distorted_question.astype(str).str.strip().ne("").all()
    if complete:
        before = generated_path.read_bytes()
        cli("distort", "-p", "real-generated", "--yes")
        cli("review", "-p", "real-generated", "--export", generated_path)
        assert generated_path.read_bytes() == before, "A complete generation checkpoint must not change on resume"
        cli("evaluate", "-p", "real-generated", expected=1)
        if reviewed:
            decisions = json.loads(Path(reviewed).read_text(encoding="utf-8"))
            expected = decisions["variants"]
            actual = {row["distortion_id"]: row["distorted_question"] for row in records if row["miu"] != 0}
            assert expected == actual, "Reviewed wording must match every exact generated stem"
            cli("review", "-p", "real-generated", "--approve", "--all",
                "--reviewer", decisions["reviewer"], "--reason", decisions["reason"])
            cli("evaluate", "-p", "real-generated")
        else:
            cli("evaluate", "-p", "real-generated", "--allow-unreviewed")
        verify_report(kernel, project, evidence / "generated-report", approved=bool(reviewed))
        cli("report", "-p", "real-generated")
        cli("report", "-p", "real-generated", "--json")
    else:
        print("GENERATION_INCOMPLETE: actual model did not fill every slot; preserved for inspection.", flush=True)

    # A separately named project exercises the approved journey with authored,
    # inspectable equivalent questions. It never relabels model-generated text.
    cli("init", "--name", "real-reviewed", "--data", source, "--model", MODEL_ALIAS,
        "--provider", "openai-compatible", "--base-url", BASE_URL,
        "--mu", "0,0.5,1", "--distortions-per-question", "1", "--yes")
    fixture_project = kernel.load_project("real-reviewed")
    fixture = data.copy()
    for index, row in fixture.iterrows():
        if float(row.miu) != 0:
            fixture.at[index, "distorted_question"] = FIXTURE_REWRITES[(row.question_id, float(row.miu))]
            fixture.at[index, "semantic_review"] = "unreviewed"
    for column in ("generator_model", "generator_provider", "generation_error"):
        if column in fixture:
            fixture[column] = ""
    authored_path = evidence / "authored-variants.csv"
    fixture.to_csv(authored_path, index=False)
    cli("review", "-p", "real-reviewed", "--import", authored_path)
    cli("evaluate", "-p", "real-reviewed", expected=1)
    cli("review", "-p", "real-reviewed", "--approve", "--all", "--reviewer", "Release fixture review",
        "--reason", "Authored fixture paraphrases preserve addition operands, France capital relation, and Red Planet identity. Choices and keys are unchanged.")
    cli("evaluate", "-p", "real-reviewed")
    verify_report(kernel, fixture_project, evidence / "reviewed-report", approved=True)
    cli("report", "-p", "real-reviewed")
    cli("report", "-p", "real-reviewed", "--json")
    cli("status", "-p", "real-reviewed", "--json")
    cli("analyze", "-p", "real-reviewed")
    summary = {"generation_complete": bool(complete), "generated_semantics_reviewed": bool(reviewed),
               "approved_fixture_run": True, "model": MODEL_ALIAS, "question_count": len(QUESTIONS),
               "mu": [0, 0.5, 1], "live_requests": True, "mocked": False}
    (evidence / "journey.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("REAL_MODEL_JOURNEY=" + json.dumps(summary), flush=True)
    if not complete:
        raise AssertionError("Generation was incomplete; inspected evidence and manual repair are required before declaring this journey complete")


def verify_report(kernel, project, destination, approved):
    import pandas as pd
    report = kernel.latest_report(project)
    if isinstance(report, dict):
        report = Path(report.get("score", report.get("report"))).parent
    report = Path(report)
    if report.is_file():
        report = report.parent
    shutil.copytree(report, destination, dirs_exist_ok=True)
    for filename in ("score.json", "REPORT.md", "results.csv", "failures.csv"):
        assert (destination / filename).is_file(), f"Missing report: {filename}"
    score = json.loads((destination / "score.json").read_text(encoding="utf-8"))
    assert score["coverage"] == {"completed": 9, "expected": 9, "fraction": 1.0}
    assert score["synthetic_demo"] is False
    assert score["semantic_review"]["approved"] == (6 if approved else 0)
    assert isinstance(score["chameleon_score"], (float, int))
    assert len(score["dataset_sha256"]) == len(score["experiment_sha256"]) == 64
    rows = pd.read_csv(destination / "results.csv", keep_default_na=False)
    assert len(rows) == 9
    assert rows.evaluation_status.isin(["completed", "invalid_answer"]).all()
    assert rows.response_source.eq("target_evaluation").all()
    print("REAL_REPORT=" + json.dumps(score, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["download", "serve", "probe", "journey"])
    parser.add_argument("--root", type=Path, default=Path(".release-test"))
    parser.add_argument("--reviewed", type=Path, help="Exact generated wording and reviewer decision JSON")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "journey":
        journey(root, args.reviewed)
    elif args.action == "probe":
        probe(root)
    elif args.action == "download":
        download(root)
    else:
        return serve(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
