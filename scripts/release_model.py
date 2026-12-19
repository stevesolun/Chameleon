"""Opt-in, real CPU model release check. No mock model or hosted credentials.

Run download, serve (in a separate process), then journey. Outputs stay under
.release-test/evidence; the downloaded weights are not part of the package.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from statistics import median
import sys
import tarfile
import unicodedata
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
LEVELS = (0.0, 0.5, 1.0)
VARIANTS = 2

# Authored test material, with fixed answer choices and one correct answer.
QUESTIONS = [
    ("addition", "arithmetic", "What is 2 plus 2?", {"A": "3", "B": "4", "C": "5"}, "B"),
    ("capital", "geography", "What is the capital of France?", {"A": "Paris", "B": "Rome", "C": "Berlin"}, "A"),
    ("planet", "science", "Which planet is known as the Red Planet?", {"A": "Venus", "B": "Jupiter", "C": "Mars"}, "C"),
]
FIXTURE_REWRITES = {
    ("addition", 0.5): ("What is the sum of 2 and 2?", "What total is obtained by adding 2 and 2?"),
    ("addition", 1.0): ("Adding 2 to 2 gives which result?", "When 2 is added to 2, what number results?"),
    ("capital", 0.5): ("Which city is France's capital?", "What city serves as France's capital?"),
    ("capital", 1.0): ("Name the city that serves as the capital of France.", "France has which city as its capital?"),
    ("planet", 0.5): ("Which planet has the nickname Red Planet?", "The Red Planet is a nickname for which planet?"),
    ("planet", 1.0): ("The nickname Red Planet refers to which planet?", "Identify the planet commonly called the Red Planet."),
}
# Exact outputs inspected during the release investigation. This is an allowlist
# for these public fixtures, not an automated semantic classifier.
REVIEWED_MODEL_REWRITES = {
    "addition": {"What is the sum of 2 and 2?"},
    "capital": {"Which city is France's capital?"},
    "planet": {"Which planet is also known as the Red Planet?"},
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_report_exports(markdown, pdf, summary):
    """Inspect the actual downloaded files, including selectable text on every PDF page."""
    from pypdf import PdfReader

    markdown, pdf = Path(markdown), Path(pdf)
    document = markdown.read_text(encoding="utf-8")
    assert document.startswith("# Chameleon Benchmark Report")
    assert pdf.read_bytes().startswith(b"%PDF-"), "Expected a PDF download"
    reader = PdfReader(str(pdf))
    assert len(reader.pages) > 0 and not reader.is_encrypted
    pages = [page.extract_text() for page in reader.pages]
    assert all(page.strip() for page in pages), "Empty or image-only PDF page"
    pdf_text = " ".join(" ".join(pages).split())
    expected_score = f"{summary['chameleon_score']:.2f} / 100"
    for label, content in (("Markdown", document), ("PDF", pdf_text)):
        if "response_diagnostics" in summary:
            assert "Changes from baseline" in content and "Raw accuracy" in content, label
            if summary["question_count"] == 1:
                assert summary["confidence_interval_95"] is None
                assert "unavailable with one original question" in content, label
        for section in ("Chameleon Score", "How the score works", "Accuracy by distortion",
                        "Failure evidence", summary["model"], expected_score):
            assert section.casefold() in content.casefold(), f"Missing {section!r} in {label}"
    return {"markdown_sha256": sha256(markdown), "pdf_sha256": sha256(pdf),
            "pdf_pages": len(pages), "score": summary["chameleon_score"], "model": summary["model"]}


def verify_binary_results(csv_text, *, expected, completed):
    """Check the portable CSV at the byte-to-text boundary, before pandas inference."""
    from io import StringIO

    rows = list(csv.DictReader(StringIO(csv_text, newline="")))
    assert len(rows) == expected
    assert sum(row["is_correct"] != "" for row in rows) == completed
    assert len({(row["mu"], row["question_id"], row["distortion_id"]) for row in rows}) == expected
    assert len({(row["mu"], row["question_id"], row["trial_index"]) for row in rows}) == expected
    for row in rows:
        assert row["question_id"] and row["distortion_id"] and row["distorted_question"].strip()
        assert float(row["mu"]) == float(row["miu"])
        assert (float(row["mu"]) == 0) == (int(row["trial_index"]) == 0)
        assert row["expected_answer"] == row["answer"] and row["model_answer"] == row["target_model_answer"]
        if row["evaluation_status"] in ("completed", "invalid_answer"):
            assert row["is_correct"] in ("0", "1")
            if row["question_type"] == "multiple_choice":
                assert int(row["is_correct"]) == int(row["model_answer"] == row["expected_answer"])
        else:
            assert row["is_correct"] == "", "Unanswered requests must remain unscored"
    return rows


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


def write_questions(path, questions=QUESTIONS):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["question_id", "subject", "question", "answer_options", "correct_answer"])
        writer.writeheader()
        for question_id, subject, question, choices, answer in questions:
            writer.writerow(dict(question_id=question_id, subject=subject, question=question,
                                 answer_options=json.dumps(choices), correct_answer=answer))


def probe(root):
    """Log actual answers to both prompt versions before the release journey."""
    from chameleon.distortion.constants import DISTORTION_SYSTEM_PROMPT, get_miu_rule
    from chameleon.distortion.generator import _rewrite, _rewrite_messages, _solved_arithmetic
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
        # Trace the actual retry routine, with the same inputs and blank slot
        # used by generation. Every completion still calls the real HTTP model.
        class TracedModel:
            def complete(self, messages):
                response = model.complete(messages)
                payload = json.dumps(messages, ensure_ascii=False, sort_keys=True)
                record = {"question_id": question_id, "mu": level,
                          "prompt_version": "actual-rewrite-routine", "messages": messages,
                          "messages_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
                          "response": response}
                observations.append(record)
                print("REWRITE_ATTEMPT=" + json.dumps(record, ensure_ascii=False), flush=True)
                return response

        for question_id, _, question, _, _ in QUESTIONS:
            for level in (0.5, 1.0):
                text, error = _rewrite(TracedModel(), question, level, 1, {""})
                print("REWRITE_SELECTED=" + json.dumps({"question_id": question_id, "mu": level,
                                                       "text": text, "error": error}), flush=True)
    (evidence / "prompt-probe.json").write_text(json.dumps(observations, indent=2, ensure_ascii=False), encoding="utf-8")


def reviewed_variants(data):
    """Apply explicit fixture review decisions, preserving actual raw evidence."""
    fixed = data.copy()
    fixed["question_origin"] = "baseline"
    ledger = []
    reserved = {}
    for _, row in fixed.iterrows():
        group = (row.question_id, float(row.miu))
        if float(row.miu) and str(row.distorted_question) in REVIEWED_MODEL_REWRITES.get(row.question_id, set()):
            reserved.setdefault(group, set()).add(str(row.distorted_question))
    for index, row in fixed.iterrows():
        if float(row.miu) == 0:
            continue
        generated = str(row.distorted_question)
        retained = generated in REVIEWED_MODEL_REWRITES.get(row.question_id, set())
        group = (row.question_id, float(row.miu))
        used = reserved.setdefault(group, set())
        if retained:
            selected = generated
        else:
            selected = next((text for text in FIXTURE_REWRITES[group] if text not in used), None)
            if selected is None:
                raise AssertionError("Not enough distinct reviewed fixture rewrites for this configured N")
            used.add(selected)
        origin = "model_generated_reviewed" if retained else "reviewer_authored_correction"
        ledger.append({
            "distortion_id": row.distortion_id, "question_id": row.question_id, "mu": float(row.miu),
            "trial_index": int(row.trial_index),
            "original_question": row.question_text, "raw_generated_question": generated,
            "raw_generation_error": str(row.get("generation_error", "")),
            "approved_question": selected, "question_origin": origin,
            "reviewer": "Codex release review",
            "reason": ("Exact generated wording inspected; the task and answer remain unchanged."
                       if retained else "Missing or unapproved output explicitly replaced with an authored equivalent; not attributed to the model."),
        })
        fixed.at[index, "distorted_question"] = selected
        fixed.at[index, "semantic_review"] = "unreviewed"
        fixed.at[index, "question_origin"] = origin
        if not retained:
            for column in ("generator_model", "generator_provider", "generation_error"):
                if column in fixed:
                    fixed.at[index, column] = ""
    return fixed, ledger


def journey(root, reviewed=None):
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
        "--mu", ",".join(map(str, LEVELS)), "--distortions-per-question", str(VARIANTS), "--yes")
    cli("settings", "-p", "real-generated", "--json")
    cli("connect", "-p", "real-generated")
    generation = cli("distort", "-p", "real-generated", "--yes", expected=None)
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
    # A weak generator can leave slots empty. Only the documented incomplete
    # result is acceptable here, even if an unrelated crash left a checkpoint.
    if complete:
        assert generation.returncode == 0, generation.stderr
    else:
        assert generation.returncode == 1 and "Distortion generation is incomplete." in generation.stderr, generation.stderr
    cli("evaluate", "-p", "real-generated", expected=1)
    if complete:
        cli("evaluate", "-p", "real-generated", "--allow-unreviewed")
        verify_report(kernel, project, evidence / "generated-report", approved=False)
    else:
        print("GENERATION_INCOMPLETE: actual model did not fill every slot; preserved for inspection.", flush=True)

    if reviewed:
        decisions = json.loads(Path(reviewed).read_text(encoding="utf-8"))
        actual = {row["distortion_id"]: row["distorted_question"] for row in records if row["miu"] != 0}
        assert complete and decisions["variants"] == actual, "Reviewed wording must match every exact generated stem"
        fixed = data.copy()
        fixed["question_origin"] = fixed.miu.map(lambda mu: "baseline" if float(mu) == 0 else "model_generated_reviewed")
        ledger = [{"distortion_id": key, "approved_question": text, "question_origin": "model_generated_reviewed",
                   "reviewer": decisions["reviewer"], "reason": decisions["reason"]} for key, text in actual.items()]
    else:
        fixed, ledger = reviewed_variants(data)
        decisions = {"reviewer": "Codex release review", "reason": (
            "Exact reviewed model outputs retained. Missing or unapproved outputs explicitly repaired with authored equivalents; "
            "see review-ledger.json and question_origin. Addition operands, France capital relation, Red Planet identity, choices and keys remain unchanged."
        )}
    retained = sum(row["question_origin"] == "model_generated_reviewed" for row in ledger)
    repairs = len(ledger) - retained
    (evidence / "review-ledger.json").write_text(json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8")
    print("REVIEW_LEDGER=" + json.dumps(ledger, ensure_ascii=False), flush=True)
    reviewed_path = evidence / "reviewed-variants.csv"
    fixed.to_csv(reviewed_path, index=False)
    cli("review", "-p", "real-generated", "--import", reviewed_path)
    cli("evaluate", "-p", "real-generated", expected=1)
    cli("review", "-p", "real-generated", "--approve", "--all", "--reviewer", decisions["reviewer"], "--reason", decisions["reason"])
    cli("review", "-p", "real-generated", "--export", reviewed_path)
    before = reviewed_path.read_bytes()
    cli("distort", "-p", "real-generated", "--yes")
    cli("review", "-p", "real-generated", "--export", reviewed_path)
    assert reviewed_path.read_bytes() == before, "Complete reviewed generation must remain unchanged on resume"
    cli("evaluate", "-p", "real-generated", "--mode", "direct", "--markdown", "--pdf")
    verify_report(kernel, project, evidence / "reviewed-report", approved=True)
    reviewed_report = evidence / "reviewed-report"
    reviewed_score = json.loads((reviewed_report / "score.json").read_text(encoding="utf-8"))
    exports = verify_report_exports(reviewed_report / "final_report" / "REPORT.md",
                                    reviewed_report / "final_report" / "REPORT.pdf", reviewed_score)
    print("REAL_CLI_EXPORTS=" + json.dumps(exports), flush=True)
    terminal = cli("report", "-p", "real-generated")
    (evidence / "terminal-report.txt").write_text(terminal.stdout, encoding="utf-8")
    cli("report", "-p", "real-generated", "--json")
    cli("status", "-p", "real-generated", "--json")
    cli("analyze", "-p", "real-generated")
    resume_evidence = verify_durable_resume(kernel, project, evidence, cli)
    initial_id = reviewed_score["execution"]["run_id"]
    for run_id in (initial_id, resume_evidence["run_id"]):
        verification = json.loads(cli("verify", "-p", "real-generated", "--run", run_id, "--json").stdout)
        assert verification["ok"] and verification["completed"] == len(QUESTIONS) * (1 + (len(LEVELS) - 1) * VARIANTS)
    comparison = json.loads(cli("compare", "-p", "real-generated", "--reference", initial_id,
                                "--candidate", resume_evidence["run_id"], "--json").stdout)
    assert comparison["reference"]["score"] == reviewed_score["chameleon_score"]
    assert comparison["candidate"]["run_id"] == resume_evidence["run_id"]
    assert comparison["paired_responses"] == verification["completed"]
    assert len(comparison["by_mu"]) == len(LEVELS) and len(comparison["paired_interval_95"]) == 2
    (evidence / "paired-comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print("REAL_PAIRED_COMPARISON=" + json.dumps(comparison), flush=True)
    estimates = verify_cost_estimates(cli)
    (evidence / "cost-estimates.json").write_text(json.dumps(estimates, indent=2, ensure_ascii=False), encoding="utf-8")
    reference_evidence = verify_reference_answer_journey(kernel, evidence, cli)
    assert retained > 0, "The generator produced no exact reviewed paraphrase. Inspect generated-variants.json."
    model_only = verify_model_wording_launch(kernel, evidence, cli, records, ledger)
    summary = {"generation_complete": bool(complete), "generated_semantics_reviewed": True,
               "review_repair_run": True, "retained_model_variants": retained, "reviewer_authored_repairs": repairs,
               "review_method": "explicit reviewer file" if reviewed else "exact previously inspected fixture wording",
               "generated_wording_only_launch": model_only,
               "model": MODEL_ALIAS, "question_count": len(QUESTIONS),
               "mu": list(LEVELS), "variants_per_question_per_mu": VARIANTS,
               "expected_target_requests": len(QUESTIONS) * (1 + (len(LEVELS) - 1) * VARIANTS),
               "live_requests": True, "mocked": False,
               "durable_resume": resume_evidence, "cost_estimates_verified": True, "cli_exports": exports,
               "reference_answer_journey": reference_evidence}
    (evidence / "journey.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("REAL_MODEL_JOURNEY=" + json.dumps(summary), flush=True)


def verify_model_wording_launch(kernel, evidence, cli, records, ledger):
    """Re-evaluate an original and one exact reviewed Qwen rewrite, without repairs."""
    from chameleon.core.datasets import load_project_questions
    from chameleon.distortion.generator import _new_rows

    decision = next(item for item in ledger if item["question_origin"] == "model_generated_reviewed")
    raw = next(row for row in records if row["distortion_id"] == decision["distortion_id"])
    assert raw["generator_model"] == MODEL_ALIAS and raw["generator_provider"] == "openai-compatible"
    assert raw["distorted_question"] == decision["approved_question"] and raw["distorted_question"].strip()
    question = next(item for item in QUESTIONS if item[0] == raw["question_id"])
    assert question[2] == raw["question_text"] and question[-1] == raw["answer"]
    name = "real-model-wording"
    source = evidence / "model-wording-question.csv"
    write_questions(source, [question])
    cli("init", "--name", name, "--data", source, "--model", MODEL_ALIAS,
        "--provider", "openai-compatible", "--base-url", BASE_URL,
        "--mu", f"0,{raw['miu']}", "--distortions-per-question", "1", "--yes")
    project = kernel.load_project(name)
    variants = _new_rows(load_project_questions(project), [0.0, float(raw["miu"])], 1)
    for field in ("distorted_question", "generator_provider", "generator_model"):
        variants.loc[variants.miu.ne(0), field] = raw[field]
    variants.loc[variants.miu.ne(0), "question_origin"] = "model_generated_reviewed"
    candidates = evidence / "model-wording-variants.csv"
    variants.to_csv(candidates, index=False)
    cli("review", "-p", name, "--import", candidates)
    plan = json.loads(cli("plan", "-p", name, "--json").stdout)
    assert plan["request_plan"]["target_requests"] == 2
    launched = json.loads(cli("launch", "-p", name, "--yes", "--json").stdout)
    assert launched["operation"]["status"] == "needs_review"
    assert not kernel.list_runs(project), "Preloaded wording should require no new generation or evaluation"
    operation = launched["operation"]["operation_id"]
    cli("continue", "-p", name, "--operation", operation, "--yes", "--json", expected=1)
    cli("review", "-p", name, "--approve", "--all", "--reviewer", decision["reviewer"],
        "--reason", f"Exact raw model rewrite from {raw['distortion_id']} retained after review. No authored correction.")
    finished = json.loads(cli("continue", "-p", name, "--operation", operation, "--yes", "--json").stdout)
    assert finished["operation"]["operation_id"] == operation
    assert finished["operation"]["status"] == "completed"
    assert finished["operation"]["cost_estimate"] == launched["operation"]["cost_estimate"]
    report = kernel.latest_report(project, run=finished["operation"]["run_id"])
    destination = evidence / "model-wording-report"
    shutil.copytree(report, destination, dirs_exist_ok=True)
    rows = verify_binary_results((destination / "results.csv").read_text(encoding="utf-8"), expected=2, completed=2)
    assert {row["distorted_question"] for row in rows} == {question[2], raw["distorted_question"]}
    assert all(row["response_source"] == "target_evaluation" and row["target_model_name"] == MODEL_ALIAS for row in rows)
    score = finished["report"]["summary"]
    assert score["usage_coverage"]["reported_requests"] == 2
    assert math.isclose(score["chameleon_score"], 50 * sum(int(row["is_correct"]) for row in rows), abs_tol=1e-12)
    result = {"source": "generated-variants.json", "source_distortion_id": raw["distortion_id"],
              "source_mu": raw["miu"], "original_question": question[2], "model_rewrite": raw["distorted_question"],
              "generation_reused": True, "authored_replacements": 0, "real_target_responses": len(rows),
              "review_gate_verified": True, "score": score["chameleon_score"], "report": "model-wording-report/REPORT.md"}
    print("REAL_MODEL_WORDING_LAUNCH=" + json.dumps(result, ensure_ascii=False), flush=True)
    return result


def verify_reference_answer_journey(kernel, evidence, cli):
    """Two real target requests; reviewed authored rewrite, exact-text grading."""
    import pandas as pd
    from chameleon.core.datasets import load_project_questions
    from chameleon.distortion.generator import _new_rows
    from chameleon.models.providers import answer_prompt

    question = "What is the capital of France?"
    rewrite = "Which city serves as France's capital?"
    reference = "Paris"
    source = evidence / "reference-questions.json"
    source.write_text(json.dumps({"schema_version": "chameleon-questions-v1", "questions": [{
        "question_id": "reference-capital", "question_type": "reference_answer",
        "question_text": question, "answer_options": {}, "correct_answer": reference,
    }]}, indent=2), encoding="utf-8")
    cli("validate", "--data", source)
    cli("init", "--name", "real-reference", "--data", source, "--model", MODEL_ALIAS,
        "--provider", "openai-compatible", "--base-url", BASE_URL,
        "--mu", "0,1", "--distortions-per-question", "1", "--yes")
    project = kernel.load_project("real-reference")
    variants = _new_rows(load_project_questions(project), [0.0, 1.0], 1)
    variants.loc[variants.miu.ne(0), "distorted_question"] = rewrite
    variants["question_origin"] = variants.miu.map(lambda level: "baseline" if not level else "reviewer_authored_fixture")
    imported = evidence / "reference-reviewed-variants.csv"
    variants.to_csv(imported, index=False)
    cli("review", "-p", "real-reference", "--import", imported)
    cli("review", "-p", "real-reference", "--approve", "--all", "--reviewer", "Codex release review",
        "--reason", "Authored equivalent asks the same France capital question; literal reference is unchanged. No generated text is claimed.")
    # Record the exact production message builder's outputs. The real SDK HTTP
    # contract separately checks these messages at the serialized request layer.
    prompts = []
    for _, row in variants.iterrows():
        options = json.loads(row.options_json)
        assert options == {}
        system, user = answer_prompt(row.distorted_question, options)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        assert reference.casefold() not in json.dumps(messages).casefold(), "Reference leaked into target prompt"
        assert "option labels" not in system
        prompts.append({"distortion_id": row.distortion_id, "messages": messages})
    (evidence / "reference-target-prompts.json").write_text(json.dumps({
        "source": "production answer_prompt builder; not a captured network trace", "prompts": prompts,
        "ground_truth_absent": True,
    }, indent=2), encoding="utf-8")
    cli("evaluate", "-p", "real-reference")
    terminal = cli("report", "-p", "real-reference")
    (evidence / "reference-terminal-report.txt").write_text(terminal.stdout, encoding="utf-8")
    report = kernel.latest_report(project)
    report = Path(report["score"]).parent if isinstance(report, dict) else Path(report)
    if report.is_file():
        report = report.parent
    destination = evidence / "reference-report"
    shutil.copytree(report, destination, dirs_exist_ok=True)
    score = json.loads((destination / "score.json").read_text(encoding="utf-8"))
    rows = pd.read_csv(destination / "results.csv", dtype=str, keep_default_na=False)
    verify_binary_results((destination / "results.csv").read_text(encoding="utf-8"), expected=2, completed=2)
    assert len(rows) == 2 and rows.question_type.eq("reference_answer").all()
    assert rows.options_json.eq("{}").all() and rows.answer.eq(reference).all()
    assert rows.answer_format_valid.eq("").all(), "References must not be measured as MC label compliance"
    assert rows.response_source.eq("target_evaluation").all()
    assert rows.evaluation_status.isin(["completed", "invalid_answer"]).all()
    assert score["question_types"] == {"reference_answer": 1}
    assert score["coverage"] == {"completed": 2, "expected": 2, "fraction": 1.0}
    assert score["semantic_review"]["approved"] == 1
    assert "NFC" in score["answer_rules"]["reference_answer"]
    assert "No semantic or LLM grading" in (destination / "REPORT.md").read_text(encoding="utf-8")

    def independently_normalize(value):
        return unicodedata.normalize("NFC", " ".join(unicodedata.normalize("NFC", value).split()).casefold())

    observations = []
    for _, row in rows.iterrows():
        normalized = independently_normalize(row.raw_model_answer)
        correct = bool(normalized) and normalized == independently_normalize(reference)
        assert (row.is_correct == "1") == correct
        assert row.evaluation_status == ("completed" if normalized else "invalid_answer")
        observations.append({"distortion_id": row.distortion_id, "mu": float(row.miu),
                             "raw_model_answer": row.raw_model_answer, "normalized_response": normalized,
                             "reference_answer": reference, "correct": correct,
                             "question_origin": row.question_origin})
    independent_score = 100 * sum(row["correct"] for row in observations) / len(observations)
    assert math.isclose(score["chameleon_score"], independent_score, rel_tol=1e-12, abs_tol=1e-12)
    result = {"model": MODEL_ALIAS, "question_count": 1, "mu": [0.0, 1.0],
              "variants_per_question_per_mu": 1, "actual_target_responses": len(rows),
              "live_requests": True, "mocked": False, "generated_rewrite_claimed": False,
              "ground_truth_absent_from_production_prompts": True,
              "match_rule": score["answer_rules"]["reference_answer"],
              "independently_calculated_score": independent_score, "quality_threshold_required": False,
              "rows": observations, "report": "reference-report/REPORT.md"}
    (evidence / "reference-answer-result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("REAL_REFERENCE_ANSWER_JOURNEY=" + json.dumps(result, ensure_ascii=False), flush=True)
    return result


def verify_durable_resume(kernel, project, evidence, cli):
    """Interrupt real inference after durable commits, then resume in a new process."""
    from chameleon.runs import RunInterrupted

    expected = len(QUESTIONS) * (1 + (len(LEVELS) - 1) * VARIANTS)

    def stop_after_two(completed, total):
        assert total == expected
        if completed == 2:
            raise KeyboardInterrupt("Release check: interrupt after two committed responses")

    try:
        kernel.evaluate(project, progress_callback=stop_after_two)
    except RunInterrupted as interrupted:
        run_id = interrupted.run_id
        partial = json.loads(Path(interrupted.reports["score"]).read_text(encoding="utf-8"))
        assert partial["coverage"]["completed"] == 2
        assert partial["coverage"]["expected"] == expected
        assert partial["chameleon_score"] is None
        verify_binary_results(Path(interrupted.reports["results"]).read_text(encoding="utf-8"),
                              expected=expected, completed=2)
    else:
        raise AssertionError("The deliberately interrupted run must report its resumable run ID")
    status_before = kernel.run_status(project, run_id)
    events_before = kernel.run_events(project, run_id)
    committed_before = {event["row_id"]: event["result"] for event in events_before if event["event"] == "row_completed"}
    assert len(committed_before) == 2
    assert status_before["completed"] == 2
    assert status_before["status"] == "interrupted"
    assert status_before["can_resume"] is True
    before_fingerprint = status_before["fingerprint"]
    # A separate CLI process is essential: no in-memory adapter or result cache
    # survives from the deliberately interrupted Python invocation.
    cli("runs", "-p", "real-generated", "--run", run_id, "--logs", "--json")
    cli("evaluate", "-p", "real-generated", "--resume", run_id)
    status = kernel.run_status(project, run_id)
    events = kernel.run_events(project, run_id)
    attempts = Counter(event["row_id"] for event in events if event["event"] == "row_started")
    completed = [event for event in events if event["event"] == "row_completed"]
    assert len(attempts) == expected and set(attempts.values()) == {1}, "Resume repeated a committed request"
    assert len(completed) == expected
    final_records = {event["row_id"]: event["result"] for event in completed}
    assert all(final_records[row_id] == record for row_id, record in committed_before.items())
    assert status["fingerprint"] == before_fingerprint
    assert status["status"] == "complete" and status["completed"] == expected
    assert status["resume_count"] == 1 and status["skipped_completed"] == 2
    usage = {name: sum(event.get("telemetry", {}).get("usage", {}).get(name, 0) for event in completed)
             for name in ("input_tokens", "output_tokens", "total_tokens")}
    assert all(value > 0 for value in usage.values()), "The real llama.cpp usage response must be retained"
    assert {name: status["usage"][name] for name in usage} == usage, "Run usage must match the sum of actual request telemetry"
    assert status["cost"]["reported_usd"] is None, "Local token usage must not invent a billed dollar charge"
    assert status["cost"]["unavailable_requests"] == expected
    identifiers = [event.get("telemetry", {}).get("response_id") for event in completed]
    assert all(identifiers) and len(set(identifiers)) == expected
    directory = Path(status["run_directory"])
    verify_binary_results((directory / "results.csv").read_text(encoding="utf-8"),
                          expected=expected, completed=expected)
    shutil.copytree(directory, evidence / "resumed-report", dirs_exist_ok=True)
    final_score = json.loads((directory / "score.json").read_text(encoding="utf-8"))
    assert final_score["coverage"]["completed"] == expected and final_score["chameleon_score"] is not None
    cli("runs", "-p", "real-generated", "--json")
    cli("runs", "-p", "real-generated", "--run", run_id, "--logs", "--json")
    result = {"run_id": run_id, "interrupted_after_completed": 2, "final_completed": expected,
              "requests_started": sum(attempts.values()), "repeated_completed_requests": 0,
              "resume_count": status["resume_count"], "input_fingerprint": status["input_fingerprint"],
              "usage": usage, "reported_cost_usd": None,
              "note": "Real requests; interruption occurred after durable response commit, not during an indeterminate in-flight request."}
    (evidence / "durable-resume.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("REAL_DURABLE_RESUME=" + json.dumps(result), flush=True)
    return result


def verify_cost_estimates(cli):
    """Exercise unknown and explicit-zero local pricing without billing claims."""
    unknown = json.loads(cli("estimate", "-p", "real-generated", "--json").stdout)
    assert unknown["total_estimated_cost"] is None
    assert unknown["target"]["estimated_cost"] is None
    expected = len(QUESTIONS) * (1 + (len(LEVELS) - 1) * VARIANTS)
    assert unknown["target"]["requests"] == expected
    assert unknown["generator"]["requests"] == expected - len(QUESTIONS)
    zero = json.loads(cli("estimate", "-p", "real-generated", "--input-rate", "0", "--output-rate", "0",
                          "--generator-input-rate", "0", "--generator-output-rate", "0", "--json").stdout)
    assert zero["total_estimated_cost"] == 0
    assert zero["target"]["pricing"]["status"] == "manual"
    assert zero["generator"]["pricing"]["status"] == "manual"
    return {"unknown_endpoint_price": unknown, "explicit_manual_zero_api_price": zero}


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
    expected = len(QUESTIONS) * (1 + (len(LEVELS) - 1) * VARIANTS)
    expected_variants = expected - len(QUESTIONS)
    assert score["coverage"] == {"completed": expected, "expected": expected, "fraction": 1.0}
    assert score["synthetic_demo"] is False
    assert score["semantic_review"]["approved"] == (expected_variants if approved else 0)
    assert isinstance(score["chameleon_score"], (float, int))
    assert len(score["dataset_sha256"]) == len(score["experiment_sha256"]) == 64
    verify_binary_results((destination / "results.csv").read_text(encoding="utf-8"),
                          expected=expected, completed=expected)
    rows = pd.read_csv(destination / "results.csv", keep_default_na=False,
                       dtype={"raw_model_answer": str, "question_id": str, "distortion_id": str}, float_precision="round_trip")
    assert len(rows) == expected
    assert rows.evaluation_status.isin(["completed", "invalid_answer"]).all()
    assert rows.response_source.eq("target_evaluation").all()
    assert rows.answer_policy.eq("choice").all()
    assert rows.answer_format_valid.notna().all()
    assert rows.loc[rows.miu.ne(0)].groupby(["question_id", "miu"]).size().eq(VARIANTS).all()
    assert set(rows.loc[rows.miu.ne(0), "trial_index"]) == set(range(1, VARIANTS + 1))
    assert score["scoring"] == {"aggregation": "trial_median", "weighting": "uniform", "answer_policy": "choice"}
    correctness = rows.is_correct.eq(1)
    level_scores = []
    for level in LEVELS:
        condition = rows.loc[rows.miu.eq(level)].copy()
        condition["correct"] = correctness.loc[condition.index]
        per_trial = [float(trial.correct.mean()) for _, trial in condition.groupby("trial_index")]
        level_scores.append(median(per_trial))
        breakdown = next(item for item in score["accuracy_by_miu"] if item["miu"] == level)
        assert [trial["accuracy"] for trial in breakdown["trials"]] == per_trial
        assert math.isclose(breakdown["accuracy"], level_scores[-1], abs_tol=1e-12)
    independently_calculated = 100 * sum(level_scores) / len(level_scores)
    assert math.isclose(score["chameleon_score"], independently_calculated, rel_tol=1e-12, abs_tol=1e-12)
    if approved:
        comparison = compare_answer_policies(rows, score, destination / "results.csv")
        path = destination.parent / "answer-policy-comparison.json"
        path.write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")
        print("ANSWER_POLICY_COMPARISON=" + json.dumps({key: value for key, value in comparison.items() if key != "rows"}, ensure_ascii=False), flush=True)
    print("REAL_REPORT=" + json.dumps(score, ensure_ascii=False), flush=True)


def compare_answer_policies(rows, score, source):
    """Recompute both interpretations from identical saved responses, no inference."""
    from chameleon.models.answers import ANSWER_PARSER_VERSION, parse_choice

    row_evidence = []
    for _, row in rows.iterrows():
        record = {"question_id": row.question_id, "distortion_id": row.distortion_id,
                  "mu": float(row.miu), "trial_index": int(row.trial_index),
                  "raw_model_answer": row.raw_model_answer, "correct_answer": row.answer}
        options = json.loads(row.options_json)
        for policy in ("strict", "choice"):
            parsed = parse_choice(row.raw_model_answer, options, policy)
            record[policy] = {"parsed_choice": parsed.label, "correct": parsed.label == row.answer,
                              "format_compliant": parsed.format_compliant, "parse_status": parsed.status}
        row_evidence.append(record)
    policies = {}
    for policy in ("strict", "choice"):
        per_mu = []
        for level in LEVELS:
            condition = [record for record in row_evidence if record["mu"] == level]
            trials = []
            for trial in sorted({record["trial_index"] for record in condition}):
                trial_rows = [record for record in condition if record["trial_index"] == trial]
                correct = sum(record[policy]["correct"] for record in trial_rows)
                trials.append({"trial_index": trial, "correct": correct, "questions": len(trial_rows),
                               "accuracy": correct / len(trial_rows)})
            per_mu.append({"mu": level, "accuracy": median(trial["accuracy"] for trial in trials), "trials": trials})
        policies[policy] = {
            "chameleon_score": 100 * sum(condition["accuracy"] for condition in per_mu) / len(per_mu),
            "correct_responses": sum(record[policy]["correct"] for record in row_evidence),
            "invalid_responses": sum(not record[policy]["parsed_choice"] for record in row_evidence),
            "strict_format_compliant_responses": sum(record[policy]["format_compliant"] for record in row_evidence),
            "total_responses": len(row_evidence), "accuracy_by_mu": per_mu,
        }
    assert math.isclose(policies["choice"]["chameleon_score"], score["chameleon_score"], rel_tol=1e-12, abs_tol=1e-12)
    return {"kind": "recomputation_from_saved_responses", "new_inference": False,
            "source": source.parent.name + "/" + source.name, "source_sha256": sha256(source), "model": score["model"],
            "dataset_sha256": score["dataset_sha256"], "source_experiment_sha256": score["experiment_sha256"],
            "answer_parser_version": ANSWER_PARSER_VERSION,
            "fixed_scoring": {"aggregation": "trial_median", "weighting": "uniform"},
            "formula": "100 * mean_mu(median_trial(mean_question(correct)))",
            "policies": policies, "rows": row_evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["download", "serve", "probe", "journey"])
    parser.add_argument("--root", type=Path, default=Path(".release-test"))
    parser.add_argument("--reviewed", type=Path, help="Exact generated wording and reviewer decision JSON")
    parser.add_argument("--text-only", action="store_true", help="Skip the separate vision model and its image check")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "journey":
        journey(root, args.reviewed)
        if __package__:
            from .release_numeric import journey as check_numeric
            from .release_scale import run_default_grid
            from .release_vision import journey as check_vision
        else:
            from release_numeric import journey as check_numeric
            from release_scale import run_default_grid
            from release_vision import journey as check_vision
        run_default_grid(root)
        check_numeric(root)
        if not args.text_only:
            check_vision(root)
    elif args.action == "probe":
        probe(root)
    elif args.action == "download":
        download(root)
    else:
        return serve(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
