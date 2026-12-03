"""Benchmark integrity, model adapters, and question-cluster scoring tests."""

import json
import math
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from chameleon.benchmark import summarize_results, write_benchmark_report
from chameleon.evaluation.direct import evaluate_dataframe, run_direct_project, validate_benchmark_data, validate_endpoint


def benchmark_rows():
    rows = []
    for qid, question, answer in [("math_1", "What is 2 + 2?", "B"), ("math_2", "What is 2 + 1?", "A")]:
        for miu in [0.0, 0.5, 1.0]:
            rows.append({
                "question_id": qid, "question_text": question,
                "distorted_question": question if miu == 0 else f"At level {miu}, calculate: {question}",
                "miu": miu, "options_json": json.dumps({"A": "3", "B": "4"}),
                "answer": answer, "subject": "Mathematics", "semantic_review": "approved",
            })
    return pd.DataFrame(rows)


def test_callable_never_receives_ground_truth_and_keeps_rows():
    received = []

    def answer(question, options):
        received.append((question, options))
        return "B" if "2 + 2" in question else "A"

    progress = []
    result = evaluate_dataframe(benchmark_rows(), "python-model", answer_fn=answer,
                                progress_callback=lambda done, total: progress.append((done, total)))
    assert result["is_correct"].all()
    assert len(result) == 6
    assert len(received) == 6
    assert progress[-1] == (6, 6)
    assert received[0][1] == {"A": "3", "B": "4"}
    summary = summarize_results(result, bootstrap_samples=100)
    assert summary["chameleon_score"] == pytest.approx(100)
    assert summary["confidence_interval_95"] == pytest.approx([100, 100])


@pytest.mark.parametrize("column,value", [
    ("answer", "A"), ("options_json", '{"A":"5","B":"4"}'), ("question_text", "Different question"),
])
def test_changed_ground_truth_or_options_rejected(column, value):
    df = benchmark_rows()
    df.loc[1, column] = value
    with pytest.raises(ValueError, match="changed"):
        validate_benchmark_data(df)


def test_duplicate_json_option_labels_are_rejected():
    data = benchmark_rows()
    data.loc[0, "options_json"] = '{"A":"one","A":"different","B":"four"}'
    with pytest.raises(ValueError, match="duplicate option"):
        validate_benchmark_data(data)


@pytest.mark.parametrize("case", ["baseline_duplicate", "missing_level", "unchanged_rewrite", "duplicate_rewrite", "infinite", "no_baseline"])
def test_benchmark_pairing_invariants(case):
    df = benchmark_rows()
    if case == "baseline_duplicate":
        df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    elif case == "missing_level":
        df = df.drop(index=1)
    elif case == "unchanged_rewrite":
        df.loc[1, "distorted_question"] = df.loc[1, "question_text"]
    elif case == "duplicate_rewrite":
        df = pd.concat([df, df.iloc[[1]]], ignore_index=True)
    elif case == "infinite":
        df.loc[1, "miu"] = float("inf")
    else:
        df = df[df["miu"].ne(0)]
    with pytest.raises(ValueError):
        validate_benchmark_data(df)


def test_request_failures_are_unscored_and_never_leak_secret():
    def failing(question, options):
        if "level 1.0" in question:
            raise RuntimeError("API key: TOP-SECRET")
        return "B"

    result = evaluate_dataframe(benchmark_rows(), "broken", api_key="TOP-SECRET", answer_fn=failing)
    assert result["is_correct"].isna().sum() == 2
    assert "TOP-SECRET" not in result.to_json()
    summary = summarize_results(result)
    assert summary["chameleon_score"] is None
    assert summary["coverage"] == {"completed": 4, "expected": 6, "fraction": 4 / 6}
    assert summary["status"] == "incomplete"


def test_invalid_format_is_wrong_not_transport_failure():
    result = evaluate_dataframe(benchmark_rows(), "verbose", answer_fn=lambda q, o: "Either A or B")
    assert result["evaluation_status"].eq("invalid_answer").all()
    assert not result["is_correct"].any()
    summary = summarize_results(result)
    assert summary["chameleon_score"] == 0
    assert summary["coverage"]["fraction"] == 1
    assert summary["answer_retention_on_baseline_correct"] is None


def test_unequal_variant_counts_do_not_overweight_question():
    df = benchmark_rows()
    extras = pd.concat([df.iloc[[1]], df.iloc[[2]]], ignore_index=True)
    extras["distorted_question"] += " Please select one answer."
    df = pd.concat([df, extras], ignore_index=True)
    # Q1 correct at every level, Q2 wrong at every level: exactly 50, even
    # though Q1 has five rows and Q2 has three rows.
    result = evaluate_dataframe(df, "model", answer_fn=lambda q, o: "B")
    summary = summarize_results(result, bootstrap_samples=200, seed=9)
    assert summary["chameleon_score"] == pytest.approx(50)
    assert summary["baseline_accuracy"] == 0.5
    assert summary["answer_retention_on_baseline_correct"] == 1
    assert summary["bootstrap"]["unit"].startswith("original question")
    assert summary == summarize_results(result, bootstrap_samples=200, seed=9)


def test_weighted_level_formula():
    df = benchmark_rows().iloc[:3]
    result = evaluate_dataframe(df, "model", answer_fn=lambda q, o: "A" if "level 1.0" in q else "B")
    expected = 100 * (1 + math.exp(1)) / (1 + math.exp(1) + math.exp(2))
    assert summarize_results(result)["chameleon_score"] == pytest.approx(expected)


def test_review_provenance_and_rejected_rewrites():
    df = benchmark_rows().drop(columns="semantic_review")
    result = evaluate_dataframe(df, "model", answer_fn=lambda q, o: "B")
    assert summarize_results(result)["status"] == "complete_unreviewed"
    df["semantic_review"] = "approved"
    df.loc[1, "semantic_review"] = "rejected"
    with pytest.raises(ValueError, match="rejected"):
        evaluate_dataframe(df, "model", answer_fn=lambda q, o: "B")


def test_result_integrity_rejects_impossible_correctness_and_missing_name():
    result = evaluate_dataframe(benchmark_rows(), "model", answer_fn=lambda q, o: "B")
    altered = result.copy()
    altered.loc[0, "evaluation_status"] = "invalid_answer"
    with pytest.raises(ValueError, match="cannot be marked correct"):
        summarize_results(altered)
    altered = result.copy()
    altered.loc[0, "target_model_answer"] = "A"
    with pytest.raises(ValueError, match="disagrees"):
        summarize_results(altered)
    altered = result.copy()
    altered["target_model_name"] = None
    with pytest.raises(ValueError, match="name"):
        summarize_results(altered)


def test_synthetic_report_is_labeled_and_model_markup_escaped(tmp_path):
    data = benchmark_rows()
    data["data_source"] = "synthetic_demo"
    result = evaluate_dataframe(data, "[click](https://example.org)", answer_fn=lambda q, o: "![image](https://example.org/x)")
    assert not summarize_results(result)["synthetic_demo"]
    assert summarize_results(result)["demo_dataset"]
    result["response_source"] = "synthetic_demo"
    paths = write_benchmark_report(result, tmp_path)
    report = paths["report"].read_text()
    assert "SYNTHETIC DEMO" in report
    assert "![image](https://example.org/x)" not in report
    assert json.loads(paths["score"].read_text())["synthetic_demo"]


def test_custom_endpoint_does_not_receive_ambient_key(monkeypatch):
    captured = {}

    class FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            assert "answer" not in kwargs
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="B"))])

        def close(self):
            captured["closed"] = True

    monkeypatch.setenv("OPENAI_API_KEY", "AMBIENT-SECRET")
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeClient))
    result = evaluate_dataframe(benchmark_rows(), "local", base_url="http://localhost:11434/v1")
    assert captured["api_key"] == "not-required"
    assert captured["max_retries"] == 0
    assert captured["closed"]
    assert "AMBIENT-SECRET" not in result.to_json()


@pytest.mark.parametrize("url", ["ftp://example.org", "https://user:secret@example.org/v1", "https://example.org/v1?key=secret", "https://example.org/#secret"])
def test_endpoint_rejects_embedded_credentials(url):
    with pytest.raises(ValueError):
        validate_endpoint(url)


def test_report_roundtrip_preserves_failed_requests_and_pairs(tmp_path):
    def answer(question, options):
        if "level 0.5" in question:
            raise TimeoutError("secret")
        return "B"

    results = evaluate_dataframe(benchmark_rows(), "model", answer_fn=answer)
    paths = write_benchmark_report(results, tmp_path)
    assert set(paths) == {"results", "score", "report", "failures", "final_report", "final_score"}
    summary = json.loads(paths["score"].read_text())
    assert summary["chameleon_score"] is None
    report = paths["report"].read_text()
    assert "Withheld" in report
    assert "Original:" in report
    assert "Reworded:" in report
    assert "secret" not in report
    loaded = pd.read_csv(paths["results"], keep_default_na=False)
    assert summarize_results(loaded)["coverage"]["completed"] == 4
    failures = pd.read_csv(paths["failures"])
    assert "baseline_model_answer" in failures.columns


def test_repeat_project_runs_preserve_previous_outputs_and_string_ids(tmp_path, monkeypatch):
    from chameleon.core.project import Project
    from chameleon.core.schemas import BackendType, Modality

    data = benchmark_rows()
    data["question_id"] = data["question_id"].map({"math_1": "001", "math_2": "002"})
    project = Project.create("repeat", Modality.TEXT, "mock", BackendType.OPENAI, base_dir=tmp_path,
                             distortion_levels=[0, 0.5, 1], distortions_per_question=1)
    originals = data[data["miu"].eq(0)][["question_id", "question_text", "options_json", "answer", "subject"]]
    originals.rename(columns={"question_text": "question", "options_json": "answer_options", "answer": "correct_answer"}).to_csv(
        project.original_data_dir / "questions.csv", index=False,
    )
    source_dir = project.distorted_data_dir
    data.to_csv(source_dir / "distortions_complete.csv", index=False)
    real_evaluate = evaluate_dataframe
    monkeypatch.setattr(
        "chameleon.evaluation.direct.evaluate_dataframe",
        lambda frame, **kwargs: real_evaluate(frame, "mock", answer_fn=lambda q, o: "B"),
    )
    first = run_direct_project(project.project_dir, "mock")
    second = run_direct_project(project.project_dir, "mock")
    assert first["report"] != second["report"]
    assert first["report"].is_file() and second["report"].is_file()
    restored = pd.read_csv(first["results"], dtype={"question_id": str})
    assert set(restored["question_id"]) == {"001", "002"}
