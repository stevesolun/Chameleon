"""Batch transport failures must not masquerade as a complete evaluation."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from chameleon.evaluation import batch_processor as module


@pytest.mark.parametrize("complete", [True, False])
def test_automated_batch_run_never_prompts_and_rejects_partial_results(tmp_path, monkeypatch, complete):
    input_data = pd.DataFrame([{
        "question_id": "q1", "distortion_id": "q1_d0_m0.0", "miu": 0.0,
        "distorted_question": "What is two plus two?", "options_json": '{"A":"3","B":"4"}',
        "answer": "B", "target_model_answer": "", "is_correct": None,
    }])
    output_data = input_data.copy()
    if complete:
        output_data["target_model_answer"] = "B"
        output_data["is_correct"] = True
    config = module.EvaluationConfig(tmp_path, "test-model", "fake-key")

    class FakeProcessor:
        def __init__(self, cfg):
            assert cfg is config
            self.config = cfg
            self.final_results_dir = tmp_path / "results"
            self.final_results_dir.mkdir()
            self.reads = 0
            self.cleaned = False

        def detect_tier_and_limits(self):
            return {"batch_api_accessible": True, "max_requests_per_batch": 50000}

        def _load_distorted_data(self):
            self.reads += 1
            return input_data.copy() if self.reads == 1 else output_data.copy()

        def estimate_cost(self, count):
            return {"total": 0.0}

        def create_batches(self):
            return [Path("fake.jsonl")]

        def submit_batches(self, interactive):
            assert interactive is False
            return True

        def monitor(self):
            return True

        def cleanup_batch_files(self):
            self.cleaned = True

    processor = FakeProcessor(config)
    monkeypatch.setattr(module, "BatchProcessor", lambda cfg: processor)
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("Automated evaluation must not prompt"))
    result = module.run_evaluation("example", str(tmp_path), True, config=config)
    assert result["status"] == ("complete" if complete else "error")
    assert processor.cleaned is complete
    assert Path(result["results_file"]).is_file()


def test_expired_batch_is_terminal_not_an_infinite_poll(monkeypatch):
    processor = object.__new__(module.BatchProcessor)
    processor._load_tracking = lambda: [{"batch_id": "fake", "part": 1}]
    processor.client = SimpleNamespace(batches=SimpleNamespace(
        retrieve=lambda _: SimpleNamespace(status="expired", request_counts=None)
    ))
    assert processor.monitor() is True
