"""Distortion checkpoint and retry tests with local stand-ins for provider calls."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

from chameleon.distortion.runner import DistortionConfig, DistortionRunner


ORIGINAL = "What is the sum of 2 and 2?"
REWRITE = "Which number is obtained by adding two to two?"
ANOTHER_REWRITE = "If you combine a pair with another pair, what total do you get?"


class TestRunnerResume(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.runner = DistortionRunner(
            DistortionConfig(Path(directory.name), [0.0, 0.4], 1, "fixture-model", "fixture-key")
        )
        self.data_dir = self.runner.config.project_dir / "distorted_data"
        self.checkpoint = self.data_dir / "distortions_complete.csv"

    def fixture(self, question_id="001", rewrites=(REWRITE,)):
        return pd.DataFrame([
            {
                "question_id": question_id,
                "distortion_id": f"{position:03d}",
                "question_text": ORIGINAL,
                "distorted_question": wording,
                "miu": 0.4 if position else 0.0,
                "semantic_review": "approved" if position else "baseline",
                "llm_validated": True,
            }
            for position, wording in enumerate((ORIGINAL, *rewrites))
        ])

    def test_resume_preserves_question_and_distortion_ids(self):
        preliminary = self.data_dir / "preliminary_distortions.csv"
        self.fixture().to_csv(preliminary, index=False)
        loaded = self.runner._load_data()
        self.assertEqual(loaded.question_id.tolist(), ["001", "001"])
        self.assertEqual(loaded.distortion_id.tolist(), ["000", "001"])

        self.fixture(question_id="NA").to_csv(self.checkpoint, index=False)
        resumed = self.runner._load_data()
        self.assertEqual(resumed.question_id.tolist(), ["NA", "NA"])
        self.assertEqual(resumed.distortion_id.tolist(), ["000", "001"])

    def test_batch_uses_only_current_job_and_preserves_double_underscore_id(self):
        question_id = "001__section"
        self.runner._df = self.fixture(question_id, rewrites=("",))
        request_id = f"{question_id}__miu0.4__needed1"
        output = {
            "custom_id": request_id,
            "response": {"body": {"choices": [{"message": {"content": f"1. {REWRITE}"}}]}},
        }
        client = Mock()
        client.files.upload.return_value = SimpleNamespace(id="current-file")
        client.files.download.return_value = io.BytesIO((json.dumps(output) + "\n").encode())
        client.batch.jobs.create.return_value = SimpleNamespace(id="current-job", status="QUEUED")
        client.batch.jobs.get.return_value = SimpleNamespace(status="SUCCESS", output_file="current-output")
        fake_sdk = ModuleType("mistralai")
        fake_sdk.Mistral = Mock(return_value=client)

        with patch.dict("sys.modules", {"mistralai": fake_sdk}):
            self.assertTrue(self.runner._try_batch_api(self.runner._get_pending_by_miu()))

        client.batch.jobs.list.assert_not_called()
        client.batch.jobs.get.assert_called_once_with(job_id="current-job")
        client.files.download.assert_called_once_with(file_id="current-output")
        submitted = json.loads(client.files.upload.call_args.kwargs["file"]["content"])
        self.assertEqual(submitted["custom_id"], request_id)
        saved = self.runner._load_data()
        self.assertEqual(saved.distorted_question.tolist(), [ORIGINAL, REWRITE])
        self.assertEqual(saved.semantic_review.tolist(), ["baseline", "unreviewed"])
        self.assertEqual(saved.llm_validated.tolist(), [True, False])

    def test_parallel_retry_fills_only_pending_and_distinct_wording(self):
        self.runner.config.distortions_per_question = 2
        self.runner._df = self.fixture(rewrites=(REWRITE, "   "))
        questions = self.runner._get_pending_by_miu()[0.4]
        with patch.object(self.runner, "_call_api", return_value=({1: [REWRITE, ANOTHER_REWRITE]}, None)):
            self.assertEqual(self.runner._process_batch(questions, 0.4), (1, 0, 0))

        self.assertEqual(self.runner._df.distorted_question.tolist(), [ORIGINAL, REWRITE, ANOTHER_REWRITE])
        self.assertEqual(self.runner._df.semantic_review.tolist(), ["baseline", "approved", "unreviewed"])
        self.assertEqual(self.runner._df.llm_validated.tolist(), [True, True, False])

    def test_post_validation_gaps_control_status_even_if_initially_complete(self):
        def generate(questions):
            self.runner._fill_missing_variants("001", 0.4, [REWRITE])
            return True

        def clear_during_post_validation():
            self.runner._clear_llm_flagged({0.4: [{"id": "001", "bad_indices": [0]}]})

        for initial_rewrite in [REWRITE, ""]:
            with self.subTest(initial_rewrite=initial_rewrite):
                self.fixture(rewrites=(initial_rewrite,)).to_csv(self.checkpoint, index=False)
                with patch.object(self.runner, "_try_batch_api", side_effect=generate), patch.object(
                    self.runner, "_run_post_validation", side_effect=clear_during_post_validation
                ):
                    result = self.runner.run(display_progress=False)

                self.assertEqual(result["status"], "incomplete")
                self.assertEqual(result["incomplete"], 1)
                self.assertEqual(Path(result["output_file"]), self.checkpoint)
                saved = self.runner._load_data()
                self.assertEqual(saved.distorted_question.tolist(), [ORIGINAL, ""])
                self.assertEqual(saved.semantic_review.tolist(), ["baseline", "unreviewed"])
