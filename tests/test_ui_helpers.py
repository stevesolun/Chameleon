"""Validate single-question and full-project review without a browser or provider."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from chameleon.ui import create_benchmark_project, validate_reviewed_variants


class TestUIReviewHelpers(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        questions = [
            ("001", "Arithmetic", "What is 2 plus 2?", "Which value equals the sum of 2 and 2?"),
            ("002", "Geography", "Which city is Canada's capital?", "Name the capital city of Canada."),
        ]
        options = ['{"A":"3","B":"4"}', '{"A":"Ottawa","B":"Toronto"}']
        answers = ["B", "A"]
        originals = []
        variants = []
        for (question_id, subject, original, rewrite), choices, answer in zip(
            questions, options, answers
        ):
            originals.append({
                "question_id": question_id,
                "subject": subject,
                "question": original,
                "answer_options": choices,
                "correct_answer": answer,
            })
            for level, wording in [(0.0, original), (1.0, rewrite)]:
                variants.append({
                    "question_id": question_id,
                    "question_text": original,
                    "subject": "Unrelated imported category",
                    "distorted_question": wording,
                    "options_json": choices,
                    "answer": answer,
                    "miu": level,
                    "semantic_review": "approved",
                })
        self.project = create_benchmark_project(
            pd.DataFrame(originals), "review", "local-test", Path(scratch.name), [0.0, 1.0], 1
        )
        self.variants = pd.DataFrame(variants)

    def test_review_one_complete_question_while_another_is_pending(self):
        pending = self.variants.question_id.eq("002") & self.variants.miu.eq(1)
        self.variants.loc[pending, "distorted_question"] = ""

        with self.assertRaisesRegex(ValueError, "distorted_question must not be blank"):
            validate_reviewed_variants(self.project, self.variants)

        first_question = self.variants.loc[self.variants.question_id.eq("001")]
        reviewed = validate_reviewed_variants(self.project, first_question, question_ids=["001"])
        self.assertEqual(reviewed.question_id.tolist(), ["001", "001"])
        self.assertEqual(reviewed.semantic_review.tolist(), ["baseline", "approved"])
        self.assertEqual(self.variants.loc[pending, "distorted_question"].tolist(), [""])

    def test_full_review_uses_original_subjects_and_canonical_baseline_statuses(self):
        reviewed = validate_reviewed_variants(self.project, self.variants)

        self.assertEqual(reviewed.subject.tolist(), ["Arithmetic", "Arithmetic", "Geography", "Geography"])
        self.assertEqual(reviewed.semantic_review.tolist(), ["baseline", "approved", "baseline", "approved"])
        self.assertEqual(reviewed.question_id.tolist(), ["001", "001", "002", "002"])


class TestUIConnections(unittest.TestCase):
    def test_new_local_project_reuses_connection_for_generation(self):
        from chameleon.kernel import BenchmarkKernel
        questions = pd.DataFrame([{
            "question_id": "q1", "question": "What is 2 plus 2?",
            "answer_options": '{"A":"3","B":"4"}', "correct_answer": "B",
        }])
        with tempfile.TemporaryDirectory() as directory:
            project = create_benchmark_project(
                questions, "local", "my-local-model", directory, [0.0, 1.0], 1,
                provider="openai-compatible", base_url="http://localhost:1234/v1",
            )
            saved = BenchmarkKernel(directory).load_project("local")
            engine = saved.config.distortion_config.engine
            self.assertEqual(engine.vendor, "openai-compatible")
            self.assertEqual(engine.model_name, "my-local-model")
            self.assertEqual(engine.api_base_url, "http://localhost:1234/v1")
            self.assertIsNone(engine.api_key_env_var)
            self.assertFalse((project.project_dir / ".env").exists())

    def test_connection_check_makes_one_request_and_closes_adapter(self):
        from unittest.mock import patch
        from chameleon.models.providers import TargetAdapter
        from chameleon.ui import check_model_connection
        requests, closed = [], []
        adapter = TargetAdapter({}, complete_fn=lambda messages: requests.append(messages) or "OK",
                                close_fn=lambda: closed.append(True))
        with patch("chameleon.models.providers.create_target_adapter", return_value=adapter) as create:
            self.assertTrue(check_model_connection("local-model", "openai-compatible", "http://localhost:1234/v1"))
        create.assert_called_once_with("local-model", provider="openai-compatible", base_url="http://localhost:1234/v1", api_key=None)
        self.assertEqual(len(requests), 1)
        self.assertEqual(closed, [True])
        self.assertNotIn("correct_answer", str(requests))

    def test_connection_check_rejects_empty_response(self):
        from unittest.mock import patch
        from chameleon.models.providers import TargetAdapter
        from chameleon.ui import check_model_connection
        with patch("chameleon.models.providers.create_target_adapter", return_value=TargetAdapter({}, complete_fn=lambda messages: "")):
            with self.assertRaisesRegex(ValueError, "returned no text"):
                check_model_connection("test-model", "openai")
