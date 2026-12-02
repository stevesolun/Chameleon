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
