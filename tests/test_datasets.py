"""Input mistakes must be caught before creating paid benchmark requests."""

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from chameleon.core.datasets import load_original_files, normalize_original_data


def question(**updates):
    row = {"question": "What is 2 plus 2?", "answer_options": '{"A":"3","B":"4"}',
           "correct_answer": "B"}
    row.update(updates)
    return row


class TestDatasetValidation(unittest.TestCase):
    def test_aliases_are_normalized_per_file_and_ids_are_unique(self):
        with tempfile.TemporaryDirectory() as folder:
            first = Path(folder) / "one.csv"
            second = Path(folder) / "two.csv"
            pd.DataFrame([question()]).to_csv(first, index=False)
            pd.DataFrame([{"text": "Which value equals 2+2?", "choices": '{"A":"3","B":"4"}',
                           "answer": "B"}]).to_csv(second, index=False)
            result = load_original_files([first, second])
            self.assertEqual(result.question_id.nunique(), 2)
            self.assertEqual(result.question.tolist(), ["What is 2 plus 2?", "Which value equals 2+2?"])

    def test_preserves_string_ids_and_literal_na(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.csv"
            pd.DataFrame([question(question_id="0001", subject="NA"), question(question_id="NA")]).to_csv(path, index=False)
            result = load_original_files([path])
            self.assertEqual(result.question_id.tolist(), ["0001", "NA"])
            self.assertEqual(result.subject.iloc[0], "NA")

    def test_generated_ids_do_not_collide_with_provided_ids(self):
        result = normalize_original_data(pd.DataFrame([question(), question(question_id="q_000001")]))
        self.assertEqual(result.question_id.nunique(), 2)

    def test_duplicate_ids_fail_with_row(self):
        with self.assertRaisesRegex(ValueError, "row 3: duplicate question_id"):
            normalize_original_data(pd.DataFrame([question(question_id="same"), question(question_id="same")]))

    def test_invalid_questions_options_and_answers_fail(self):
        for updates in [{"question": " "}, {"answer_options": "not json"},
                        {"answer_options": '{"A":"3"}'}, {"answer_options": '{"A":"","B":"4"}'},
                        {"correct_answer": "C"}, {"correct_answer": ""},
                        {"answer_options": '{"A":"3","I":"4"}'}]:
            with self.subTest(updates=updates), self.assertRaisesRegex(ValueError, "row 2"):
                normalize_original_data(pd.DataFrame([question(**updates)]))

    def test_ambiguous_aliases_fail(self):
        with self.assertRaisesRegex(ValueError, "ambiguous duplicate columns"):
            normalize_original_data(pd.DataFrame([question(question_text="Another question?")]))

    def test_legacy_multiple_answers_stay_supported(self):
        result = normalize_original_data(pd.DataFrame([question(correct_answer="b, a")]))
        self.assertEqual(result.correct_answer.iloc[0], "A, B")
        self.assertEqual(json.loads(result.answer_options.iloc[0]), {"A": "3", "B": "4"})

    def test_blank_input_has_actionable_error(self):
        with self.assertRaisesRegex(ValueError, "No data files"):
            load_original_files([])


if __name__ == "__main__":
    unittest.main()
