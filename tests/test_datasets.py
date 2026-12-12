"""Input mistakes must be caught before creating paid benchmark requests."""

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import numpy as np

from chameleon.core.datasets import load_original_files, normalize_original_data, questions_document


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

    def test_mixed_questions_infer_only_empty_options_and_preserve_reference_literals(self):
        source = pd.DataFrame([
            question(question_id="mc", correct_answer="b"),
            {"question_id": "ref", "question": "Name the location.", "correct_answer": "  Paris, France  "},
            {"question_id": "zero", "question": "How many remain?", "answer_options": {}, "correct_answer": 0},
        ])
        result = normalize_original_data(source)
        self.assertEqual(result.question_type.tolist(), ["multiple_choice", "reference_answer", "reference_answer"])
        self.assertEqual(result.correct_answer.tolist(), ["B", "  Paris, France  ", "0"])
        self.assertEqual(result.answer_options.map(json.loads).tolist(), [{"A": "3", "B": "4"}, {}, {}])

    def test_reference_aliases_can_be_used_on_different_rows(self):
        source = pd.DataFrame([
            question(question_id="mc"),
            {"question_id": "ref", "question_text": "Name the capital.", "reference_answer": "Paris"},
        ])
        result = normalize_original_data(source)
        self.assertEqual(result.question.tolist(), ["What is 2 plus 2?", "Name the capital."])
        self.assertEqual(result.correct_answer.tolist(), ["B", "Paris"])
        with self.assertRaisesRegex(ValueError, "ambiguous duplicate columns"):
            normalize_original_data(pd.DataFrame([{"question": "Name it.", "correct_answer": "A", "reference_answer": "B"}]))

    def test_explicit_question_modes_reject_contradictory_or_malformed_input(self):
        invalid = [
            {"question_type": "multiple_choice", "answer_options": {}},
            {"question_type": "multiple_choice", "answer_options": ""},
            {"question_type": "reference_answer", "answer_options": {"A": "3", "B": "4"}},
            {"question_type": "reference_answer", "answer_options": {}, "correct_answer": " "},
            {"question_type": "reference_answer", "answer_options": {}, "correct_answer": ["Paris"]},
            {"question_type": "reference_answer", "answer_options": {}, "correct_answer": np.array(["Paris", "Lyon"])},
            {"question_type": "essay", "answer_options": {}},
            {"answer_options": []},
            {"answer_options": np.array(["A", "B"])},
            {"answer_options": "not a JSON object"},
            {"question": ["What is two plus two?"]},
            {"question": np.array(["What?", "Why?"])},
            {"question_id": ["not", "one", "id"]},
        ]
        for values in invalid:
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "row 2"):
                normalize_original_data(pd.DataFrame([question(**values)]))

    def test_structured_json_round_trip_retains_nested_options_ids_and_media_fields(self):
        source = pd.DataFrame([
            question(question_id="0001", subject="NA"),
            {"question_id": "0002", "question": "What appears?", "question_type": "reference_answer",
             "correct_answer": "  Two cats  ", "answer_options": {}, "asset_path": "images/cats.png",
             "invariants": "Keep both cats visible.", "metadata": {"camera": "front", "frames": [1, 2]}},
        ])
        document = questions_document(source)
        self.assertEqual(document["schema_version"], "chameleon-questions-v1")
        self.assertEqual(document["questions"][0]["answer_options"], {"A": "3", "B": "4"})
        self.assertNotIn("question", document["questions"][0])
        self.assertEqual(document["questions"][1]["correct_answer"], "  Two cats  ")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "questions.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            restored = load_original_files([path])
        self.assertEqual(restored.question_id.tolist(), ["0001", "0002"])
        self.assertEqual(restored.loc[1, "metadata"], {"camera": "front", "frames": [1, 2]})
        self.assertEqual(questions_document(restored), document)

    def test_json_arrays_lines_and_legacy_column_format_load_without_numeric_id_coercion(self):
        rows = [{"question_id": "001", "question_text": "What is the symbol?", "reference_answer": "Na"}]
        variants = {"rows.json": json.dumps(rows), "rows.jsonl": json.dumps(rows[0]) + "\n",
                    "columns.json": pd.DataFrame(rows).to_json()}
        with tempfile.TemporaryDirectory() as folder:
            for name, content in variants.items():
                with self.subTest(name=name):
                    path = Path(folder) / name
                    path.write_text(content, encoding="utf-8")
                    result = load_original_files([path])
                    self.assertEqual(result.question_id.iloc[0], "001")
                    self.assertEqual(result.correct_answer.iloc[0], "Na")
                    self.assertEqual(result.question_type.iloc[0], "reference_answer")

    def test_unknown_json_document_versions_and_nonobject_rows_are_rejected(self):
        cases = [{"schema_version": "future", "questions": [question()]},
                 {"schema_version": "chameleon-questions-v1", "questions": {}}, ["not a question object"]]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.json"
            for value in cases:
                with self.subTest(value=value), self.assertRaises(ValueError):
                    path.write_text(json.dumps(value), encoding="utf-8")
                    load_original_files([path])


if __name__ == "__main__":
    unittest.main()
