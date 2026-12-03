"""Choice recognition never receives ground truth and keeps format observable."""

import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from chameleon.evaluation.direct import evaluate_dataframe, validate_benchmark_data
from chameleon.models.answers import ANSWER_PARSER_VERSION, parse_choice


class AnswerPolicyTests(unittest.TestCase):
    OPTIONS = {"A": "Paris", "B": "Rome", "C": "Berlin"}

    def test_choice_accepts_only_unambiguous_supplied_choices(self):
        cases = [
            ("A", "A", True), (" a ", "A", True), ("(A).", "A", True),
            ("**A**", "A", True), ("A: Paris", "A", False),
            ("a: paris", "A", False), ("A. Paris", "A", False),
            ("A) Paris", "A", False), ("A - Paris", "A", False),
            ("Paris", "A", False), ("  PARIS  ", "A", False),
            ("B: Rome", "B", False), ("Berlin", "C", False),
            ("A: Rome", "", False), ("B: Paris", "", False),
            ("D: Paris", "", False), ("A: Paris or B: Rome", "", False),
            ("A or B", "", False), ("A, B", "", False),
            ("A because it is Paris", "", False), ("The answer is A", "", False),
            ("A: Paris. I am certain.", "", False), ("Paris is correct", "", False),
            ("", "", False),
        ]
        for raw, label, format_valid in cases:
            with self.subTest(raw=raw):
                parsed = parse_choice(raw, self.OPTIONS, "choice")
                self.assertEqual(parsed.label, label)
                self.assertEqual(parsed.format_compliant, format_valid)

    def test_exact_text_must_be_unique_but_explicit_labels_disambiguate(self):
        options = {"A": "Paris", "B": " PARIS ", "C": "Rome"}
        self.assertEqual(parse_choice("Paris", options, "choice").status, "ambiguous_option_text")
        self.assertEqual(parse_choice("B: Paris", options, "choice").label, "B")

    def test_strict_is_the_backward_compatible_default(self):
        self.assertEqual(parse_choice("A", self.OPTIONS).label, "A")
        for raw in ("A: Paris", "Paris", "A: Rome", "A or B"):
            with self.subTest(raw=raw):
                self.assertEqual(parse_choice(raw, self.OPTIONS).label, "")
        with self.assertRaisesRegex(ValueError, "answer_policy"):
            parse_choice("A", self.OPTIONS, "guess")

    def data(self):
        return pd.DataFrame([
            {"question_id": "capital", "question_text": "What is the capital of France?",
             "distorted_question": text, "options_json": json.dumps(self.OPTIONS),
             "answer": "A", "miu": mu, "semantic_review": "unreviewed"}
            for mu, text in [(0, "What is the capital of France?"), (1, "Which city is France's capital?")]
        ])

    def test_content_correctness_and_format_compliance_are_separate(self):
        choice = evaluate_dataframe(self.data(), "fixture", answer_fn=lambda q, o: "A: Paris", answer_policy="choice")
        strict = evaluate_dataframe(self.data(), "fixture", answer_fn=lambda q, o: "A: Paris")
        self.assertTrue(choice.is_correct.all())
        self.assertTrue(choice.evaluation_status.eq("completed").all())
        self.assertFalse(choice.answer_format_valid.any())
        self.assertTrue(choice.raw_model_answer.eq("A: Paris").all())
        self.assertTrue(choice.answer_parser_version.eq(ANSWER_PARSER_VERSION).all())
        self.assertFalse(strict.is_correct.any())
        self.assertTrue(strict.evaluation_status.eq("invalid_answer").all())
        self.assertEqual(choice.attrs["run_metadata"]["answer_policy"], "choice")
        wrong = evaluate_dataframe(self.data(), "fixture", answer_fn=lambda q, o: "B: Rome", answer_policy="choice")
        self.assertFalse(wrong.is_correct.any())
        self.assertTrue(wrong.target_model_answer.eq("B").all())

    def test_request_errors_do_not_count_as_format_failures(self):
        def unavailable(question, options):
            raise ConnectionError("private transport diagnostic")
        result = evaluate_dataframe(self.data(), "fixture", answer_fn=unavailable, answer_policy="choice")
        self.assertTrue(result.answer_format_valid.isna().all())
        self.assertTrue(result.is_correct.isna().all())
        self.assertTrue(result.answer_parse_status.eq("not_evaluated").all())
        self.assertNotIn("private transport diagnostic", result.to_json())

    def test_exact_mu_grid_survives_string_input_and_gets_distinct_fallback_ids(self):
        data = self.data()
        data["miu"] = data.miu.astype(str)
        first, second = "0.1234567890123456", "0.1234567890123457"
        variant = data.iloc[1].copy()
        variant["miu"] = second
        variant["distorted_question"] = "Name the capital city of France."
        data.loc[1, "miu"] = first
        data = pd.concat([data, pd.DataFrame([variant])], ignore_index=True)
        normalized = validate_benchmark_data(data)
        self.assertEqual(normalized.miu.tolist(), [0.0, float(first), float(second)])
        self.assertEqual(normalized.distortion_id.nunique(), 3)

    def test_kernel_new_choice_policy_and_explicit_strict_run_share_raw_responses(self):
        from chameleon.kernel import BenchmarkKernel
        with tempfile.TemporaryDirectory() as directory:
            kernel = BenchmarkKernel(Path(directory) / "projects")
            original = pd.DataFrame([{"question_id": "capital", "question": "What is the capital of France?",
                                      "answer_options": json.dumps(self.OPTIONS), "correct_answer": "A"}])
            project = kernel.create_project(original, "policy", "fixture", [0, 1], variants=1, provider="python")
            self.assertEqual(kernel.get_settings(project)["scoring"]["answer_policy"], "choice")
            kernel.save_variants(project, self.data())
            kernel.review_variants(project, reviewer="Test reviewer", reason="Exact authored capital-city paraphrase")
            kernel.evaluate(project, provider="python", answer_fn=lambda q, o: "A: Paris")
            choice_report = kernel.latest_report(project)
            choice = json.loads((choice_report / "score.json").read_text(encoding="utf-8"))
            self.assertEqual(choice["chameleon_score"], 100)
            project = kernel.configure(project, scoring={"answer_policy": "strict"})
            kernel.evaluate(project, provider="python", answer_fn=lambda q, o: "A: Paris")
            strict_report = kernel.latest_report(project)
            strict = json.loads((strict_report / "score.json").read_text(encoding="utf-8"))
            self.assertEqual(strict["chameleon_score"], 0)
            self.assertNotEqual(choice["experiment_sha256"], strict["experiment_sha256"])
            for report in (choice_report, strict_report):
                rows = pd.read_csv(report / "results.csv")
                self.assertTrue(rows.raw_model_answer.eq("A: Paris").all())
                self.assertFalse(rows.answer_format_valid.any())

    def test_media_evaluation_uses_the_same_choice_policy(self):
        from PIL import Image
        from chameleon.kernel import BenchmarkKernel
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "one.png"
            Image.new("RGB", (16, 16), (100, 120, 140)).save(image)
            kernel = BenchmarkKernel(root / "projects")
            data = pd.DataFrame([{"question_id": "count", "question": "How many images are supplied?",
                                  "answer_options": '{"A":"One","B":"Two"}', "correct_answer": "A",
                                  "asset_path": str(image), "invariants": "One image remains supplied."}])
            project = kernel.create_project(data, "image_policy", "fixture", [0, 1], variants=1, modality="image",
                                            provider="python", experiment={"axis": "media", "transform": "brightness"})
            kernel.generate_variants(project)
            kernel.review_variants(project, reviewer="Test reviewer", reason="Brightness preserves one supplied image")
            kernel.evaluate(project, provider="python", answer_fn=lambda q, o, a: "A: One")
            rows = pd.read_csv(kernel.latest_report(project) / "results.csv")
            self.assertTrue(rows.is_correct.all())
            self.assertTrue(rows.answer_policy.eq("choice").all())
            self.assertFalse(rows.answer_format_valid.any())
            self.assertTrue(rows.answer_parse_status.eq("label_and_exact_option").all())


if __name__ == "__main__":
    unittest.main()
