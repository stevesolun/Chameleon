"""Generated stems must stay distinct and keep answers out of the retry prompt."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from chameleon.distortion.generator import MAX_ATTEMPTS, PARAPHRASE_VERSION, _rewrite
from chameleon.kernel import BenchmarkKernel
from chameleon.models.providers import TargetAdapter


class RewriteQualityTests(unittest.TestCase):
    def test_specific_feedback_for_changed_task_or_repeated_stem(self):
        cases = [
            ("What is 2 plus 2?", "Calculate 2 + 3.", "ChangedArithmetic"),
            ("What is 2 plus 2?", "2 + 7 = ?", "ChangedArithmetic"),
            ("What is 5 minus 2?", "Compute 2 − 5.", "ChangedArithmetic"),
            ("Compute 4/2", "4 * 2?", "ChangedArithmetic"),
            ("What is 2 plus 2?", "Calculate 2 times 2.", "ChangedArithmetic"),
            ("Which result is NOT true?", "Which result is true?", "ChangedNegation"),
            ("Which result is true?", "Which result is never true?", "ChangedNegation"),
            ("Which city is largest?", "Which   city is largest !", "DuplicateWording"),
            ("Quelle est la capitale du Pérou ?", "Quelle est la capitale du Pe\u0301rou?", "DuplicateWording"),
        ]
        for original, bad, reason in cases:
            with self.subTest(candidate=bad):
                complete = Mock(return_value=bad)
                events = []
                result = _rewrite(TargetAdapter({}, complete_fn=complete), original, .5, 1, set(),
                                  attempt_callback=events.append)
                self.assertEqual(result, ("", reason))
                self.assertEqual(complete.call_count, MAX_ATTEMPTS)
                self.assertEqual([event["validation_error"] for event in events if "accepted" in event],
                                 [reason] * MAX_ATTEMPTS)
                self.assertIn(original, complete.call_args.args[0][-1]["content"])

    def test_equivalent_forms_and_unrelated_numeric_facts_stay_for_review(self):
        cases = [
            ("What is 2 times 5?", "5 × 2 = ?"),
            ("What is -3 plus 2?", "Compute 2 + -3."),
            ("Find 0.05 / 2", "Calculate 5e-2 ÷ 2.0"),
            ("What is 2 plus 2?", "What is the sum of two and two?"),
            ("How many grams are in a kilogram?", "Does 1 kilogram contain 1000 grams?"),
            ("How much is x²?", "Calculate x^2."),
            ("מהי בירת צרפת?", "איזו עיר היא בירת צרפת?"),
        ]
        for original, draft in cases:
            with self.subTest(candidate=draft):
                complete = Mock(return_value=draft)
                result = _rewrite(TargetAdapter({}, complete_fn=complete), original, .5, 1, set())
                self.assertEqual(result, (draft, ""))
                self.assertEqual(complete.call_count, 1)

    def test_near_duplicate_slot_retries_and_does_not_change_prior_variant(self):
        old = {"which city is france's capital?"}
        complete = Mock(side_effect=["Which city  is FRANCE'S capital.", "Name the capital of France."])
        result = _rewrite(TargetAdapter({}, complete_fn=complete), "What is France's capital?", 1, 2, old)
        self.assertEqual(result, ("Name the capital of France.", ""))
        self.assertIn("Change actual words", complete.call_args.args[0][-1]["content"])
        self.assertEqual(old, {"which city is france's capital?"})

    def test_answer_and_option_leaks_stay_out_of_retry_even_when_incorrect(self):
        for bad in ("Paris.", "A: Paris", "B) Rome", "The answer is Paris.", "Which city? Paris.",
                    "Which city? Answer: Paris", "Which city? A) Paris B) Rome", "Which city?\nRome\nParis"):
            with self.subTest(candidate=bad):
                good = "Which city is France's capital?"
                complete = Mock(side_effect=[bad, good])
                events = []
                result = _rewrite(TargetAdapter({}, complete_fn=complete), "What is France's capital?", 1, 1, set(),
                                  attempt_callback=events.append, answer_terms={"a", "b", "paris", "rome"})
                self.assertEqual(result, (good, ""))
                self.assertEqual(events[1]["validation_error"], "AnswerOrChoicesInRewrite")
                self.assertEqual(events[1]["raw_response"], bad)
                self.assertNotIn("Paris", str(complete.call_args_list))
                self.assertNotIn("Rome", str(complete.call_args_list))

    def test_solved_expression_is_journaled_without_echoing_solution_to_generator(self):
        good = "Which total results from adding 4 and 5?"
        complete = Mock(side_effect=["4 plus 5 equals 9.", good])
        events = []
        result = _rewrite(TargetAdapter({}, complete_fn=complete), "What is 4 plus 5?", 1, 1, set(),
                          answer_terms={"a", "b", "8", "9"}, attempt_callback=events.append)
        self.assertEqual(result, (good, ""))
        self.assertEqual(events[1]["validation_error"], "AnsweredArithmeticInsteadOfRewrite")
        self.assertEqual(events[1]["raw_response"], "4 plus 5 equals 9.")
        self.assertNotIn("equals 9", str(complete.call_args_list))

    def test_text_and_media_use_local_answer_context_without_auto_approval(self):
        for modality in ("text", "time_series"):
            with self.subTest(modality=modality), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                kernel = BenchmarkKernel(root / "projects")
                row = {"question": "Return the requested code.", "correct_answer": "SECRET_CODE",
                       "question_type": "reference_answer", "answer_options": "{}"}
                if modality == "time_series":
                    asset = root / "samples.csv"
                    asset.write_text("time,value\n0,2\n1,5\n2,3\n", encoding="utf-8")
                    row.update(asset_path=str(asset), invariants="Preserve the label.")
                project = kernel.create_project(pd.DataFrame([row]), "guard", "target", [0, 1],
                    variants=1, provider="openai", modality=modality, experiment={"axis": "question"})
                complete = Mock(side_effect=["SECRET_CODE", "State the requested code."])
                adapter = TargetAdapter({}, complete_fn=complete)
                factory = "chameleon.distortion.generator" if modality == "text" else "chameleon.models.providers"
                with patch(factory + ".create_target_adapter", return_value=adapter):
                    result = kernel.generate_variants(project, model="rewriter", provider="openai")
                self.assertEqual(result["status"], "complete", result)
                self.assertNotIn("SECRET_CODE", str(complete.call_args_list))
                data = kernel.load_variants(project)
                self.assertEqual(data.distorted_question.tolist(), [row["question"], "State the requested code."])
                self.assertEqual(data.semantic_review.tolist(), ["baseline", "unreviewed"])
                directory = Path(result["run_directory"])
                manifest = json.loads((directory / "run.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["configuration"]["prompt_version"], PARAPHRASE_VERSION)
                attempts = [json.loads(line) for line in (directory / "events.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertEqual([item["validation_error"] for item in attempts if "validation_error" in item],
                                 ["AnswerOrChoicesInRewrite", ""])
