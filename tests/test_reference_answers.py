"""Reference matching is explicit, reproducible, and hidden from inference."""

import base64
import importlib.util
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from chameleon.benchmark import summarize_results, write_benchmark_report
from chameleon.evaluation.direct import evaluate_dataframe, validate_benchmark_data
from chameleon.models.answers import answer_is_correct, parse_answer
from chameleon.models.multimodal import create_multimodal_adapter
from chameleon.models.providers import REFERENCE_SYSTEM_PROMPT, SYSTEM_PROMPT, TargetAdapter


def reference_rows(answer="  Café, two!  "):
    return pd.DataFrame([
        {"question_id": "reference", "question_type": "reference_answer", "question_text": "Give the requested phrase.",
         "distorted_question": question, "options_json": "{}", "answer": answer, "miu": level,
         "semantic_review": "baseline" if level == 0 else "approved"}
        for level, question in ((0, "Give the requested phrase."), (1, "State the requested phrase."))
    ])


class ReferenceAnswerTests(unittest.TestCase):
    def test_normalization_is_canonical_text_equality_not_semantic_grading(self):
        for raw, reference, expected in (
            (" CAFE\u0301,\n TWO! ", "Café, two!", True),
            ("two", "2", False), ("2.0", "2", False),
            ("2²", "22", False), ("−2", "-2", False),
            ("x + y", "x+y", False), ("Paris.", "Paris", False),
            ("100 cm", "1 m", False), ("The answer is Paris", "Paris", False),
        ):
            with self.subTest(raw=raw, reference=reference):
                parsed = parse_answer(raw, {}, "reference_answer", policy="choice")
                self.assertEqual(answer_is_correct(parsed, reference, "reference_answer"), expected)
                self.assertIsNone(parsed.format_compliant)
        empty = parse_answer(" \n ", {}, "reference_answer")
        self.assertFalse(empty.valid)
        self.assertFalse(answer_is_correct(empty, "2", "reference_answer"))

    def test_validation_preserves_literal_reference_and_rejects_mixed_anchors(self):
        data = validate_benchmark_data(reference_rows())
        self.assertEqual(data.answer.tolist(), ["  Café, two!  "] * 2)
        for field, value in (("answer", "changed"), ("question_type", "multiple_choice"),
                             ("options_json", '{"A":"one","B":"two"}')):
            changed = data.copy(); changed.loc[1, field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_benchmark_data(changed)
        legacy = data.drop(columns="question_type")
        with self.assertRaises(ValueError):
            validate_benchmark_data(legacy)  # Empty choices alone do not change an existing run's type.

    def test_reference_evaluation_reports_matching_rule_and_no_label_compliance(self):
        captured = []
        answers = iter([" CAFE\u0301,\n TWO! ", "a different phrase"])
        result = evaluate_dataframe(reference_rows(), "reference-fixture", answer_fn=lambda question, choices: (
            captured.append((question, choices)) or next(answers)))
        self.assertEqual(result.is_correct.tolist(), [True, False])
        self.assertTrue(result.evaluation_status.eq("completed").all())
        self.assertTrue(result.answer_format_valid.isna().all())
        self.assertEqual([item[1] for item in captured], [{}, {}])
        self.assertNotIn("Café", str(captured))
        summary = summarize_results(result, bootstrap_samples=100)
        self.assertEqual(summary["question_types"], {"reference_answer": 1})
        self.assertIsNone(summary["answer_format"]["fraction"])
        self.assertIn("NFC", summary["answer_rules"]["reference_answer"])
        with tempfile.TemporaryDirectory() as directory:
            paths = write_benchmark_report(result, Path(directory))
            report = paths["report"].read_text()
            self.assertIn("No semantic or LLM grading", report)
            self.assertNotIn("Strict label-format compliance:", report)
            failures = pd.read_csv(paths["failures"])
            self.assertEqual(failures.question_type.tolist(), ["reference_answer"])

    def test_empty_reference_is_invalid_but_mixed_mc_policy_remains_unchanged(self):
        mc = pd.DataFrame([
            {"question_id": "choice", "question_text": "Select Paris.", "distorted_question": question,
             "options_json": '{"A":"Paris","B":"London"}', "answer": "A", "miu": level,
             "question_type": "multiple_choice", "semantic_review": "baseline" if level == 0 else "approved"}
            for level, question in ((0, "Select Paris."), (1, "Choose Paris."))
        ])
        answers = iter(["2", "", "A: Paris", "Paris"])
        result = evaluate_dataframe(pd.concat([reference_rows("2"), mc]), "mixed", answer_policy="choice",
                                    answer_fn=lambda question, choices: next(answers))
        self.assertEqual(result.is_correct.tolist(), [True, False, True, True])
        self.assertEqual(result.evaluation_status.tolist(), ["completed", "invalid_answer", "completed", "completed"])
        summary = summarize_results(result, bootstrap_samples=100)
        self.assertEqual(summary["answer_format"]["completed"], 2)
        self.assertEqual(summary["question_types"], {"multiple_choice": 1, "reference_answer": 1})
        self.assertEqual(summary["failure_counts"], {"empty_reference_response": 1})
        altered = result.copy(); altered.loc[0, "is_correct"] = False
        with self.assertRaisesRegex(ValueError, "is_correct disagrees"):
            summarize_results(altered, bootstrap_samples=100)

    def test_native_text_reference_prompt_never_contains_ground_truth(self):
        calls = []
        class Client:
            def __init__(self, **kwargs):
                self.chat = SimpleNamespace(completions=self)
            def create(self, **kwargs):
                calls.append(kwargs)
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="hidden-reference"))])
            def close(self):
                pass
        with patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=Client)}):
            results = evaluate_dataframe(reference_rows("hidden-reference"), "native", api_key="fake-fixture-key")
        self.assertTrue(results.is_correct.all())
        self.assertEqual(len(calls), 2)
        for call in calls:
            self.assertEqual(call["messages"][0]["content"], REFERENCE_SYSTEM_PROMPT)
            self.assertNotIn("hidden-reference", json.dumps(call))
            self.assertNotIn("option labels", json.dumps(call))

    @unittest.skipUnless(importlib.util.find_spec("openai") is not None, "Installed OpenAI SDK contract runs in CI")
    def test_real_sdk_http_reference_request_omits_truth_and_label_instructions(self):
        import httpx
        calls = []
        reference = "Hidden reference, with punctuation!"

        def send(client, request, **kwargs):
            calls.append(request)
            self.assertEqual(str(request.url), "https://api.openai.com/v1/chat/completions")
            body = json.loads(request.content)
            self.assertEqual(body["messages"][0]["content"], REFERENCE_SYSTEM_PROMPT)
            self.assertNotIn(reference, request.content.decode())
            self.assertNotIn("option labels", request.content.decode())
            self.assertNotIn("A:", request.content.decode())
            return httpx.Response(200, request=request, json={
                "id": "reference-contract", "object": "chat.completion", "created": 1, "model": "fixture-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reference}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 6, "total_tokens": 14},
            })

        with patch.object(httpx.Client, "send", send), patch("socket.socket.connect", side_effect=AssertionError("Real network forbidden")):
            result = evaluate_dataframe(reference_rows(reference), "fixture-model", api_key="fake-contract-key")
        self.assertEqual(len(calls), 2)
        self.assertTrue(result.is_correct.all())
        self.assertEqual(result.raw_model_answer.tolist(), [reference, reference])
        self.assertTrue(result.answer_format_valid.isna().all())

    def test_reference_media_and_table_prompts_preserve_asset_and_omit_choices(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "asset.png"
            image.write_bytes(base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/l9sAAAAASUVORK5CYII="))
            table = Path(directory) / "asset.csv"; table.write_text("time,value\n0,2\n1,4\n")
            for modality, asset in (("image", image), ("time_series", table)):
                complete = Mock(return_value="2")
                delegate = TargetAdapter({"provider": "openai", "model": "fixture"}, complete_fn=complete)
                with self.subTest(modality=modality), patch("chameleon.models.multimodal.create_target_adapter", return_value=delegate):
                    with create_multimodal_adapter("fixture", modality=modality) as adapter:
                        self.assertEqual(adapter("How many items?", {}, [asset]), "2")
                messages = complete.call_args.args[0]
                self.assertEqual(messages[0]["content"], REFERENCE_SYSTEM_PROMPT)
                self.assertNotIn("A:", json.dumps(messages))
                if modality == "image":
                    encoded = messages[1]["content"][1]["image_url"]["url"].split(",", 1)[1]
                    self.assertEqual(base64.b64decode(encoded), image.read_bytes())
                else:
                    # Text-mode reads would collapse Windows CRLF into LF.
                    self.assertIn(table.read_bytes().decode("utf-8"), messages[1]["content"])

    def test_multiple_choice_prompt_stays_identical(self):
        complete = Mock(return_value="A")
        TargetAdapter({}, complete_fn=complete)("Question?", {"A": "One", "B": "Two"})
        self.assertEqual(complete.call_args.args[0], [{"role": "system", "content": SYSTEM_PROMPT},
                                                   {"role": "user", "content": "Question?\n\nA: One\nB: Two"}])

    def test_canonical_project_generation_review_and_run_preserve_literal_reference(self):
        from chameleon.kernel import BenchmarkKernel
        from chameleon.core.datasets import load_project_questions
        with tempfile.TemporaryDirectory() as directory:
            kernel = BenchmarkKernel(Path(directory))
            source = pd.DataFrame([{"question_id": "literal", "question": "Return the specified code.",
                                    "question_type": "reference_answer", "answer_options": "{}", "correct_answer": "001, X"}])
            project = kernel.create_project(source, "references", "fixture-model", [0, 1], variants=1,
                                            provider="openai-compatible", base_url="http://localhost:8080/v1")
            self.assertEqual(load_project_questions(project).correct_answer.tolist(), ["001, X"])
            complete = Mock(return_value="State the specified code.")
            adapter = TargetAdapter({}, complete_fn=complete)
            with patch("chameleon.distortion.generator.create_target_adapter", return_value=adapter):
                generated = kernel.generate_variants(project)
            self.assertEqual(generated["status"], "complete")
            self.assertNotIn("001, X", str(complete.call_args_list))
            variants = kernel.load_variants(project)
            self.assertEqual(variants.question_type.tolist(), ["reference_answer"] * 2)
            self.assertEqual(variants.answer.tolist(), ["001, X"] * 2)
            reviewed = kernel.review_variants(project, variants, reviewer="Test reviewer", reason="Same code request")
            calls = []
            paths = kernel.evaluate(project, reviewed, answer_fn=lambda question, choices: calls.append((question, choices)) or "001, x")
            summary = json.loads(paths["score"].read_text())
            self.assertEqual(summary["chameleon_score"], 100)
            self.assertEqual(summary["question_types"], {"reference_answer": 1})
            self.assertEqual(len(calls), 2)
            self.assertEqual([options for _, options in calls], [{}, {}])

    def test_legacy_batch_rejects_references_before_provider_preflight(self):
        from chameleon.evaluation.batch_processor import EvaluationConfig, run_evaluation
        processor = Mock()
        processor._load_distorted_data.return_value = reference_rows("2")
        with tempfile.TemporaryDirectory() as directory, patch("chameleon.evaluation.batch_processor.BatchProcessor", return_value=processor), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "Use direct evaluation"):
                run_evaluation("fixture", directory, True, config=EvaluationConfig(Path(directory), "fixture", "fake-key"))
        processor.detect_tier_and_limits.assert_not_called()
        processor.create_batches.assert_not_called()

    def test_legacy_distortion_rejects_canonical_references_and_saved_checkpoints(self):
        from chameleon.core.datasets import save_project_questions
        from chameleon.distortion.runner import DistortionConfig, DistortionRunner
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = SimpleNamespace(original_data_dir=root / "original_data")
            save_project_questions(project, pd.DataFrame([{
                "question": "Give the requested phrase.", "question_type": "reference_answer",
                "answer_options": "{}", "correct_answer": "001, X",
            }]))
            (project.original_data_dir / "questions.csv").unlink()
            runner = DistortionRunner(DistortionConfig(root, [0, 1], 1, "fixture", "fake-key"))
            with self.assertRaisesRegex(ValueError, "Use BenchmarkKernel.generate_variants"):
                runner._create_preliminary_csv()
            # A legacy checkpoint cannot override the canonical type.
            reference_rows().drop(columns="question_type").to_csv(
                root / "distorted_data" / "distortions_complete.csv", index=False)
            with self.assertRaisesRegex(ValueError, "Use BenchmarkKernel.generate_variants"):
                runner._load_data()
            (project.original_data_dir / "questions.json").unlink()
            project.original_data_dir.rmdir()
            reference_rows().to_csv(root / "distorted_data" / "distortions_complete.csv", index=False)
            with self.assertRaisesRegex(ValueError, "Use BenchmarkKernel.generate_variants"):
                runner._load_data()

    def test_resume_preserves_numeric_and_na_literals_without_repeating_answers(self):
        from chameleon.core.datasets import load_project_questions
        from chameleon.distortion.generator import _new_rows
        from chameleon.kernel import BenchmarkKernel
        from chameleon.runs import RunInterrupted
        literals = ["001", "NA", "1e3"]
        source = pd.DataFrame([
            {"question_id": str(index), "question": f"Return code number {index}.",
             "question_type": "reference_answer", "answer_options": "{}", "correct_answer": answer}
            for index, answer in enumerate(literals, 1)
        ])
        with tempfile.TemporaryDirectory() as directory:
            kernel = BenchmarkKernel(directory)
            project = kernel.create_project(source, "resume-references", "literal-model", [0, 1], variants=1, provider="python")
            data = _new_rows(load_project_questions(project), [0, 1], 1)
            data.loc[data.miu.ne(0), "distorted_question"] = "Please " + data.loc[data.miu.ne(0), "question_text"]
            kernel.save_variants(project, data)
            kernel.review_variants(project, reviewer="Test reviewer", reason="Same code lookup")
            calls = []

            def answer(question, choices):
                calls.append((question, choices))
                return literals[int(question.rstrip(".").rsplit(" ", 1)[1]) - 1]

            def interrupt(event):
                if event["event"] == "row_completed":
                    raise KeyboardInterrupt()

            with self.assertRaises(RunInterrupted) as stopped:
                kernel.evaluate(project, answer_fn=answer, event_callback=interrupt)
            restarted = BenchmarkKernel(directory)
            project = restarted.load_project("resume-references")
            paths = restarted.evaluate(project, answer_fn=answer, resume_run_id=stopped.exception.run_id)
            self.assertEqual(len(calls), 6)
            self.assertTrue(all(choices == {} for _, choices in calls))
            summary = json.loads(paths["score"].read_text())
            self.assertEqual(summary["chameleon_score"], 100)
            self.assertEqual(summary["execution"]["skipped_completed"], 1)
            saved = pd.read_csv(paths["results"], dtype=str, keep_default_na=False)
            self.assertEqual(saved.groupby("question_id").answer.first().tolist(), literals)
            self.assertEqual(saved.groupby("question_id").raw_model_answer.first().tolist(), literals)


if __name__ == "__main__":
    unittest.main()
