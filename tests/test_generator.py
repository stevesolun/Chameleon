"""Direct generation tests with a fake provider and real project checkpoints."""

import tempfile
import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from chameleon.core.project import Project
from chameleon.core.schemas import BackendType, Modality
from chameleon.distortion.generator import _solved_arithmetic, _rewrite, generate_project_variants
from chameleon.distortion.runner import DistortionRunner
from chameleon.models.providers import TargetAdapter


ORIGINAL = "What is the sum of 2 and 2?"
REWRITE = "Which number is obtained by adding two to two?"
SECOND_REWRITE = "What total do two groups of two make?"
OPTIONS = '{"A":"UNIQUE_OPTION_VALUE","B":"Four"}'


class TestDirectGenerator(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.project = Project.create(
            "fixture", Modality.TEXT, "test", BackendType.OPENAI,
            base_dir=Path(directory.name), distortion_levels=[0.0, 0.4],
            distortions_per_question=2,
        )
        pd.DataFrame([{
            "question_id": "001", "question": ORIGINAL, "answer_options": OPTIONS,
            "correct_answer": "B", "subject": "Arithmetic",
        }]).to_csv(self.project.original_data_dir / "questions.csv", index=False)
        self.checkpoint = self.project.distorted_data_dir / "distortions_complete.csv"

    def read_checkpoint(self):
        return pd.read_csv(self.checkpoint, dtype=str, keep_default_na=False)

    def generate(self, responses, progress_callback=None):
        complete = Mock(side_effect=responses)
        close = Mock()
        adapter = TargetAdapter({}, complete_fn=complete, close_fn=close)
        with patch("chameleon.distortion.generator.create_target_adapter", return_value=adapter) as setup:
            result = generate_project_variants(
                self.project, "local-model", "openai-compatible", base_url="http://localhost:8000/v1",
                progress_callback=progress_callback,
            )
        setup.assert_called_once_with(
            model="local-model", provider="openai-compatible", base_url="http://localhost:8000/v1", api_key=None,
        )
        close.assert_called_once()
        return result, complete

    def test_local_generation_preserves_baseline_and_never_sends_choices_or_key(self):
        progress = Mock()
        result, complete = self.generate([REWRITE, SECOND_REWRITE], progress)

        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["incomplete"], 0)
        self.assertEqual([call.args for call in progress.call_args_list], [(1, 2), (2, 2)])
        self.assertEqual(complete.call_count, 2)
        for call in complete.call_args_list:
            messages = call.args[0]
            self.assertEqual(messages[-1]["role"], "user")
            self.assertIn(ORIGINAL, messages[-1]["content"])
            self.assertIn("Do not answer or solve it", messages[-1]["content"])
            self.assertNotIn("UNIQUE_OPTION_VALUE", str(messages))
            self.assertNotIn("Four", str(messages))
        data = self.read_checkpoint()
        self.assertEqual(data.question_id.tolist(), ["001", "001", "001"])
        self.assertEqual(data.distorted_question.tolist(), [ORIGINAL, REWRITE, SECOND_REWRITE])
        self.assertEqual(data.semantic_review.tolist(), ["baseline", "unreviewed", "unreviewed"])
        self.assertEqual(data.answer.tolist(), ["B"] * 3)
        self.assertEqual(data.options_json.nunique(), 1)
        self.assertEqual(data.distortion_id.nunique(), 3)
        self.assertEqual(data.trial_index.tolist(), ["0", "1", "2"])

    def test_retry_is_bounded_and_resume_preserves_approved_rows(self):
        result, complete = self.generate([
            REWRITE, REWRITE, f"{SECOND_REWRITE}\nA: safe option", RuntimeError("PRIVATE_PROVIDER_TEXT"),
        ])
        self.assertEqual(complete.call_count, 4)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["errors"], {"RuntimeError": 1})
        self.assertNotIn("PRIVATE_PROVIDER_TEXT", self.checkpoint.read_text(encoding="utf-8"))
        existing = self.read_checkpoint()
        self.assertEqual(existing.distorted_question.tolist(), [ORIGINAL, REWRITE, ""])
        existing.loc[1, "semantic_review"] = "approved"
        existing.to_csv(self.checkpoint, index=False)

        result, complete = self.generate([SECOND_REWRITE])
        self.assertEqual(result["status"], "complete")
        self.assertEqual(complete.call_count, 1)
        resumed = self.read_checkpoint()
        self.assertEqual(resumed.distorted_question.tolist(), [ORIGINAL, REWRITE, SECOND_REWRITE])
        self.assertEqual(resumed.semantic_review.tolist(), ["baseline", "approved", "unreviewed"])
        self.assertEqual(resumed.generation_error.tolist(), ["", "", ""])

    def test_mismatched_checkpoint_fails_before_creating_provider(self):
        self.generate([REWRITE, SECOND_REWRITE])
        data = self.read_checkpoint()
        data.loc[1, "answer"] = "A"
        data.to_csv(self.checkpoint, index=False)
        modified = self.checkpoint.read_bytes()
        with patch("chameleon.distortion.generator.create_target_adapter") as setup:
            with self.assertRaisesRegex(ValueError, "answer key has changed"):
                generate_project_variants(self.project, "test", "openai")
        setup.assert_not_called()
        self.assertEqual(self.checkpoint.read_bytes(), modified)

    def test_checkpoint_edit_during_generation_is_preserved(self):
        def edit_existing_variants(messages):
            data = self.read_checkpoint()
            data.loc[1, "distorted_question"] = SECOND_REWRITE
            data.loc[1, "semantic_review"] = "approved"
            data.to_csv(self.checkpoint, index=False)
            return REWRITE

        adapter = TargetAdapter({}, complete_fn=edit_existing_variants)
        with patch("chameleon.distortion.generator.create_target_adapter", return_value=adapter):
            with self.assertRaisesRegex(ValueError, "changed during generation"):
                generate_project_variants(self.project, "test", "openai")

        saved = self.read_checkpoint()
        self.assertEqual(saved.distorted_question.tolist(), [ORIGINAL, SECOND_REWRITE, ""])
        self.assertEqual(saved.semantic_review.tolist(), ["baseline", "approved", "unreviewed"])

    def test_legacy_runner_refuses_non_mistral_config_before_loading_credentials(self):
        self.project.create_user_config({"distortion": {"engine": {"vendor": "anthropic"}}})
        with patch("chameleon.distortion.runner.load_dotenv") as load_credentials:
            with self.assertRaisesRegex(ValueError, "DistortionRunner uses Mistral"):
                DistortionRunner.from_project(self.project.project_dir.name, str(self.project.project_dir.parent))
        load_credentials.assert_not_called()

    def test_small_model_answer_substitutions_are_retried_with_feedback(self):
        complete = Mock(side_effect=["What is 4?", "2 + 2 = 4", "What is the sum of 2 and 2?"])
        adapter = TargetAdapter({}, complete_fn=complete)
        rewrite, error = _rewrite(adapter, "What is 2 plus 2?", 0.5, 1, set())
        self.assertEqual(rewrite, "What is the sum of 2 and 2?")
        self.assertEqual(error, "")
        self.assertEqual(complete.call_count, 3)
        self.assertIn("What is 4?", str(complete.call_args_list[1].args[0]))
        self.assertIn("Do not answer the question", complete.call_args_list[1].args[0][-1]["content"])

    def test_arithmetic_guard_is_narrow_and_does_not_claim_general_equivalence(self):
        for rewrite in ("What is 4?", "2 + 2 = 4"):
            self.assertTrue(_solved_arithmetic("What is 2 plus 2?", rewrite))
        for original, rewrite in (
            ("What is 2 plus 2?", "Calculate 2 + 2."),
            ("What is 2 plus 2?", "2 + 2 = ?"),
            ("What is 2 plus 2?", "Find the sum of two and two."),
            ("What is two plus two?", "Calculate 2 + 2."),
            ("What is 0.5 plus 0.5?", "Calculate one half plus one half."),
            ("What is 1/2 plus 1/2?", "Calculate 0.5 + 0.5."),
            ("What is 2e0 plus 2.0?", "Calculate 2 + 2."),
            ("How many grams are in 1 kilogram?", "Does 1 kilogram contain 1000 grams?"),
        ):
            with self.subTest(original=original, rewrite=rewrite):
                self.assertFalse(_solved_arithmetic(original, rewrite))

    def test_retry_feedback_never_contains_provider_exception_message(self):
        complete = Mock(side_effect=[RuntimeError("PRIVATE_PROVIDER_TEXT"), REWRITE])
        result = _rewrite(TargetAdapter({}, complete_fn=complete), ORIGINAL, 1.0, 1, set())
        self.assertEqual(result, (REWRITE, ""))
        self.assertNotIn("PRIVATE_PROVIDER_TEXT", str(complete.call_args_list))

    def test_regenerated_cleared_draft_records_actual_generator_origin(self):
        self.generate([REWRITE, SECOND_REWRITE])
        draft = self.read_checkpoint()
        draft.loc[1, "distorted_question"] = ""
        draft.loc[1, "question_origin"] = "edited_input"
        draft.loc[1, "generator_model"] = ""
        draft.loc[1, "generator_provider"] = ""
        draft.to_csv(self.checkpoint, index=False)
        result, complete = self.generate([REWRITE])
        self.assertEqual(result["status"], "complete")
        self.assertEqual(complete.call_count, 1)
        regenerated = self.read_checkpoint()
        self.assertEqual(regenerated.loc[1, "question_origin"], "generated")
        self.assertEqual(regenerated.loc[1, "generator_model"], "local-model")
        self.assertEqual(regenerated.loc[1, "semantic_review"], "unreviewed")

    def test_trial_indices_survive_resume_and_legacy_checkpoints_upgrade(self):
        self.generate([REWRITE, SECOND_REWRITE])
        old = self.read_checkpoint().drop(columns="trial_index")
        old.loc[2, "distorted_question"] = ""
        old.to_csv(self.checkpoint, index=False)
        self.generate([SECOND_REWRITE])
        self.assertEqual(self.read_checkpoint().trial_index.tolist(), ["0", "1", "2"])

    def test_interrupt_after_a_slot_preserves_it_and_resume_only_requests_missing_slot(self):
        def stop_after_first(done, total):
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.generate([REWRITE], stop_after_first)
        checkpoint = self.read_checkpoint()
        self.assertEqual(checkpoint.distorted_question.tolist(), [ORIGINAL, REWRITE, ""])
        manifests = list((self.project.results_dir / "generation").glob("*/run.json"))
        self.assertEqual(len(manifests), 1)
        self.assertEqual(json.loads(manifests[0].read_text())["status"], "interrupted")
        result, complete = self.generate([SECOND_REWRITE])
        self.assertEqual(complete.call_count, 1)
        self.assertEqual(result["status"], "complete")
        manifest = json.loads((Path(result["run_directory"]) / "run.json").read_text())
        self.assertTrue(manifest["configuration"]["resumed_from_checkpoint"])
        self.assertEqual(manifest["configuration"]["skipped_completed_variants"], 1)

    def test_attempt_logs_preserve_rejected_output_usage_and_safe_error_class(self):
        events = []
        complete = Mock(side_effect=[ORIGINAL, REWRITE, SECOND_REWRITE])
        usage = {"usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
                 "usage_source": "provider_response", "cost": {"amount": .001, "currency": "USD", "source": "provider"}}
        adapter = TargetAdapter({}, complete_fn=complete, telemetry_fn=lambda: usage)
        with patch("chameleon.distortion.generator.create_target_adapter", return_value=adapter):
            result = generate_project_variants(self.project, "local", "openai-compatible", base_url="http://localhost:8000/v1",
                                               event_callback=events.append)
        saved = [json.loads(line) for line in (Path(result["run_directory"]) / "events.jsonl").read_text().splitlines()]
        attempts = [event for event in saved if event["event"] == "generation_attempt_completed"]
        self.assertEqual(len(attempts), 3)
        self.assertEqual([event["accepted"] for event in attempts], [False, True, True])
        self.assertEqual(attempts[0]["raw_response"], ORIGINAL)
        self.assertEqual(sum(event["telemetry"]["usage"]["input_tokens"] for event in attempts), 30)
        self.assertTrue(all(event["kind"] == "generation" for event in events))
        self.assertEqual(len([event for event in saved if event["event"] == "row_completed"]), 2)
        manifest = json.loads((Path(result["run_directory"]) / "run.json").read_text())
        self.assertEqual(manifest["usage_coverage"]["requests"], 3)
        self.assertEqual(manifest["usage"]["input_tokens"], 30)
        self.assertAlmostEqual(manifest["cost"]["reported_usd"], .003)
        self.assertEqual(manifest["completed"], 2)
        self.assertEqual(manifest["correct"], 0)
        self.assertEqual(manifest["incorrect"], 0)

    def test_generation_estimate_is_saved_and_uses_reported_tokens(self):
        from chameleon.models.pricing import estimate_project
        quote = estimate_project(self.project, manual_rates={"generator": {
            "input_per_million": 2, "output_per_million": 5,
        }}, connection_overrides={"generator": {
            "provider": "openai-compatible", "model": "local", "base_url": "http://localhost:8000/v1",
        }})
        adapter = TargetAdapter({}, complete_fn=Mock(side_effect=[REWRITE, SECOND_REWRITE]), telemetry_fn=lambda: {
            "usage": {"input_tokens": 10, "output_tokens": 2}, "usage_source": "provider_response",
        })
        with patch("chameleon.distortion.generator.create_target_adapter", return_value=adapter), \
                patch("chameleon.models.pricing.estimate_project", return_value=quote):
            result = generate_project_variants(self.project, "local", "openai-compatible", base_url="http://localhost:8000/v1")
        directory = Path(result["run_directory"])
        self.assertEqual(json.loads((directory / "estimate.json").read_text()), quote)
        manifest = json.loads((directory / "run.json").read_text())
        self.assertAlmostEqual(manifest["cost"]["estimated_usd"], .00006)
        self.assertIsNone(manifest["cost"]["reported_usd"])
