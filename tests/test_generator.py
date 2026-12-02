"""Direct generation tests with a fake provider and real project checkpoints."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from chameleon.core.project import Project
from chameleon.core.schemas import BackendType, Modality
from chameleon.distortion.generator import generate_project_variants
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

    def test_local_generation_preserves_baseline_and_only_sends_the_stem(self):
        progress = Mock()
        result, complete = self.generate([REWRITE, SECOND_REWRITE], progress)

        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["incomplete"], 0)
        self.assertEqual([call.args for call in progress.call_args_list], [(1, 2), (2, 2)])
        self.assertEqual(complete.call_count, 2)
        for call in complete.call_args_list:
            messages = call.args[0]
            self.assertEqual(messages[1], {"role": "user", "content": ORIGINAL})
            self.assertNotIn("UNIQUE_OPTION_VALUE", str(messages))
            self.assertNotIn("Four", str(messages))
        data = self.read_checkpoint()
        self.assertEqual(data.question_id.tolist(), ["001", "001", "001"])
        self.assertEqual(data.distorted_question.tolist(), [ORIGINAL, REWRITE, SECOND_REWRITE])
        self.assertEqual(data.semantic_review.tolist(), ["baseline", "unreviewed", "unreviewed"])
        self.assertEqual(data.answer.tolist(), ["B"] * 3)
        self.assertEqual(data.options_json.nunique(), 1)
        self.assertEqual(data.distortion_id.nunique(), 3)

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
