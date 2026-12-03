"""Real kernel routing and offline text lifecycle, with no provider calls."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from chameleon.kernel import BenchmarkKernel
from chameleon.modules.text import TextModule


def questions():
    return pd.DataFrame([{
        "question_id": "q1", "subject": "Math", "question": "What is two plus two?",
        "answer_options": '{"A":"3","B":"4"}', "correct_answer": "B",
    }])


def variants(approved=True):
    return pd.DataFrame([
        {"question_id": "q1", "question_text": "What is two plus two?", "distorted_question": text,
         "options_json": '{"A":"3","B":"4"}', "answer": "B", "miu": level,
         "semantic_review": "approved" if approved else "unreviewed"}
        for level, text in [(0, "What is two plus two?"), (1, "Which number is the sum of two and two?")]
    ])


class FakeModule:
    module_id = "external-test"
    title = "External test module"
    description = "A minimal routing probe, not a shipped modality."

    def __init__(self):
        self.calls = []

    def validate_input(self, data):
        self.calls.append(("validate_input", data))
        return "validated"

    def create_project(self, data, **kwargs):
        self.calls.append(("create_project", kwargs))
        return SimpleNamespace(config=SimpleNamespace(modality=self.module_id))

    def validate_variants(self, project, data, question_ids=None):
        self.calls.append(("validate_variants", question_ids))
        return "variants"

    def generate_variants(self, project, **kwargs):
        self.calls.append(("generate_variants", kwargs))
        return {"status": "complete"}

    def evaluate(self, project, **kwargs):
        self.calls.append(("evaluate", kwargs))
        return {"report": "plugin-report"}


class TestKernel(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.kernel = BenchmarkKernel(self.directory.name)

    def project(self, **kwargs):
        return self.kernel.create_project(questions(), "example", "mock-model", [0, 1], 1, **kwargs)

    def test_registry_lists_only_executable_builtin_and_rejects_missing_module(self):
        self.assertEqual([row["id"] for row in self.kernel.list_modules()], ["audio", "image", "sensor", "text", "time_series", "video"])
        for modality in ["image", "audio", "video", "time_series", "sensor"]:
            with self.subTest(modality=modality), self.assertRaises(ValueError):
                self.kernel.validate_input(questions(), modality=modality)
        with self.assertRaisesRegex(NotImplementedError, "No executable module"):
            self.kernel.validate_input(questions(), modality="unregistered")
        with self.assertRaisesRegex(ValueError, "already registered"):
            self.kernel.register_module(TextModule())
        with self.assertRaisesRegex(TypeError, "validate_input"):
            self.kernel.register_module(SimpleNamespace(module_id="broken", title="Broken", description="Missing lifecycle"))

    def test_registered_module_routes_entire_lifecycle(self):
        module = FakeModule()
        self.kernel.register_module(module)
        self.assertIn("external-test", [row["id"] for row in self.kernel.list_modules()])
        self.assertEqual(self.kernel.validate_input("input", "external-test"), "validated")
        project = self.kernel.create_project("input", "example", "m", [0, 1], modality="external-test")
        self.assertEqual(self.kernel.validate_variants(project, "input"), "variants")
        self.assertEqual(self.kernel.generate_variants(project)["status"], "complete")
        self.assertEqual(self.kernel.evaluate(project)["report"], "plugin-report")
        self.assertEqual([call[0] for call in module.calls], [
            "validate_input", "create_project", "validate_variants", "generate_variants", "evaluate"
        ])

    def test_project_preserves_provider_and_source_without_credentials(self):
        project = self.project(provider="anthropic")
        config = project.get_user_config()
        self.assertEqual(config["target_model"]["provider"], "anthropic")
        self.assertEqual(project.config.distortion_config.engine.model_name,
                         config["distortion"]["engine"]["model_name"])
        self.assertFalse((project.project_dir / ".env").exists())
        self.assertEqual(self.kernel.load_project("example").project_dir, project.project_dir)
        with self.assertRaises(ValueError):
            self.kernel.load_project("../example")

    def test_unknown_provider_fails_before_creating_project(self):
        with self.assertRaisesRegex(ValueError, "Unknown provider"):
            self.project(provider="not-a-provider")
        self.assertFalse((self.kernel.projects_dir / "example").exists())

    def test_saved_target_defaults_and_explicit_destination_override(self):
        from chameleon.evaluation.direct import evaluate_dataframe

        project = self.project(provider="openai-compatible", base_url="http://localhost:8000/v1")
        project.update_user_config({"target_model": {"name": "updated-model"}})

        def offline(frame, **kwargs):
            return evaluate_dataframe(frame, kwargs["model"], answer_fn=lambda q, o: "B",
                                      answer_policy=kwargs["answer_policy"])

        with patch("chameleon.evaluation.direct.evaluate_dataframe", side_effect=offline) as evaluator:
            reviewed = self.kernel.review_variants(project, variants(), reviewer="Tester", reason="Same arithmetic question")
            self.kernel.evaluate(project, reviewed)
            self.assertEqual(evaluator.call_args.kwargs["provider"], "openai-compatible")
            self.assertEqual(evaluator.call_args.kwargs["base_url"], "http://localhost:8000/v1")
            self.assertEqual(evaluator.call_args.kwargs["model"], "updated-model")
            self.assertEqual(evaluator.call_args.kwargs["answer_policy"], "choice")
            self.kernel.evaluate(project, reviewed, provider="openai")
            self.assertEqual(evaluator.call_args.kwargs["provider"], "openai")
            self.assertIsNone(evaluator.call_args.kwargs["base_url"])

    def test_review_validation_is_anchored_to_project_ground_truth(self):
        project = self.project()
        accepted = self.kernel.validate_variants(project, variants())
        self.assertEqual(accepted.subject.unique().tolist(), ["Math"])
        with self.assertRaisesRegex(ValueError, "correct answer must remain unchanged"):
            self.kernel.validate_variants(project, variants().assign(answer="A"))
        with self.assertRaisesRegex(ValueError, "answer choices must remain unchanged"):
            self.kernel.validate_variants(project, variants().assign(options_json='{"A":"4","B":"3"}'))

    def test_missing_reviews_block_target_before_any_request(self):
        project = self.project()
        calls = []
        unreviewed = self.kernel.save_variants(project, variants(False))
        with self.assertRaisesRegex(ValueError, "Approve every variant"):
            self.kernel.evaluate(project, unreviewed, answer_fn=lambda *args: calls.append(args))
        self.assertEqual(calls, [])

    def test_missing_trial_assignments_block_target_before_any_request(self):
        project = self.project()
        calls = []
        with self.assertRaisesRegex(ValueError, "trial_index assignments are persisted"):
            self.kernel.evaluate(project, variants(False), answer_fn=lambda *args: calls.append(args))
        self.assertEqual(calls, [])

    def test_callable_end_to_end_writes_independent_reports_and_no_key(self):
        project = self.project()
        seen = []

        def answer(question, choices):
            seen.append((question, choices))
            return "B"

        reviewed = self.kernel.review_variants(project, variants(), reviewer="Tester", reason="Same arithmetic question")
        first = self.kernel.evaluate(project, reviewed, answer_fn=answer, api_key="never-persist-me")
        second = self.kernel.evaluate(project, reviewed, answer_fn=answer)
        self.assertNotEqual(first["report"], second["report"])
        self.assertEqual(len(seen), 4)
        self.assertEqual(json.loads(first["score"].read_text())["chameleon_score"], 100.0)
        for path in first.values():
            self.assertTrue(Path(path).is_file())
            self.assertNotIn("never-persist-me", Path(path).read_text())
        self.assertFalse(any(key in self.kernel.__dict__ for key in ["api_key", "credentials"]))

    def test_mistral_generation_uses_shared_journal_usage_progress_and_resume(self):
        project = self.project()
        responses = iter(["What is two plus two?"] * 3 + ["Adding two to two yields which number?"])
        calls, progress, events = [], [], []

        def completion(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=next(responses)))],
                                   usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3, total_tokens=10))

        with patch.dict(sys.modules, {"litellm": SimpleNamespace(completion=completion)}):
            result = self.kernel.generate_variants(project, model="generator", provider="mistral", api_key="ephemeral-key",
                                                   progress_callback=lambda done, total: progress.append((done, total)),
                                                   event_callback=events.append)
            self.assertEqual(result["status"], "incomplete")
            first = json.loads((Path(result["run_directory"]) / "run.json").read_text())
            self.assertEqual(first["usage_coverage"]["requests"], 3)
            self.assertEqual(first["usage"]["input_tokens"], 21)
            result = self.kernel.generate_variants(project, model="generator", provider="mistral", api_key="ephemeral-key")
            self.assertEqual(result["status"], "complete")
            self.assertEqual(len(calls), 4)
            self.kernel.generate_variants(project, model="generator", provider="mistral", api_key="ephemeral-key")
            self.assertEqual(len(calls), 4)  # The completed CSV slot is not called again.
        self.assertEqual(progress, [(1, 1)])
        self.assertTrue(events)
        self.assertTrue(all(event["kind"] == "generation" for event in events))
        self.assertTrue(all(call["model"] == "mistral/generator" and call["api_key"] == "ephemeral-key" for call in calls))
        for artifact in project.project_dir.rglob("*"):
            if artifact.is_file() and artifact.suffix in (".json", ".jsonl", ".yaml", ".csv"):
                self.assertNotIn("ephemeral-key", artifact.read_text())
        with self.assertRaisesRegex(ValueError, "Custom base URLs"):
            self.kernel.generate_variants(project, provider="mistral", base_url="http://localhost:8000/v1", api_key="x")

    def test_local_generation_routes_through_adapter_and_requires_review(self):
        project = self.project()
        progress = []
        with patch("chameleon.distortion.generator.create_target_adapter") as factory:
            adapter = factory.return_value.__enter__.return_value
            adapter.complete.return_value = "Adding two to two yields which number?"
            outcome = self.kernel.generate_variants(
                project, model="local-generator", provider="openai-compatible",
                base_url="http://localhost:8000/v1", api_key="ephemeral-generator-key",
                progress_callback=lambda done, total: progress.append((done, total)),
            )
            self.assertEqual(factory.call_args.kwargs["api_key"], "ephemeral-generator-key")
            self.assertEqual(adapter.complete.call_count, 1)
        self.assertEqual(outcome["status"], "complete")
        self.assertEqual(progress, [(1, 1)])
        config = project.get_user_config()["distortion"]["engine"]
        self.assertEqual(config["vendor"], "openai-compatible")
        self.assertIsNone(config["api_key_env_var"])
        rows = pd.read_csv(outcome["output_file"], keep_default_na=False)
        self.assertEqual(rows.loc[rows.miu == 1, "semantic_review"].tolist(), ["unreviewed"])
        with self.assertRaisesRegex(ValueError, "Approve every variant"):
            self.kernel.evaluate(project, rows, answer_fn=lambda q, o: "B")
        for path in [project.project_dir / "config.yaml", project.project_dir / "project_config.yaml", Path(outcome["output_file"])]:
            self.assertNotIn("ephemeral-generator-key", path.read_text())
