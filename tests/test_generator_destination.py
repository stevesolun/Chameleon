"""Generation must preserve only credential references for the same destination."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from chameleon.cli.onboarding import direct_target_settings, generator_target_settings
from chameleon.kernel import BenchmarkKernel
from chameleon.models.providers import TargetAdapter


class CliDestinationTests(unittest.TestCase):
    def connections(self, url):
        yield direct_target_settings, {
            "provider": "openai-compatible", "base_url": url, "api_key_env": "MY_KEY",
        }
        yield generator_target_settings, {
            "vendor": "openai-compatible", "api_base_url": url, "api_key_env_var": "MY_KEY",
        }

    def test_explicit_same_url_keeps_key_but_new_destination_drops_it(self):
        saved = "http://localhost:1234/v1"
        changed = "http://localhost:5678/v1"
        for resolve, config in self.connections(saved + "/"):
            with self.subTest(role=resolve.__name__):
                for override in (None, saved, saved + "/"):
                    self.assertEqual(resolve(config, base_url=override), ("openai-compatible", saved, "MY_KEY"))
                self.assertEqual(resolve(config, base_url=changed), ("openai-compatible", changed, None))
                self.assertEqual(resolve(config, provider="openai"), ("openai", None, "OPENAI_API_KEY"))

    def test_invalid_urls_never_inherit_a_saved_key(self):
        invalid = "http://localhost:1234/v1?key=invalid"
        valid = "http://localhost:1234/v1"
        for resolve, config in self.connections(valid):
            with self.subTest(role=resolve.__name__), self.assertRaises(ValueError):
                resolve(config, base_url=invalid)
        for resolve, config in self.connections(invalid):
            with self.subTest(role=resolve.__name__):
                with self.assertRaises(ValueError):
                    resolve(config)
                self.assertEqual(resolve(config, base_url=valid), ("openai-compatible", valid, None))


class GeneratorDestinationTests(unittest.TestCase):
    def make_project(self, root, modality, axis="question"):
        kernel = BenchmarkKernel(root / "projects")
        row = {"question": "How many sample rows does this table contain?",
               "answer_options": {"A": "3", "B": "4"}, "correct_answer": "A"}
        if modality == "time_series":
            asset = root / "samples.csv"
            asset.write_text("time,value\n0,2\n1,5\n2,3\n", encoding="utf-8")
            row.update(asset_path=str(asset), invariants="Preserve every sample row.")
        project = kernel.create_project(
            pd.DataFrame([row]), "test", "target", [0, 1], variants=1, modality=modality,
            provider="openai-compatible", base_url="http://localhost:1234/v1",
            experiment={"axis": axis},
        )
        return kernel, kernel.configure(project, generator={"api_key_env": "MY_CUSTOM_GENERATOR_KEY"})

    def exercise(self, modality, *, provider, base_url, expected_env):
        with tempfile.TemporaryDirectory() as directory:
            kernel, project = self.make_project(Path(directory), modality)
            env_name = "MY_CUSTOM_GENERATOR_KEY"
            secret = "fixture-private-generator-value"
            adapter = TargetAdapter({}, complete_fn=lambda messages: "What is the number of sample rows in this table?")
            factory = ("chameleon.distortion.generator" if modality == "text" else "chameleon.models.providers")
            with patch(factory + ".create_target_adapter", return_value=adapter) as create:
                result = kernel.generate_variants(
                    project, model="rewriter", provider=provider, base_url=base_url, api_key=secret,
                )
            self.assertEqual(result["status"], "complete", result)
            self.assertEqual(create.call_args.kwargs["api_key"], secret)
            loaded = kernel.load_project("test")
            generator = kernel.get_settings(loaded)["generator"]
            self.assertEqual(generator["api_key_env"], expected_env)
            self.assertEqual(generator["model"], "rewriter")
            self.assertEqual(generator["base_url"], base_url.rstrip("/") if base_url else None)
            self.assertEqual(loaded.config.distortion_config.engine.api_key_env_var, expected_env)
            snapshot = json.loads((loaded.config_dir / "current.json").read_text(encoding="utf-8"))
            self.assertEqual(snapshot["settings"]["generator"], generator)
            template = (loaded.config_dir / ".env.example").read_text(encoding="utf-8")
            self.assertEqual(env_name + "=" in template, expected_env == env_name)
            if expected_env:
                self.assertIn(expected_env + "=\n", template)
            run = json.loads((Path(result["run_directory"]) / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(run["configuration"]["api_key_env"], expected_env)
            for path in loaded.project_dir.rglob("*"):
                if path.is_file():
                    self.assertNotIn(secret.encode(), path.read_bytes(), str(path))

    def test_same_destination_keeps_custom_env_even_when_model_changes(self):
        for modality in ("text", "time_series"):
            with self.subTest(modality=modality):
                self.exercise(modality, provider="local", base_url="http://localhost:1234/v1/",
                              expected_env="MY_CUSTOM_GENERATOR_KEY")

    def test_changing_server_or_provider_resets_custom_env(self):
        for modality in ("text", "time_series"):
            with self.subTest(modality=modality, destination="different server"):
                self.exercise(modality, provider="openai-compatible", base_url="http://localhost:5678/v1",
                              expected_env=None)
            with self.subTest(modality=modality, destination="different provider"):
                self.exercise(modality, provider="anthropic", base_url=None, expected_env="ANTHROPIC_API_KEY")

    def test_local_transform_never_logs_unused_connection_or_changes_generator(self):
        with tempfile.TemporaryDirectory() as directory:
            kernel, project = self.make_project(Path(directory), "time_series", axis="media")
            before = kernel.get_settings(project)["generator"]
            with patch("chameleon.models.providers.create_target_adapter") as create:
                result = kernel.generate_variants(project, base_url="http://localhost:1234/v1?key=unused-secret")
            create.assert_not_called()
            self.assertEqual(result["status"], "complete")
            self.assertEqual(kernel.get_settings(kernel.load_project("test"))["generator"], before)
            run = json.loads((Path(result["run_directory"]) / "run.json").read_text(encoding="utf-8"))
            self.assertIsNone(run["configuration"]["base_url"])
            self.assertIsNone(run["configuration"]["api_key_env"])
