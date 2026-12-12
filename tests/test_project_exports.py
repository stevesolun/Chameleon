"""Project configuration exports track effective settings without copying secrets."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import yaml

from chameleon.core.project import Project
from chameleon.core.schemas import BackendType, Modality
from chameleon.kernel import BenchmarkKernel


class ProjectConfigurationExports(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.kernel = BenchmarkKernel(self.root / "Projects")
        self.project = self.kernel.create_project(pd.DataFrame([{
            "question": "What is two plus two?", "answer_options": {"A": "3", "B": "4"},
            "correct_answer": "B",
        }]), "portable", "model-one", [0, .5, 1], variants=2, provider="openai")

    def snapshot(self):
        return json.loads((self.project.config_dir / "current.json").read_text())

    def test_new_project_has_portable_current_config_and_empty_credential_template(self):
        self.assertTrue({"config", "original_data", "distorted_data", "results"} <= set(Project.SUBDIRS))
        document = self.snapshot()
        self.assertEqual(document["schema_version"], "chameleon-project-config-v1")
        self.assertEqual(document["configuration_status"], "ready")
        self.assertEqual(document["settings"], self.kernel.get_settings(self.project))
        self.assertEqual(document["authority"], {"project": "project_config.yaml", "settings": "config.yaml", "export": "snapshot_only"})
        self.assertEqual(document["paths"]["original_data"], "original_data/")
        self.assertNotIn(str(self.root), json.dumps(document))
        template = (self.project.config_dir / ".env.example").read_text()
        self.assertIn("OPENAI_API_KEY=\n", template)
        self.assertTrue((self.project.config_dir / "README.md").is_file())
        self.assertFalse((self.project.project_dir / ".env").exists())

    def test_changes_to_mu_n_and_separate_connections_refresh_the_snapshot(self):
        configured = self.kernel.configure(self.project, levels=[0, .25, .75, 1], variants=13,
            target={"provider": "openrouter", "model": "target-two", "api_key_env": "MY_TARGET_KEY"},
            generator={"provider": "gemini", "model": "generator-two", "api_key_env": "MY_GENERATOR_KEY"})
        document = self.snapshot()
        self.assertEqual(document["settings"], self.kernel.get_settings(configured))
        self.assertEqual(document["settings"]["levels"], [0, .25, .75, 1])
        self.assertEqual(document["settings"]["variants"], 13)
        self.assertEqual(document["settings"]["target"]["provider"], "openrouter")
        self.assertEqual(document["settings"]["generator"]["model"], "generator-two")
        self.assertEqual(document["settings"]["generator"]["api_key_env"], "MY_GENERATOR_KEY")
        template = (self.project.config_dir / ".env.example").read_text()
        self.assertIn("MY_TARGET_KEY=\n", template)
        self.assertIn("MY_GENERATOR_KEY=\n", template)
        self.assertNotIn("OPENAI_API_KEY=", template)

    def test_environment_and_manually_managed_legacy_secrets_are_not_exported(self):
        original = self.project.get_user_config()
        original["target_model"]["api_key"] = "legacy-target-secret"
        original["private"] = {"password": "legacy-password", "token": "legacy-token"}
        (self.project.project_dir / "config.yaml").write_text(yaml.safe_dump(original))
        (self.project.project_dir / ".env").write_text("OPENAI_API_KEY=legacy-dotenv-secret\n")
        with patch.dict("os.environ", {"OPENAI_API_KEY": "process-secret", "CHAMELEON_VAULT_PASSPHRASE": "vault-secret"}):
            self.project.export_configuration()
            exported = "\n".join(path.read_text() for path in self.project.config_dir.iterdir() if path.is_file())
        for secret in ("legacy-target-secret", "legacy-password", "legacy-token", "legacy-dotenv-secret", "process-secret", "vault-secret"):
            self.assertNotIn(secret, exported)
        self.assertNotIn("api_key", self.snapshot()["settings"]["target"])
        self.assertEqual((self.project.project_dir / ".env").read_text(), "OPENAI_API_KEY=legacy-dotenv-secret\n")

    def test_root_yaml_remains_authoritative_and_moved_projects_export_relative_paths(self):
        mirror = self.project.config_dir / "current.json"
        edited = self.snapshot()
        edited["settings"]["variants"] = 999
        mirror.write_text(json.dumps(edited))
        loaded = Project.load(self.project.project_dir)
        self.assertEqual(loaded.config.distortion_config.distortions_per_question, 2)
        root_config = loaded.get_user_config()
        root_config["distortion"]["distortions_per_question"] = 7
        (loaded.project_dir / "config.yaml").write_text(yaml.safe_dump(root_config))
        self.assertEqual(loaded.configuration_document()["settings"]["variants"], 7)
        destination = self.root / "relocated"
        shutil.move(str(loaded.project_dir), destination)
        moved = Project.load(destination)
        self.assertEqual(moved.config.distortion_config.distortions_per_question, 7)
        exported = moved.export_configuration()
        self.assertEqual(exported, destination.resolve() / "config" / "current.json")
        self.assertNotIn(str(self.root), exported.read_text())

    def test_failed_snapshot_publication_restores_authoritative_config(self):
        paths = [self.project.project_dir / "config.yaml", self.project.config_dir / "current.json",
                 self.project.config_dir / "README.md", self.project.config_dir / ".env.example"]
        before = {path: path.read_bytes() for path in paths}
        original_replace = Path.replace

        def fail_snapshot(path, target):
            if Path(target) == self.project.config_dir / "current.json":
                raise OSError("fixture publication failure")
            return original_replace(path, target)

        with patch.object(Path, "replace", fail_snapshot), self.assertRaises(OSError):
            self.project.update_user_config({"distortion": {"distortions_per_question": 7}})
        self.assertEqual({path: path.read_bytes() for path in paths}, before)
        self.assertFalse(list(self.project.project_dir.rglob("*.tmp")))

    def test_legacy_plugin_project_can_exist_before_supported_configuration(self):
        legacy = Project.create("plugin", Modality.OTHER, "plugin-model", BackendType.DUMMY, base_dir=self.root)
        document = legacy.configuration_document()
        self.assertEqual(document["configuration_status"], "requires_configuration")
        self.assertIsNone(document["settings"])
        self.assertTrue(legacy.export_configuration().is_file())


if __name__ == "__main__":
    unittest.main()
