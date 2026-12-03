"""Edited run settings must have the same meaning in every interface."""

import tempfile
import unittest

from chameleon.core.project import Project
from chameleon.core.schemas import BackendType, Modality


class TestEffectiveProjectSettings(unittest.TestCase):
    def test_editable_config_is_validated_and_applied_on_load(self):
        with tempfile.TemporaryDirectory() as folder:
            project = Project.create("settings", Modality.TEXT, "old-model", BackendType.OPENAI,
                                     base_dir=folder, distortion_levels=[0, 0.5, 1],
                                     distortions_per_question=1)
            project.create_user_config({
                "target_model": {"name": "new-model"},
                "distortion": {"miu_values": [0, 1], "distortions_per_question": 2,
                               "engine": {"model_name": "new-generator"}},
            })
            loaded = Project.load(project.project_dir)
            self.assertEqual(loaded.config.model_name, "new-model")
            self.assertEqual(loaded.config.distortion_config.miu_values, [0, 1])
            self.assertEqual(loaded.config.distortion_config.distortions_per_question, 2)
            self.assertEqual(loaded.config.distortion_config.engine.model_name, "new-generator")
            self.assertEqual(loaded.config.distortion_config.engine.vendor, "mistral")
            project.update_user_config({"distortion": {"miu_values": [0, 2]}})
            with self.assertRaises(ValueError):
                Project.load(project.project_dir)


if __name__ == "__main__":
    unittest.main()
