"""Settings and review decisions are shared across every caller of the kernel."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from chameleon.core.experiment import normalize_connection, validate_review_bindings, variant_fingerprint
from chameleon.kernel import BenchmarkKernel
from chameleon.modules.text import TextModule


class ExperimentSettingsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.kernel = BenchmarkKernel(self.temporary.name, modules=[TextModule()])
        originals = pd.DataFrame([
            {"question_id": "001", "question": "What is two plus two?", "answer_options": '{"A":"3","B":"4"}', "correct_answer": "B"},
            {"question_id": "002", "question": "What is one plus two?", "answer_options": '{"A":"3","B":"4"}', "correct_answer": "A"},
        ])
        self.project = self.kernel.create_project(originals, "settings", "test-model", [0, 0.5, 1], 1)
        self.rows = pd.DataFrame([
            {"question_id": row.question_id, "question_text": row.question,
             "distorted_question": row.question if mu == 0 else f"At level {mu}, calculate the following: {row.question}",
             "options_json": row.answer_options, "answer": row.correct_answer,
             "miu": mu, "distortion_id": f"{row.question_id}-{mu}", "subject": "Arithmetic"}
            for _, row in originals.iterrows() for mu in (0.0, 0.5, 1.0)
        ])

    def test_configuration_roundtrip_is_the_actual_runtime_grid_and_connections(self):
        updated = self.kernel.configure(
            self.project, levels=[1, 0.2, 0, 0.7], variants=2, seed=17,
            generator={"provider": "anthropic", "model": "generator-id"},
            target={"provider": "openai-compatible", "model": "local-id", "base_url": "http://localhost:1234/v1"},
        )
        settings = self.kernel.get_settings(updated)
        reloaded = self.kernel.load_project("settings")
        self.assertEqual(settings, self.kernel.get_settings(reloaded))
        self.assertEqual(reloaded.config.distortion_config.miu_values, [0, 0.2, 0.7, 1])
        self.assertEqual(reloaded.config.distortion_config.distortions_per_question, 2)
        self.assertEqual(settings["target"]["provider"], "openai-compatible")
        self.assertIsNone(settings["target"]["api_key_env"])
        self.assertEqual(settings["generator"]["api_key_env"], "ANTHROPIC_API_KEY")
        self.assertEqual(settings["seed"], 17)

    def test_design_changes_require_explicit_reset_and_archive_drafts_not_reports(self):
        self.kernel.save_variants(self.project, self.rows)
        draft = self.project.distorted_data_dir / "distortions_complete.csv"
        original_bytes = draft.read_bytes()
        report = self.project.results_dir / "direct" / "previous-run" / "REPORT.md"
        report.parent.mkdir(parents=True)
        report.write_text("Existing evidence")
        config_bytes = (self.project.project_dir / "config.yaml").read_bytes()
        with self.assertRaisesRegex(ValueError, "reset"):
            self.kernel.configure(self.project, levels=[0, 1])
        self.assertEqual(draft.read_bytes(), original_bytes)
        self.assertEqual((self.project.project_dir / "config.yaml").read_bytes(), config_bytes)
        updated = self.kernel.configure(self.project, levels=[0, 1], reset_variants=True)
        self.assertFalse(draft.exists())
        archived = list((self.project.project_dir / "variant_history").glob("*/distortions_complete.csv"))
        self.assertEqual(len(archived), 1)
        self.assertEqual(archived[0].read_bytes(), original_bytes)
        self.assertEqual(report.read_text(), "Existing evidence")
        self.assertEqual(self.kernel.get_settings(updated)["levels"], [0, 1])

    def test_invalid_configuration_leaves_existing_data_and_settings_unchanged(self):
        self.kernel.save_variants(self.project, self.rows)
        before = self.kernel.get_settings(self.project)
        draft = self.project.distorted_data_dir / "distortions_complete.csv"
        data_before = draft.read_bytes()
        with self.assertRaises(ValueError):
            self.kernel.configure(self.project, levels=[0, float("nan"), 1], reset_variants=True)
        self.assertEqual(self.kernel.get_settings(self.project), before)
        self.assertEqual(draft.read_bytes(), data_before)

    def test_imported_csv_cannot_grant_itself_approval(self):
        forged = self.rows.copy()
        forged["semantic_review"] = "approved"
        forged["reviewer"] = "Imported reviewer"
        forged["review_reason"] = "Untrusted imported approval"
        forged["review_fingerprint"] = [variant_fingerprint(row) for _, row in forged.iterrows()]
        saved = self.kernel.save_variants(self.project, forged)
        self.assertTrue(saved.loc[saved.miu.ne(0), "semantic_review"].eq("unreviewed").all())
        self.assertTrue(saved.loc[saved.miu.ne(0), "review_fingerprint"].eq("").all())
        self.assertTrue(saved.loc[saved.miu.eq(0), "semantic_review"].eq("baseline").all())

    def test_partial_question_save_preserves_another_unfinished_draft(self):
        draft = self.rows.copy()
        draft.loc[(draft.question_id == "002") & draft.miu.eq(1), "distorted_question"] = ""
        draft.to_csv(self.project.distorted_data_dir / "distortions_complete.csv", index=False)
        edited = self.rows[self.rows.question_id.eq("001")].copy()
        edited.loc[edited.miu.eq(1), "distorted_question"] = "Which value is the sum of two and two?"
        saved = self.kernel.save_variants(self.project, edited, question_ids=["001"])
        self.assertEqual(len(saved), len(draft))
        unfinished = saved[saved.question_id.eq("002") & saved.miu.eq(1)].iloc[0]
        self.assertEqual(unfinished.distorted_question, "")
        self.assertEqual(self.kernel.load_variants(self.project).question_id.nunique(), 2)

    def test_only_explicit_selection_is_reviewed_and_edited_input_loses_approval(self):
        self.kernel.save_variants(self.project, self.rows)
        reviewed = self.kernel.review_variants(self.project, reviewer="Reviewer", reason="Same arithmetic",
                                               distortion_ids=["001-0.5", "002-0.5"])
        self.assertEqual(int(reviewed.semantic_review.eq("approved").sum()), 2)
        selected = reviewed[reviewed.question_id.eq("001")].copy()
        selected.loc[selected.miu.eq(0.5), "distorted_question"] = "Which answer represents two plus two?"
        saved = self.kernel.save_variants(self.project, selected, question_ids=["001"])
        self.assertEqual(saved.loc[saved.distortion_id.eq("001-0.5"), "semantic_review"].iloc[0], "unreviewed")
        self.assertEqual(saved.loc[saved.distortion_id.eq("002-0.5"), "semantic_review"].iloc[0], "approved")

    def test_review_fingerprint_detects_changed_asset_hash_and_text(self):
        row = self.rows.iloc[1].to_dict()
        row.update({"asset_sha256": "a" * 64, "semantic_review": "approved",
                    "reviewer": "Reviewer", "review_reason": "Count preserved"})
        row["review_fingerprint"] = variant_fingerprint(row)
        frame = pd.DataFrame([row])
        self.assertEqual(validate_review_bindings(frame).semantic_review.iloc[0], "approved")
        for column, value in (("asset_sha256", "b" * 64), ("distorted_question", "Changed wording")):
            changed = frame.copy()
            changed.loc[0, column] = value
            self.assertEqual(validate_review_bindings(changed).semantic_review.iloc[0], "unreviewed")
            with self.assertRaisesRegex(ValueError, "changed input"):
                validate_review_bindings(changed, strict=True)

    def test_settings_never_resolve_or_export_secret_values(self):
        self.project.update_user_config({"target_model": {"api_key": "RAW-KEY-DO-NOT-EXPORT"}})
        with patch.dict(os.environ, {"OPENAI_API_KEY": "ENV-KEY-DO-NOT-EXPORT"}):
            encoded = json.dumps(self.kernel.get_settings(self.project))
        self.assertNotIn("RAW-KEY-DO-NOT-EXPORT", encoded)
        self.assertNotIn("ENV-KEY-DO-NOT-EXPORT", encoded)
        with self.assertRaisesRegex(ValueError, "Keys belong"):
            self.kernel.configure(self.project, target={"api_key": "invalid"})

    def test_changing_destination_does_not_reuse_cloud_or_other_server_credentials(self):
        cloud = {"provider": "openai", "model": "cloud-model", "base_url": None, "api_key_env": "OPENAI_API_KEY"}
        compatible = normalize_connection({"model": "local-model", "base_url": "http://localhost:1234/v1"}, cloud)
        self.assertEqual(compatible["provider"], "openai-compatible")
        self.assertIsNone(compatible["api_key_env"])
        compatible["api_key_env"] = "SERVER_ONE_KEY"
        other = normalize_connection({"base_url": "http://localhost:5678/v1"}, compatible)
        self.assertIsNone(other["api_key_env"])
        explicit = normalize_connection({"base_url": "http://localhost:5678/v1", "api_key_env": "SERVER_TWO_KEY"}, compatible)
        self.assertEqual(explicit["api_key_env"], "SERVER_TWO_KEY")
        unchanged = normalize_connection({"base_url": "http://localhost:1234/v1/"}, compatible)
        self.assertEqual(unchanged["api_key_env"], "SERVER_ONE_KEY")


if __name__ == "__main__":
    unittest.main()
