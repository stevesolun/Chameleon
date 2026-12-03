"""Shared μ/N planning, persisted random grids and scoring migration contracts."""

import math
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from chameleon.core.design import (
    DEFAULT_SCORING, LEGACY_SCORING, benchmark_plan, ensure_trial_indices,
    mu_generation_config, normalize_scoring, parse_mu_levels,
)
from chameleon.core.experiment import validate_design, variant_fingerprint
from chameleon.core.project import Project
from chameleon.core.schemas import BackendType, DistortionConfig, Modality
from chameleon.kernel import BenchmarkKernel


class DesignSettingsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.kernel = BenchmarkKernel(self.temporary.name)
        self.originals = pd.DataFrame([{
            "question_id": "001", "question": "What is 2 plus 2?",
            "answer_options": '{"A":"4","B":"5"}', "correct_answer": "A",
        }])

    def rows(self, levels, variants=1):
        return pd.DataFrame([{
            "question_id": "001", "question_text": "What is 2 plus 2?",
            "distorted_question": "What is 2 plus 2?" if mu == 0 else f"Calculate 2 plus 2, please{'!' * slot}.",
            "options_json": '{"A":"4","B":"5"}', "answer": "A", "miu": mu,
            "distortion_id": f"001-{repr(mu)}-{slot}",
        } for mu in levels for slot in range(variants if mu else 1)])

    def test_defaults_mean_ten_nonzero_levels_ten_variants_and_one_baseline(self):
        project = self.kernel.create_project(self.originals, "defaults", "model")
        settings = self.kernel.get_settings(project)
        self.assertEqual(settings["levels"], [index / 10 for index in range(11)])
        self.assertEqual(settings["variants"], 10)
        self.assertEqual(settings["scoring"], DEFAULT_SCORING)
        self.assertEqual(benchmark_plan(100, settings["levels"], settings["variants"]), {
            "question_count": 100, "nonzero_mu_count": 10, "variants_per_mu": 10,
            "baseline_requests": 100, "distorted_requests": 10000, "target_requests": 10100,
        })

    def test_lower_level_project_creation_also_adds_baseline_and_rejects_empty_grid(self):
        project = Project.create("lower", Modality.TEXT, "model", BackendType.OPENAI,
                                 base_dir=self.kernel.projects_dir, distortion_levels=[.25, .75])
        self.assertEqual(project.config.distortion_config.miu_values, [0, .25, .75])
        self.assertEqual(project.config.distortion_config.distortions_per_question, 10)
        with self.assertRaises(ValueError):
            Project.create("empty", Modality.TEXT, "model", BackendType.OPENAI,
                           base_dir=self.kernel.projects_dir, distortion_levels=[])
        self.assertFalse((self.kernel.projects_dir / "empty").exists())

    def test_final_creation_metadata_failure_removes_only_the_new_builtin_project(self):
        with patch.object(Project, "update_user_config", side_effect=OSError("fixture settings write failed")):
            with self.assertRaisesRegex(OSError, "settings write failed"):
                self.kernel.create_project(self.originals, "failed-create", "model")
        self.assertFalse((self.kernel.projects_dir / "failed-create").exists())
        # The name remains available; a retry creates the intended new defaults.
        project = self.kernel.create_project(self.originals, "failed-create", "model")
        self.assertEqual(self.kernel.get_settings(project)["scoring"], DEFAULT_SCORING)
        original = (project.project_dir / "config.yaml").read_bytes()
        with self.assertRaises(FileExistsError):
            self.kernel.create_project(self.originals, "failed-create", "model")
        self.assertEqual((project.project_dir / "config.yaml").read_bytes(), original)

    def test_metadata_failure_does_not_remove_plugin_owned_storage(self):
        plugin_storage = self.kernel.projects_dir / "plugin-storage"
        plugin_storage.mkdir()
        sentinel = plugin_storage / "existing.txt"
        sentinel.write_text("Plugin-owned content", encoding="utf-8")

        class Plugin:
            module_id = "external"
            title = "External module"
            description = "Owns its own storage"

            def validate_input(self, data):
                return data

            def create_project(self, *args, **kwargs):
                def fail(updates):
                    raise OSError("plugin settings failed")
                return SimpleNamespace(project_dir=plugin_storage, update_user_config=fail)

            def validate_variants(self, *args, **kwargs):
                pass

            def generate_variants(self, *args, **kwargs):
                pass

            def evaluate(self, *args, **kwargs):
                pass

        self.kernel.register_module(Plugin())
        with self.assertRaisesRegex(OSError, "plugin settings failed"):
            self.kernel.create_project(self.originals, "external-project", "model", modality="external")
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "Plugin-owned content")

    def test_ranges_use_decimal_steps_and_always_add_baseline(self):
        self.assertEqual(parse_mu_levels("0.025-0.035:0.005"), [0, .025, .03, .035])
        self.assertEqual(parse_mu_levels("0.025-0.034:0.005"), [0, .025, .03])
        self.assertEqual(parse_mu_levels("0.5-1:2"), [0, .5])
        self.assertEqual(parse_mu_levels(".5, .125, .5"), [0, .125, .5])
        self.assertEqual(len(parse_mu_levels("0.0005-1:0.0005")), 2001)

    def test_mixed_scalar_and_range_syntax_remains_compatible(self):
        self.assertEqual(parse_mu_levels("0,0.1-0.3:0.1,0.75,1"), [0, .1, .2, .3, .75, 1])
        self.assertEqual(parse_mu_levels("0-0:1,0.025-0.035:0.005,.75"), [0, .025, .03, .035, .75])
        self.assertEqual(parse_mu_levels("0,.1,1e-1-3e-1:1e-1,1"), [0, .1, .2, .3, 1])
        with self.assertRaises(ValueError):
            parse_mu_levels("0,.1-1:0.1,")

    def test_random_count_means_nonzero_unique_levels_and_seed_is_reproducible(self):
        first = parse_mu_levels("random:1000", seed=729)
        self.assertEqual(len(first), 1001)
        self.assertEqual(len(set(first)), 1001)
        self.assertEqual(first[0], 0)
        self.assertTrue(all(0 < value <= 1 for value in first[1:]))
        self.assertEqual(first, parse_mu_levels("random:1000", seed=729))
        self.assertNotEqual(first, parse_mu_levels("random:1000", seed=730))

    def test_large_N_and_grid_counts_do_not_allocate_variants(self):
        levels = parse_mu_levels("random:1000", seed=3)
        self.assertEqual(validate_design(levels, 1001)[1], 1001)
        self.assertEqual(DistortionConfig(miu_values=levels, distortions_per_question=1001).distortions_per_question, 1001)
        project = self.kernel.create_project(self.originals, "large", "model", levels, 1001)
        self.assertEqual(self.kernel.get_settings(project)["variants"], 1001)
        self.assertEqual(benchmark_plan(100, levels, 1001)["target_requests"], 100100100)
        self.assertFalse((project.distorted_data_dir / "distortions_complete.csv").exists())

    def test_invalid_or_unrepresentable_designs_fail_before_allocation(self):
        for value in ("0-1:1e-20", "0-1:0", "0.5-0.1:0.1", "random:0", "random:-1", "random:1.5",
                      "random:9007199254740993", [True, 1], [float("nan")], [1.1], "0", "0,,1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_mu_levels(value)
        for count in (0, -1, True, 1.5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                validate_design([0, 1], count)
        with self.assertRaises(ValueError):
            parse_mu_levels("0.123456700000000001,0.123456700000000002")

    def test_random_grid_and_request_metadata_survive_project_reload(self):
        metadata = mu_generation_config("random:1000", seed=73)
        project = self.kernel.create_project(self.originals, "random", "model", variants=1, mu_generation=metadata)
        settings = self.kernel.get_settings(self.kernel.load_project("random"))
        self.assertEqual(settings["levels"], parse_mu_levels("random:1000", seed=73))
        self.assertEqual(settings["mu_generation"], metadata)
        self.kernel.save_variants(project, self.rows(settings["levels"]))
        restored = self.kernel.load_variants(self.kernel.load_project("random"))
        self.assertEqual(restored.miu.tolist(), settings["levels"])
        self.kernel.validate_variants(project, restored)
        self.assertEqual(restored.trial_index.tolist(), [0] + [1] * 1000)

    def test_random_spec_and_metadata_use_the_same_seed_on_create_and_configure(self):
        metadata = mu_generation_config("random:7", seed=7)
        project = self.kernel.create_project(self.originals, "seeded-spec", "model", "random:7", 1,
                                            mu_generation=metadata)
        settings = self.kernel.get_settings(project)
        self.assertEqual(settings["levels"], parse_mu_levels("random:7", seed=7))
        self.assertEqual(settings["mu_generation"], metadata)
        metadata = mu_generation_config("random:11", seed=13)
        project = self.kernel.configure(project, levels="random:11", mu_generation=metadata)
        settings = self.kernel.get_settings(self.kernel.load_project("seeded-spec"))
        self.assertEqual(settings["levels"], parse_mu_levels("random:11", seed=13))
        self.assertEqual(settings["mu_generation"], metadata)

    def test_adjacent_float_levels_remain_distinct_through_save_review_and_reload(self):
        left = .1234567
        levels = [0, left, math.nextafter(left, 1)]
        project = self.kernel.create_project(self.originals, "adjacent", "model", levels, 1)
        saved = self.kernel.save_variants(project, self.rows(levels))
        self.assertEqual(saved.miu.tolist(), levels)
        reviewed = self.kernel.review_variants(project, reviewer="Fixture reviewer", reason="Same arithmetic.")
        restored = self.kernel.load_variants(project)
        self.assertEqual(restored.miu.tolist(), levels)
        self.assertEqual([variant_fingerprint(row) for _, row in reviewed.iterrows()],
                         [variant_fingerprint(row) for _, row in restored.iterrows()])
        self.kernel.validate_variants(project, restored)

    def test_mu_generation_mode_transitions_replace_obsolete_metadata(self):
        project = self.kernel.create_project(self.originals, "modes", "model", variants=1,
                                            mu_generation=mu_generation_config("random:7", seed=11))
        project = self.kernel.configure(project, levels="0.1-1:0.1")
        self.assertEqual(self.kernel.get_settings(project)["mu_generation"], {"method": "range", "spec": "0.1-1:0.1"})
        project = self.kernel.configure(project, levels=[.25, .75])
        self.assertEqual(self.kernel.get_settings(project)["mu_generation"], {"method": "explicit"})
        self.assertEqual(project.get_user_config()["distortion"]["miu_generation"], {"method": "explicit"})

    def test_legacy_projects_keep_their_score_and_answer_policy_until_selected(self):
        project = Project.create("legacy", Modality.TEXT, "model", BackendType.OPENAI,
                                 base_dir=self.kernel.projects_dir, distortion_levels=[0, 1], distortions_per_question=2)
        self.originals.to_csv(project.original_data_dir / "questions.csv", index=False)
        self.assertEqual(self.kernel.get_settings(project)["scoring"], LEGACY_SCORING)
        self.kernel.save_variants(project, self.rows([0, 1], 2))
        self.kernel.review_variants(project, reviewer="Fixture reviewer", reason="Same arithmetic.")
        before = self.kernel.load_variants(project)
        self.assertNotIn("trial_index", before)
        migrated = self.kernel.configure(project, scoring={"aggregation": "trial_median"})
        settings = self.kernel.get_settings(migrated)
        self.assertEqual(settings["scoring"], {**LEGACY_SCORING, "aggregation": "trial_median"})
        after = self.kernel.load_variants(migrated)
        self.assertEqual(after.distorted_question.tolist(), before.distorted_question.tolist())
        self.assertEqual(after.trial_index.tolist(), [0, 1, 2])
        self.assertTrue(after.loc[after.miu.gt(0), "semantic_review"].eq("unreviewed").all())

    def test_scoring_changes_reuse_saved_questions_and_preserve_unspecified_options(self):
        project = self.kernel.create_project(self.originals, "score", "model", [0, 1], 2)
        self.kernel.save_variants(project, self.rows([0, 1], 2))
        reviewed = self.kernel.review_variants(project, reviewer="Fixture reviewer", reason="Same arithmetic.")
        project = self.kernel.configure(project, scoring={"weighting": "severity"})
        self.assertEqual(self.kernel.get_settings(project)["scoring"], {**DEFAULT_SCORING, "weighting": "severity"})
        restored = self.kernel.load_variants(project)
        self.assertEqual(restored.distorted_question.tolist(), reviewed.distorted_question.tolist())
        self.assertEqual(restored.review_fingerprint.tolist(), reviewed.review_fingerprint.tolist())
        self.assertFalse((project.project_dir / "variant_history").exists())

    def test_missing_trial_ids_are_assigned_once_and_survive_reordered_reimport(self):
        project = self.kernel.create_project(self.originals, "trials", "model", [0, .5, 1], 2)
        saved = self.kernel.save_variants(project, self.rows([0, .5, 1], 2))
        self.assertEqual(saved.trial_index.tolist(), [0, 1, 2, 1, 2])
        self.assertTrue(saved.trial_index_source.eq("import_row_order_v1").all())
        reviewed = self.kernel.review_variants(project, reviewer="Fixture reviewer", reason="Same arithmetic.")
        shuffled = reviewed.sample(frac=1, random_state=71).drop(columns=["trial_index", "trial_index_source"])
        restored = self.kernel.save_variants(project, shuffled)
        self.assertEqual(restored.set_index("distortion_id").trial_index.to_dict(), saved.set_index("distortion_id").trial_index.to_dict())
        self.assertTrue(restored.loc[restored.miu.gt(0), "semantic_review"].eq("approved").all())

    def test_explicit_trial_changes_invalidate_reviews_and_duplicate_indexes_fail(self):
        project = self.kernel.create_project(self.originals, "swapped", "model", [0, 1], 2)
        self.kernel.save_variants(project, self.rows([0, 1], 2))
        rows = self.kernel.review_variants(project, reviewer="Fixture reviewer", reason="Same arithmetic.")
        changed = rows.copy()
        changed.loc[changed.miu.gt(0), "trial_index"] = [2, 1]
        saved = self.kernel.save_variants(project, changed)
        self.assertTrue(saved.loc[saved.miu.gt(0), "semantic_review"].eq("unreviewed").all())
        changed.loc[changed.miu.gt(0), "trial_index"] = 1
        with self.assertRaisesRegex(ValueError, "exactly once"):
            self.kernel.save_variants(project, changed)
        changed.loc[changed.miu.eq(0), "trial_index"] = 1
        with self.assertRaises(ValueError):
            ensure_trial_indices(changed)

    def test_malformed_trials_never_hash_as_valid_or_reach_the_target(self):
        project = self.kernel.create_project(self.originals, "preflight-trials", "model", [0, 1], 2)
        self.kernel.save_variants(project, self.rows([0, 1], 2))
        reviewed = self.kernel.review_variants(project, reviewer="Fixture reviewer", reason="Same arithmetic.")
        calls = []
        bad_indexes = ([0, 1.5, 2], [0, 1, 1], [0, 1, 3], [1, 1, 2])
        for indexes in bad_indexes:
            changed = reviewed.copy()
            changed["trial_index"] = indexes
            for require_review in (True, False):
                with self.subTest(indexes=indexes, require_review=require_review), self.assertRaises(ValueError):
                    self.kernel.evaluate(project, data=changed, require_review=require_review,
                                         answer_fn=lambda *args: calls.append(args) or "A")
        self.assertEqual(calls, [])
        malformed = reviewed.iloc[1].copy()
        malformed["trial_index"] = 1.5
        with self.assertRaisesRegex(ValueError, "nonnegative integer"):
            variant_fingerprint(malformed)

    def test_string_extension_trial_column_normalizes_without_weakening_integer_checks(self):
        rows = self.rows([0, 1], 2)
        rows["trial_index"] = pd.Series(["0.0", "1", "2.0"], dtype=pd.StringDtype())
        normalized = ensure_trial_indices(rows)
        self.assertEqual(normalized.trial_index.tolist(), [0, 1, 2])
        self.assertTrue(pd.api.types.is_integer_dtype(normalized.trial_index.dtype))
        self.assertIsInstance(rows.trial_index.dtype, pd.StringDtype)
        self.assertEqual(rows.trial_index.tolist(), ["0.0", "1", "2.0"])
        for invalid in ("1.5", "NaN", pd.NA):
            changed = rows.copy()
            changed.loc[1, "trial_index"] = invalid
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "integer trial identifiers"):
                ensure_trial_indices(changed)

    def test_scoring_validation_rejects_unknown_settings_and_preserves_defaults(self):
        self.assertEqual(normalize_scoring(), LEGACY_SCORING)
        self.assertEqual(normalize_scoring(new_project=True), DEFAULT_SCORING)
        for bad in ({"aggregation": "median-ish"}, {"weighting": "temperature"}, {"answer_policy": "guess"}, {"secret": "x"}, "median"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize_scoring(bad)


if __name__ == "__main__":
    unittest.main()
