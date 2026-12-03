"""The shared score stays interpretable for real media experiment records."""

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from chameleon.benchmark import SCORE_VERSION, summarize_results, write_benchmark_report


def _hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def media_results():
    rows = []
    for qid in ("cats", "dogs"):
        original_hash = _hash(qid)
        for mu in (0.0, 1.0):
            response = "A" if qid == "cats" and mu else "B"
            rows.append({
                "question_id": qid, "question_text": f"How many {qid} are visible?",
                "distorted_question": f"How many {qid} are visible?",
                "options_json": '{"A":"One","B":"Two"}', "answer": "B",
                "subject": "Counting", "miu": mu, "question_mu": 0.0, "media_mu": mu,
                "modality": "image", "benchmark_module": "image",
                "axis": "baseline" if mu == 0 else "media",
                "distortion_id": f"{qid}-{mu}", "semantic_review": "baseline" if mu == 0 else "approved",
                "asset_path": f"assets/{qid}-{'original' if mu == 0 else 'blur'}.png",
                "asset_sha256": original_hash if mu == 0 else _hash(qid + "blur"),
                "original_asset_path": f"assets/{qid}-original.png", "original_asset_sha256": original_hash,
                "invariants": "Every animal remains recognizable; count is unchanged.",
                "transform": "identity" if mu == 0 else "blur",
                "provenance_json": json.dumps({"name": "blur", "version": "1", "seed": 42, "sigma": mu}),
                "target_model_name": "vision-model", "target_provider": "python",
                "target_model_answer": response, "raw_model_answer": response,
                "evaluation_status": "completed", "is_correct": response == "B",
            })
    return pd.DataFrame(rows)


class MultimodalReportTests(unittest.TestCase):
    def test_media_only_keeps_question_and_uses_same_balanced_formula(self):
        summary = summarize_results(media_results(), bootstrap_samples=100)
        expected = 100 * (1 + math.exp(2) * 0.5) / (1 + math.exp(2))
        self.assertEqual(summary["score_version"], SCORE_VERSION)
        self.assertAlmostEqual(summary["chameleon_score"], expected)
        self.assertEqual(summary["experimental_design"]["modality"], "image")
        self.assertEqual(summary["experimental_design"]["axis"], "media")
        self.assertEqual(summary["experimental_design"]["question_mu_levels"], [0.0])
        self.assertEqual(summary["accuracy_by_condition"][1]["media_mu"], 1.0)
        self.assertEqual(summary["accuracy_by_condition"][1]["accuracy"], 0.5)

    def test_media_bytes_and_transform_provenance_change_fingerprints(self):
        original = media_results()
        first = summarize_results(original, bootstrap_samples=100)
        changed_bytes = original.copy()
        changed_bytes.loc[1, "asset_sha256"] = _hash("different-media")
        second = summarize_results(changed_bytes, bootstrap_samples=100)
        self.assertNotEqual(first["dataset_sha256"], second["dataset_sha256"])
        self.assertNotEqual(first["experiment_sha256"], second["experiment_sha256"])
        changed_transform = original.copy()
        changed_transform.loc[1, "provenance_json"] = json.dumps({"name": "blur", "version": "2", "seed": 42})
        third = summarize_results(changed_transform, bootstrap_samples=100)
        self.assertNotEqual(first["dataset_sha256"], third["dataset_sha256"])

    def test_moving_byte_identical_assets_does_not_change_fingerprint(self):
        original = media_results()
        first = summarize_results(original, bootstrap_samples=100)
        original["asset_path"] = "moved/" + original.asset_path
        original["original_asset_path"] = "moved/" + original.original_asset_path
        second = summarize_results(original, bootstrap_samples=100)
        self.assertEqual(first["dataset_sha256"], second["dataset_sha256"])
        self.assertEqual(first["experiment_sha256"], second["experiment_sha256"])

    def test_actual_generator_provenance_is_not_replaced_by_current_configuration(self):
        data = media_results()
        data["generator_provider"] = "openai"
        data["generator_model"] = "first-generator"
        first = summarize_results(data, bootstrap_samples=100)
        data.loc[1, "generator_model"] = "resumed-generator"
        second = summarize_results(data, bootstrap_samples=100)
        self.assertNotEqual(first["experiment_sha256"], second["experiment_sha256"])
        self.assertEqual(len(second["experimental_design"]["observed_generators"]), 2)

    def test_units_and_video_sampling_are_part_of_the_experiment_fingerprint(self):
        data = media_results()
        data["modality"] = data["benchmark_module"] = "time_series"
        data.attrs["experiment_settings"] = {"transport": {"units": {"temperature": "Celsius"}}}
        celsius = summarize_results(data, bootstrap_samples=100)
        data.attrs["experiment_settings"] = {"transport": {"units": {"temperature": "Fahrenheit"}}}
        fahrenheit = summarize_results(data, bootstrap_samples=100)
        self.assertEqual(celsius["dataset_sha256"], fahrenheit["dataset_sha256"])
        self.assertNotEqual(celsius["experiment_sha256"], fahrenheit["experiment_sha256"])
        self.assertEqual(celsius["experimental_design"]["settings"]["transport"]["units"], {"temperature": "Celsius"})
        data["modality"] = data["benchmark_module"] = "video"
        data.attrs["experiment_settings"] = {"transport": {"video_fps": 1}}
        slow = summarize_results(data, bootstrap_samples=100)
        data.attrs["experiment_settings"] = {"transport": {"video_fps": 10}}
        fast = summarize_results(data, bootstrap_samples=100)
        self.assertNotEqual(slow["experiment_sha256"], fast["experiment_sha256"])

    def test_no_pooled_score_for_different_modalities(self):
        data = media_results()
        data.loc[data.question_id.eq("dogs"), ["modality", "benchmark_module"]] = "audio"
        with self.assertRaisesRegex(ValueError, "modality"):
            summarize_results(data)

    def test_no_pooled_score_for_different_axes(self):
        data = media_results()
        index = data.index[data.question_id.eq("dogs") & data.miu.gt(0)][0]
        data.loc[index, ["axis", "question_mu", "media_mu"]] = ["question", 1.0, 0.0]
        data.loc[index, "distorted_question"] = "What is the visible canine count?"
        data.loc[index, "asset_sha256"] = data.loc[index, "original_asset_sha256"]
        data.loc[index, "asset_path"] = data.loc[index, "original_asset_path"]
        with self.assertRaisesRegex(ValueError, "axis"):
            summarize_results(data)

    def test_failed_condition_is_withheld_instead_of_scoring_survivors(self):
        data = media_results()
        data["is_correct"] = pd.array(data["is_correct"], dtype="boolean")
        data.loc[1, "is_correct"] = None
        data.loc[1, "evaluation_status"] = "request_failed"
        summary = summarize_results(data, bootstrap_samples=100)
        self.assertIsNone(summary["chameleon_score"])
        condition = summary["accuracy_by_condition"][1]
        self.assertIsNone(condition["accuracy"])
        self.assertEqual((condition["completed"], condition["expected"]), (1, 2))

    def test_report_retains_settings_media_pairs_and_export_fingerprint(self):
        data = media_results()
        data.attrs["experiment_settings"] = {
            "modality": "image", "axis": "media", "transform": "blur", "levels": [0, 1],
            "variants": 1, "seed": 42, "parameters": {"max_sigma": 1, "api_key": "DO-NOT-EXPORT"},
            "api_key": "DO-NOT-EXPORT",
            "transport": {"max_asset_bytes": 1024, "max_table_chars": 4096, "units": {"token_count": "tokens"}, "api_key": "DO-NOT-EXPORT"},
        }
        data.attrs["run_metadata"] = {"provider": "python", "input_representation": "complete-image-file",
                                       "transport": "python-callable", "api_key": "DO-NOT-EXPORT"}
        with tempfile.TemporaryDirectory() as directory:
            paths = write_benchmark_report(data, directory)
            score = json.loads(paths["score"].read_text(encoding="utf-8"))
            exported = pd.read_csv(paths["results"], keep_default_na=False)
            restored = summarize_results(exported, bootstrap_samples=100)
            self.assertEqual(score["experiment_sha256"], restored["experiment_sha256"])
            self.assertEqual(score["experimental_design"]["settings"]["seed"], 42)
            self.assertEqual(score["experimental_design"]["settings"]["levels"], [0, 1])
            self.assertEqual(score["experimental_design"]["settings"]["transport"]["units"], {"token_count": "tokens"})
            self.assertEqual(score["run_metadata"]["input_representation"], "complete-image-file")
            failures = pd.read_csv(paths["failures"])
            self.assertEqual(failures.iloc[0].asset_sha256, data.loc[1, "asset_sha256"])
            self.assertEqual(failures.iloc[0].failure_type, "correct_at_baseline_wrong_after_perturbation")
            report = paths["report"].read_text(encoding="utf-8")
            self.assertIn("Question μ", report)
            self.assertIn(data.loc[1, "original_asset_sha256"], report)
            for path in paths.values():
                self.assertNotIn("DO-NOT-EXPORT", Path(path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
