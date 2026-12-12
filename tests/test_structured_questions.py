"""Mixed fixed-label/reference questions through the shared project lifecycle."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from chameleon.core.datasets import load_project_questions, questions_document
from chameleon.core.experiment import variant_fingerprint
from chameleon.distortion.generator import _new_rows
from chameleon.kernel import BenchmarkKernel


class StructuredQuestionJourneys(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.kernel = BenchmarkKernel(self.root / "Projects")

    def text_data(self):
        return pd.DataFrame([
            {"question_id": "mc", "question": "Which number equals two plus two?",
             "answer_options": {"A": "3", "B": "4"}, "correct_answer": "B"},
            {"question_id": "reference", "question": "Name France's capital and country.",
             "question_type": "reference_answer", "answer_options": {}, "correct_answer": "Paris, France"},
        ])

    def text_project(self):
        return self.kernel.create_project(self.text_data(), "mixed", "fixture", [0, 1], variants=1, provider="python")

    def test_json_is_authoritative_and_csv_remains_a_compatibility_mirror(self):
        project = self.text_project()
        canonical = project.original_data_dir / "questions.json"
        mirror = project.original_data_dir / "questions.csv"
        document = json.loads(canonical.read_text())
        self.assertEqual(document, questions_document(project.load_original_data()))
        self.assertEqual(document["questions"][1]["answer_options"], {})
        self.assertEqual(document["questions"][1]["correct_answer"], "Paris, France")
        legacy = pd.read_csv(mirror, keep_default_na=False, dtype=str)
        self.assertEqual(len(legacy), 2)
        legacy.loc[legacy.question_id.eq("reference"), "correct_answer"] = "Changed mirror"
        legacy.to_csv(mirror, index=False)
        self.assertEqual(len(load_project_questions(project)), 2)  # Never concatenate JSON and its CSV mirror.
        self.assertEqual(project.load_original_data().set_index("question_id").at["reference", "correct_answer"], "Paris, France")
        canonical.unlink()
        self.assertEqual(project.load_original_data().set_index("question_id").at["reference", "correct_answer"], "Changed mirror")

    def test_mixed_text_generate_review_evaluate_preserves_type_and_literal_ground_truth(self):
        project = self.text_project()
        adapter = Mock()
        adapter.__enter__ = Mock(return_value=adapter)
        adapter.__exit__ = Mock(return_value=False)
        adapter.complete.side_effect = ["What value is obtained by adding two to two?",
                                        "State the capital city of France and its country."]
        with patch("chameleon.distortion.generator.create_target_adapter", return_value=adapter):
            generated = self.kernel.generate_variants(project, model="fixture-generator", provider="openai")
        self.assertEqual(generated["status"], "complete")
        self.assertEqual(adapter.complete.call_count, 2)
        rows = self.kernel.load_variants(project)
        references = rows.loc[rows.question_id.eq("reference")]
        self.assertTrue(references.question_type.eq("reference_answer").all())
        self.assertTrue(references.answer.eq("Paris, France").all())
        self.assertTrue(references.options_json.map(json.loads).map(lambda value: value == {}).all())
        self.kernel.review_variants(project, reviewer="Fixture reviewer", reason="Same arithmetic or capital-and-country task; fixed answers retained.")
        calls = []

        def answer(question, options):
            calls.append((question, options))
            return "Paris, France" if not options else "B"

        paths = self.kernel.evaluate(project, answer_fn=answer)
        summary = json.loads(paths["score"].read_text())
        self.assertEqual(summary["chameleon_score"], 100)
        self.assertEqual(summary["coverage"]["completed"], 4)
        self.assertEqual(sum(options == {} for _, options in calls), 2)

    def test_reference_text_variants_cannot_change_type_answer_or_options(self):
        project = self.text_project()
        rows = _new_rows(load_project_questions(project), [0, 1], 1)
        rows.loc[rows.question_id.eq("mc") & rows.miu.gt(0), "distorted_question"] = "Which value is the sum of two and two?"
        rows.loc[rows.question_id.eq("reference") & rows.miu.gt(0), "distorted_question"] = "State the capital city of France and its country."
        self.kernel.save_variants(project, rows)
        original = self.kernel.load_variants(project)
        for column, value in [("question_type", "multiple_choice"), ("answer", "PARIS, FRANCE"),
                              ("options_json", '{"A":"Paris","B":"Lyon"}')]:
            changed = original.copy()
            changed.loc[changed.question_id.eq("reference"), column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                self.kernel.save_variants(project, changed, allow_incomplete=True)
        with self.assertRaises(ValueError):
            self.kernel.save_variants(project, original.drop(columns="question_type"))

    def test_mixed_image_media_generation_review_and_real_asset_target(self):
        from PIL import Image
        asset = self.root / "image.png"
        Image.fromarray(np.arange(16 * 24 * 3, dtype=np.uint8).reshape(16, 24, 3)).save(asset)
        data = pd.DataFrame([
            {"question_id": "mc", "question": "How many pixel rows are in this image?", "correct_answer": "A",
             "answer_options": {"A": "16", "B": "17"}, "asset_path": str(asset), "invariants": "Preserve all sixteen pixel rows."},
            {"question_id": "reference", "question": "How many pixel columns are in this image?", "correct_answer": "24",
             "question_type": "reference_answer", "answer_options": {}, "asset_path": str(asset),
             "invariants": "Preserve all twenty-four pixel columns."},
        ])
        project = self.kernel.create_project(data, "mixed-image", "fixture", [0, 1], variants=1, provider="python",
            modality="image", experiment={"axis": "media", "transform": "brightness"})
        with patch("chameleon.models.providers.create_target_adapter") as generator:
            self.assertEqual(self.kernel.generate_variants(project)["status"], "complete")
        generator.assert_not_called()
        rows = self.kernel.load_variants(project)
        self.assertTrue(rows.loc[rows.question_id.eq("reference"), "question_type"].eq("reference_answer").all())
        self.kernel.review_variants(project, reviewer="Fixture reviewer", reason="Image dimensions are unchanged; count rows or columns.")

        def answer(question, options, assets):
            with Image.open(assets[0]) as presented:
                return "A" if options else str(presented.width)

        paths = self.kernel.evaluate(project, answer_fn=answer)
        summary = json.loads(paths["score"].read_text())
        self.assertEqual(summary["chameleon_score"], 100)
        self.assertEqual(summary["coverage"]["completed"], 4)
        changed = rows.copy()
        changed.loc[changed.question_id.eq("reference"), "question_type"] = "multiple_choice"
        with self.assertRaisesRegex(ValueError, "question_type must remain unchanged"):
            self.kernel.save_variants(project, changed, allow_incomplete=True)

    def test_explicit_default_mc_preserves_legacy_review_fingerprint(self):
        row = {"question_id": "old", "question_text": "Pick one.", "distorted_question": "Select one.",
               "options_json": '{"A":"first","B":"second"}', "answer": "A", "miu": 1.0}
        self.assertEqual(variant_fingerprint(row), variant_fingerprint({**row, "question_type": "multiple_choice"}))
        self.assertNotEqual(variant_fingerprint(row), variant_fingerprint({**row, "question_type": "reference_answer"}))

    def test_reference_image_question_and_joint_axes_preserve_the_same_ground_truth(self):
        from PIL import Image
        asset = self.root / "axis-image.png"
        Image.fromarray(np.arange(16 * 24 * 3, dtype=np.uint8).reshape(16, 24, 3)).save(asset)
        source = pd.DataFrame([{
            "question_id": "columns", "question_text": "How many pixel columns are in this image?",
            "reference_answer": "24", "asset_path": str(asset),
            "invariants": "Keep all twenty-four pixel columns.",
        }])
        for axis in ("question", "joint"):
            with self.subTest(axis=axis):
                project = self.kernel.create_project(source, axis, "fixture", [0, 1], variants=1,
                    provider="python", modality="image", experiment={"axis": axis, "transform": "brightness"})
                adapter = Mock()
                adapter.__enter__ = Mock(return_value=adapter)
                adapter.__exit__ = Mock(return_value=False)
                adapter.complete.return_value = "What is the number of columns of pixels in the picture?"
                with patch("chameleon.models.providers.create_target_adapter", return_value=adapter):
                    generated = self.kernel.generate_variants(project, model="fixture-generator", provider="openai")
                self.assertEqual(generated["status"], "complete")
                adapter.complete.assert_called_once()
                rows = self.kernel.load_variants(project)
                self.assertTrue(rows.question_type.eq("reference_answer").all())
                self.assertTrue(rows.answer.eq("24").all())
                self.assertTrue(rows.options_json.eq("{}").all())
                self.kernel.review_variants(project, reviewer="Fixture reviewer",
                    reason="The question still asks for pixel columns; the asset retains its width.")

                def answer(question, options, assets):
                    self.assertEqual(options, {})
                    with Image.open(assets[0]) as presented:
                        return str(presented.width)

                paths = self.kernel.evaluate(project, answer_fn=answer)
                self.assertEqual(json.loads(paths["score"].read_text())["chameleon_score"], 100)


if __name__ == "__main__":
    unittest.main()
