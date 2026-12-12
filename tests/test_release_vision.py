"""Exercise vision release fixtures offline, without substituting model responses."""

import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from chameleon.kernel import BenchmarkKernel
from scripts import release_vision as vision


class ReleaseVisionTests(unittest.TestCase):
    def test_audit_separates_invalid_replies_from_wrong_choices_and_cap_hits(self):
        from chameleon.runs import row_identity

        rows, telemetry = [], {}
        for index, (status, correct, tokens) in enumerate((
                ("completed", "1", 2), ("invalid_answer", "0", 32), ("completed", "0", 32))):
            row = {"question_id": "tile1", "distortion_id": f"row{index}", "miu": str(index / 2),
                   "mu": str(index / 2), "trial_index": "1" if index else "0",
                   "distorted_question": vision.QUESTION, "options_json": json.dumps(vision.OPTIONS),
                   "evaluation_status": status, "answer_parse_status": status, "is_correct": correct,
                   "raw_model_answer": "A" if correct == "1" else ("B" if status == "completed" else "?" * 600)}
            rows.append(row)
            telemetry[row_identity(row)] = {"usage": {"output_tokens": tokens}}
        audit = vision.response_audit(rows, telemetry)
        self.assertEqual(audit["outcomes"], {"correct": 1, "wrong_choice": 1, "invalid_answer": 1})
        self.assertEqual(audit["at_cap"], 2)
        self.assertEqual(len(audit["responses"][1]["excerpt"]), 120)
        self.assertEqual(len(rows[1]["raw_model_answer"]), 600)
        rows[0]["distorted_question"] = "Private question"
        with self.assertRaisesRegex(ValueError, "public release swatches"):
            vision.response_audit(rows, telemetry)

    def test_reviewed_brightness_pairs_keep_opposite_answers_and_one_question(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            kernel = BenchmarkKernel(directory / "projects")
            endpoint = "http://127.0.0.1:19091/v1"
            project = vision.prepare(kernel, directory, endpoint)
            rows = kernel.load_variants(project)
            settings = kernel.get_settings(project)
            self.assertEqual(settings["target"]["base_url"], endpoint)
            self.assertEqual(settings["target"]["provider"], "openai-compatible")
            self.assertEqual(settings["axis"], "media")
            self.assertEqual(settings["transform"], "brightness")
            self.assertEqual(settings["scoring"]["weighting"], "uniform")
            self.assertEqual(rows.distorted_question.unique().tolist(), [vision.QUESTION])
            self.assertTrue(all(json.loads(options) == vision.OPTIONS for options in rows.options_json))
            self.assertEqual(rows.asset_sha256.nunique(), 6)
            self.assertEqual(rows.semantic_review.value_counts().to_dict(), {"baseline": 2, "approved": 4})
            self.assertEqual(rows.answer.value_counts().to_dict(), {"A": 3, "B": 3})
            for row in rows.itertuples():
                self.assertEqual(row.answer, vision.KEYS[row.question_id])
                self.assertEqual(row.media_mu, row.miu)
                self.assertEqual(row.question_mu, 0)
                self.assertEqual(row.axis, "baseline" if row.miu == 0 else "media")

    def test_bad_hue_mixed_pixels_or_overdarkening_block_fixture_approval(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tile.png"
            for rgb in ((0, 0, 255), (128, 0, 0), (255, 1, 0)):
                with self.subTest(color=rgb), self.assertRaises(AssertionError):
                    Image.new("RGB", (256, 256), rgb).save(path)
                    vision.check_pixels(path, "A")
            image = Image.new("RGB", (256, 256), (255, 0, 0))
            image.putpixel((255, 255), (0, 0, 255))
            image.save(path)
            with self.assertRaises(AssertionError):
                vision.check_pixels(path, "A")

    def test_missing_extracted_runtime_fails_before_starting_a_server(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(FileNotFoundError, "release_model.py download"):
                with vision.serve(root, root / "log"):
                    self.fail("Missing runtime must not start an inference session")
