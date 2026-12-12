"""Exercise release diagnostics offline. Synthetic replies never enter release evidence."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image

from chameleon.kernel import BenchmarkKernel
from scripts import release_vision as vision


def chat_response(text, reason, output_tokens, input_tokens=185):
    choice = SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=reason)
    usage = SimpleNamespace(prompt_tokens=input_tokens, completion_tokens=output_tokens,
                            total_tokens=input_tokens + output_tokens)
    return SimpleNamespace(choices=[choice], usage=usage)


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
        self.assertEqual(audit["finish_counts"], {"unknown": 3})
        self.assertEqual(audit["invalid_at_output_limit"], 0)
        self.assertIsNone(audit["responses"][1]["output_limited"])
        self.assertEqual(len(audit["responses"][1]["excerpt"]), 120)
        self.assertEqual(len(rows[1]["raw_model_answer"]), 600)
        rows[0]["distorted_question"] = "Private question"
        with self.assertRaisesRegex(ValueError, "public release swatches"):
            vision.response_audit(rows, telemetry)

    def test_longer_control_repeats_only_confirmed_invalid_cutoffs_and_preserves_the_scored_run(self):
        client = MagicMock()
        requests = client.chat.completions.create
        requests.side_effect = [
            chat_response("This is Red", "length", 32), chat_response("B", "length", 32),
            chat_response("Red", "stop", 32), chat_response("This is Blue", "length", 32),
            chat_response("This is Blue", "stop", 32), chat_response("B", "stop", 2),
            chat_response("This is Red and quite bright.", "stop", 48), chat_response("B", "stop", 2),
        ]
        with tempfile.TemporaryDirectory() as temporary, patch.dict(
            sys.modules, {"openai": SimpleNamespace(OpenAI=lambda **kwargs: client)}
        ), patch.object(vision, "serve") as server:
            root = Path(temporary)
            server.return_value.__enter__.return_value = "http://127.0.0.1:19092/v1"
            kernel = BenchmarkKernel(root / "projects")
            project = vision.prepare(kernel, root, "http://127.0.0.1:19091/v1")
            directory = kernel.evaluate(project)["report"].parent
            report, rows = vision.check_report(project, directory)
            audit = report["response_audit"]
            self.assertEqual(audit["finish_counts"], {"stop": 3, "length": 3})
            self.assertEqual(audit["outcomes"], {"correct": 2, "wrong_choice": 1, "invalid_answer": 3})
            self.assertEqual(audit["invalid_at_output_limit"], 2)
            self.assertEqual(audit["at_cap"], 5)
            self.assertEqual(audit["responses"][0]["color_mentions"], ["red"])
            files = [directory / f for f in ("score.json", "results.csv", "events.jsonl")]
            before = [vision.release.sha256(path) for path in files]
            control = vision.longer_control(root, root, project, rows, audit)
            self.assertEqual(before, [vision.release.sha256(path) for path in files])
            self.assertFalse(control["scored"])
            self.assertEqual(control["requests"], 2)
            self.assertEqual(control["valid_replies"], 1)
            self.assertEqual(control["stopped_but_invalid"], 1)
            self.assertEqual([r["prefix_preserved"] for r in control["responses"]], [True, False])
            self.assertEqual(requests.call_count, 8)
            for original, retry in ((0, 6), (3, 7)):
                first, second = (requests.call_args_list[i].kwargs for i in (original, retry))
                self.assertEqual(second, {**first, "max_tokens": vision.CONTROL_LIMIT})

    def test_image_controls_require_extra_image_tokens_and_complete_color_answers(self):
        client = MagicMock()
        client.__enter__.return_value = client
        with tempfile.TemporaryDirectory() as temporary, patch.dict(
            sys.modules, {"openai": SimpleNamespace(OpenAI=lambda **kwargs: client)}
        ):
            root = Path(temporary)
            for tile, color in (("tile1", "red"), ("tile2", "blue")):
                Image.new("RGB", (256, 256), color).save(root / (tile + ".png"))

            def probe(red, reason, tokens=154):
                client.chat.completions.create.side_effect = [
                    chat_response("Blue", "stop", 2, 19), chat_response(red, reason, 3, tokens),
                    chat_response(" Blue.", "stop", 3, 154),
                ]
                return vision.color_control(root, "http://127.0.0.1:19091/v1")["both_colors_identified"]

            self.assertTrue(probe(" Red.", "stop"))
            self.assertFalse(probe("not red", "stop"))
            self.assertFalse(probe("red", "length"))
            with self.assertRaisesRegex(AssertionError, "extra image tokens"):
                probe("red", "stop", tokens=19)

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
