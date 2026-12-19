"""The review CSV and the resumable checkpoint must retain literal input fields."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from chameleon.cli.commands import main
from chameleon.kernel import BenchmarkKernel
from chameleon.modules.text import TextModule


class VariantLiteralTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.kernel = BenchmarkKernel(self.root / "projects")

    def review_csv(self, name, *options):
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            code = main(["--projects-dir", str(self.kernel.projects_dir), "review", "-p", name, *options])
        self.assertEqual(code, 0, output.getvalue())

    def test_media_generation_resume_preserves_numeric_reference_and_review(self):
        source = self.root / "readings.csv"
        source.write_text("time,light\n001,20\n002,2\n", encoding="utf-8")
        frame = pd.DataFrame([{
            "question_id": "009", "question": "Which index has the highest reading?",
            "reference_answer": "001", "asset_path": str(source), "invariants": "Keep the peak index.",
        }])
        for modality in ("time_series", "sensor"):
            with self.subTest(modality=modality):
                project = self.kernel.create_project(frame, modality, "fixture", [0, 1], 1,
                    modality=modality, provider="python", experiment={"axis": "media"})
                self.assertEqual(self.kernel.generate_variants(project)["status"], "complete")
                self.kernel.review_variants(project, reviewer="007", reason="Peak stays at index 001.")
                before = self.kernel.load_variants(project)
                reopened = self.kernel.load_project(modality)
                self.assertEqual(self.kernel.generate_variants(reopened)["status"], "complete")
                after = self.kernel.load_variants(reopened)
                pd.testing.assert_frame_equal(after, before)
                self.assertEqual(after.answer.tolist(), ["001", "001"])
                self.assertEqual(after.reviewer.tolist(), ["", "007"])

                def read_peak(question, choices, assets):
                    data = pd.read_csv(assets[0], dtype={"time": str})
                    return data.loc[data.light.idxmax(), "time"]

                reports = self.kernel.evaluate(reopened, answer_fn=read_peak)
                self.assertEqual(json.loads(reports["score"].read_text(encoding="utf-8"))["chameleon_score"], 100)

    def test_cli_review_round_trip_keeps_adjacent_levels_and_literal_fields(self):
        levels = [0, .1234567, math.nextafter(.1234567, 1.0)]
        source = pd.DataFrame([{"question_id": "001", "question": "0007", "subject": "003",
                                "reference_answer": "1e3"}])
        project = self.kernel.create_project(source, "codes", "fixture", levels, 1, provider="python")
        rows = pd.DataFrame([{
            "question_id": "001", "question_type": "reference_answer", "question_text": "0007",
            "distorted_question": wording, "options_json": "{}", "answer": "1e3", "miu": level,
            "distortion_id": f"00{index}", "generator_model": "0123",
        } for index, (level, wording) in enumerate(zip(levels, ["0007", "007", "07"]))])
        self.kernel.save_variants(project, rows)
        self.kernel.review_variants(project, reviewer="Fixture", reason="Same code.")
        review_path = self.root / "review.csv"
        self.review_csv("codes", "--export", str(review_path))
        self.review_csv("codes", "--import", str(review_path))
        saved = self.kernel.load_variants(project)
        self.assertEqual(saved.distorted_question.tolist(), ["0007", "007", "07"])
        self.assertTrue(saved.generator_model.eq("0123").all())
        self.assertTrue(saved.subject.eq("003").all())
        self.assertTrue(saved.answer.eq("1e3").all())
        self.assertEqual(saved.miu.tolist(), levels)
        self.assertEqual(saved.trial_index.tolist(), [0, 1, 1])
        self.assertEqual(saved.semantic_review.tolist(), ["baseline", "approved", "approved"])
        reports = TextModule().evaluate(project, answer_fn=lambda *_: "1e3")
        self.assertEqual(json.loads(reports["score"].read_text(encoding="utf-8"))["chameleon_score"], 100)
