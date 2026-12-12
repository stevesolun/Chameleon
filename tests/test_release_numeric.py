"""Numeric journey tests replace only the endpoint with an instrumented adapter."""

import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from chameleon.models.providers import TargetAdapter
from scripts import release_numeric


class NumericJourneyTests(unittest.TestCase):
    def test_invariant_review_blocks_changed_answers_and_incomplete_tables(self):
        for modality, changed in (
            ("time_series", "time,temperature\n0,28\n1,28\n2,12\n"),
            ("sensor", "time,left,right\n0,42,10\n1,4,5\n2,42,9\n"),
            ("time_series", "time,temperature\n1,28\n2,12\n"),
            ("time_series", "time,temperature\n0,8\n\n2,12\n"),
            ("sensor", "time,left,right\n0,42,9\n1,55,6\n2,inf,10\n"),
        ):
            with self.subTest(modality=modality, changed=changed), self.assertRaises(ValueError):
                release_numeric._inspect(modality, changed)

    def test_complete_csv_prompts_and_saved_evidence(self):
        prompts = []

        def adapter(model, **kwargs):
            self.assertEqual(model, release_numeric.MODEL_ALIAS)
            self.assertEqual(kwargs["provider"], "openai-compatible")
            self.assertEqual(kwargs["base_url"], release_numeric.BASE_URL)

            def answer(messages):
                self.assertEqual([item["role"] for item in messages], ["system", "user"])
                prompts.append(messages[1]["content"])
                return "B" if len(prompts) % 2 else "A"

            def telemetry():
                return {"response_id": f"fixture-{len(prompts)}", "usage_source": "provider_response",
                        "usage": {"input_tokens": 57, "output_tokens": 1, "total_tokens": 58}}

            return TargetAdapter({"provider": kwargs["provider"], "endpoint": kwargs["base_url"],
                                  "model": model, "adapter": "unit-test-fixture"},
                                 complete_fn=answer, telemetry_fn=telemetry)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = io.StringIO()
            with patch("chameleon.models.multimodal.create_target_adapter", side_effect=adapter), \
                    contextlib.redirect_stdout(output):
                report = release_numeric.journey(root)

            self.assertEqual(len(prompts), 6)
            self.assertEqual(report["target_responses"], 6)
            folder = root / "evidence" / "numeric"
            stored = json.loads((folder / "verification.json").read_text(encoding="utf-8"))
            self.assertEqual(json.loads(output.getvalue().split("REAL_NUMERIC_JOURNEY=")[-1]), stored)
            for modality, fixture in release_numeric.FIXTURES.items():
                item = report["modules"][modality]
                self.assertTrue(item["verified"])
                self.assertEqual(item["usage"]["total_tokens"], 174)
                self.assertAlmostEqual(item["score"], 200 / 3)
                self.assertGreater(item["reports"]["pdf_pages"], 0)
                subset = [text for text in prompts if fixture["question"] in text]
                self.assertEqual(len(subset), 3)
                tables = []
                for text in subset:
                    self.assertIn("Complete CSV data: 3 rows.", text)
                    self.assertIn("Units: " + json.dumps(fixture["units"], sort_keys=True), text)
                    self.assertNotIn(fixture["invariant"], text)
                    tables.append(text.split("<csv_data>\n")[1].split("\n</csv_data>")[0])
                project = folder / modality / "projects" / "readings"
                self.assertEqual(len(set(tables)), 3)
                self.assertIn(fixture["csv"], tables)
                with (project / "results" / "direct" / item["run_id"] / "results.csv").open(
                        encoding="utf-8", newline="") as stream:
                    files = [(project / row["asset_path"]).read_bytes().decode("utf-8")
                             for row in csv.DictReader(stream)]
                self.assertCountEqual(tables, files)
