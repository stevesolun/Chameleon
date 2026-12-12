"""Verify the public release example without contacting any model provider."""

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import unittest


DOCS = Path(__file__).resolve().parents[1] / "docs"


class PublishedRunTests(unittest.TestCase):
    def test_downloads_match_the_verified_workflow(self):
        evidence = json.loads((DOCS / "example-evidence.json").read_text(encoding="utf-8"))
        files = {item["name"]: item for item in evidence["files"]}
        self.assertTrue({"example-report.md", "example-report.pdf", "example-results.csv",
                         "example-score.json", "images/dashboard-results.png", "images/cli-report.png"} <= files.keys())
        for name, item in files.items():
            with self.subTest(name=name):
                data = (DOCS / name).read_bytes()
                self.assertEqual(len(data), item["bytes"])
                self.assertEqual(hashlib.sha256(data).hexdigest(), item["sha256"])

    def test_published_score_from_answer_rows(self):
        metadata = json.loads((DOCS / "example-evidence.json").read_text(encoding="utf-8"))
        journey = metadata["real_model_journey"]
        score = json.loads((DOCS / "example-score.json").read_text(encoding="utf-8"))
        self.assertFalse(score["synthetic_demo"])
        self.assertEqual(score["scoring"]["aggregation"], "trial_median")
        self.assertEqual(score["scoring"]["weighting"], "uniform")
        with (DOCS / "example-results.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), journey["expected_target_requests"])
        self.assertEqual(len(rows), score["coverage"]["completed"])
        self.assertEqual(len(rows), len({(r["question_id"], r["mu"], r["trial_index"]) for r in rows}))
        origins = Counter(r["question_origin"] for r in rows)
        self.assertEqual(origins["model_generated_reviewed"], journey["retained_model_variants"])
        self.assertEqual(origins["edited_input"], journey["reviewer_authored_repairs"])
        trials = defaultdict(lambda: defaultdict(list))
        keys = {}
        for row in rows:
            self.assertEqual(row["response_source"], "target_evaluation")
            identity = row["options_json"], row["expected_answer"]
            self.assertEqual(keys.setdefault(row["question_id"], identity), identity)
            correct = int(row["model_answer"] == row["expected_answer"])
            self.assertEqual(str(correct), row["is_correct"])
            trials[float(row["mu"])][int(row["trial_index"])].append(correct)
        self.assertEqual(sorted(trials), journey["mu"])
        accuracy = {level: median(mean(v) for v in groups.values()) for level, groups in trials.items()}
        for level in score["accuracy_by_miu"]:
            self.assertAlmostEqual(level["accuracy"], accuracy[level["miu"]])
        self.assertAlmostEqual(score["chameleon_score"], 100 * mean(accuracy.values()))
        from scripts.release_model import verify_report_exports
        pdf = verify_report_exports(DOCS / "example-report.md", DOCS / "example-report.pdf", score)
        self.assertEqual(pdf["pdf_pages"], journey["cli_exports"]["pdf_pages"])
