"""Run-level checks using actual persisted kernel reports and controlled answers."""

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from chameleon.runs import RunInterrupted
from chameleon.verification import verify_run
from tests import test_run_journal as journals
from tests.test_kernel import questions, variants


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def change_json(path, edit):
    data = read(path)
    edit(data)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def change_csv(path, edit):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    edit(rows)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class VerificationTests(unittest.TestCase):
    setUp = journals.DurableRunTests.setUp

    def run_folder(self, answer="A"):
        return self.kernel.evaluate(self.project, answer_fn=lambda *args: answer)["score"].parent

    def verified(self, folder):
        result = verify_run(folder)
        self.assertTrue(result["ok"], result)
        self.assertFalse(result["errors"])
        json.dumps(result, allow_nan=False)
        return result

    def invalid(self, folder):
        result = verify_run(folder)
        self.assertFalse(result["ok"], result)
        self.assertIsNone(result["score"])
        self.assertTrue(result["errors"])
        self.assertNotIn("DO_NOT_LEAK", json.dumps(result, allow_nan=False))

    def test_complete_without_inference_or_writes(self):
        folder = self.run_folder("B: 4")

        def contents():
            return {f: (f.stat().st_mtime_ns, hashlib.sha256(f.read_bytes()).digest())
                    for f in folder.rglob("*") if f.is_file()}

        before = contents()
        with patch("chameleon.evaluation.direct.create_target_adapter", side_effect=AssertionError), \
                patch("chameleon.benchmark.summarize_results", side_effect=AssertionError):
            result = self.verified(folder)
            self.assertEqual(result, self.verified(folder / "final_report"))
            self.assertEqual(result["score"], 100)
            self.assertEqual(result["completed"], 2)
        self.assertEqual(contents(), before)

    def test_invalid_answer_is_completed_and_wrong(self):
        result = self.verified(self.run_folder("A: 4"))
        self.assertEqual((result["rows"], result["completed"], result["score"]), (2, 2, 0))

    def test_oversized_response_does_not_change_the_global_csv_limit(self):
        limit = csv.field_size_limit()
        result = self.verified(self.run_folder("x" * 170000))
        self.assertEqual(result["score"], 0)
        self.assertEqual(csv.field_size_limit(), limit)

    def test_interrupted_error_and_resume(self):
        def failed(*args):
            raise TimeoutError("DO_NOT_LEAK")

        out = self.kernel.evaluate(self.project, answer_fn=failed)
        folder = out["score"].parent
        result = self.verified(folder)
        self.assertEqual(result["completed"], 0)
        self.assertIsNone(result["score"])
        def interrupt(*args):
            raise KeyboardInterrupt()

        with self.assertRaises(RunInterrupted):
            self.kernel.evaluate(self.project, answer_fn=lambda *args: "B", resume_run_id=folder.name,
                                 progress_callback=interrupt)
        result = self.verified(folder)
        self.assertEqual(result["completed"], 1)
        self.assertIsNone(result["score"])
        self.kernel.evaluate(self.project, answer_fn=lambda *args: "B", resume_run_id=folder.name)
        self.assertEqual(self.verified(folder)["score"], 100)

    def test_answer_and_input_drift(self):
        folder = self.run_folder()
        for source, edits in (
            ("inputs.csv", {"answer": "A"}),
            ("results.csv", {"raw_model_answer": "A: 3"}),
            ("results.csv", {"is_correct": "1"}),
            ("results.csv", {"is_correct": "false"}),
            ("results.csv", {"model_answer": "B"}),
            ("results.csv", {"distorted_question": "DO_NOT_LEAK"}),
            ("results.csv", {"mu": "0.5"}),
            ("results.csv", {"trial_index": "2"}),
            ("results.csv", {"target_provider": "other"}),
            ("results.csv", {"prompt_version": "other"}),
            ("results.csv", {"adapter": "other"}),
            ("results.csv", {"generation_settings": "other"}),
            ("results.csv", {"routed_model": "other"}),
            ("results.csv", {"evaluated_at": "other"}),
            ("results.csv", {"axis": "media"}),
            ("results.csv", {"question_mu": "0"}),
            ("results.csv", {"media_mu": "1"}),
            ("results.csv", {"experiment_settings_json": "{}"}),
            ("failures.csv", {"raw_model_answer": "DO_NOT_LEAK"}),
            ("failures.csv", {"correct_answer": "A"}),
            ("failures.csv", {"baseline_model_answer": "B"}),
            ("failures.csv", {"answer_parse_status": "DO_NOT_LEAK"}),
            ("failures.csv", {"evaluation_error": "DO_NOT_LEAK"}),
            ("failures.csv", {"finish_reason": "length"}),
            ("failures.csv", {"subject": "DO_NOT_LEAK"}),
        ):
            path = folder / source
            saved = path.read_bytes()
            with self.subTest(source=source, edits=edits):
                change_csv(path, lambda rows: rows[1].update(edits))
                self.invalid(folder)
            path.write_bytes(saved)
        change_csv(folder / "results.csv", lambda rows: rows.pop())
        self.invalid(folder)

    def test_consistent_row_and_report_edits_still_disagree_with_run(self):
        folder = self.run_folder("B")
        paths = [folder / "score.json", folder / "final_report" / "score.json"]
        results = folder / "results.csv"
        original = {path: path.read_bytes() for path in paths + [results]}
        for key in ("model", "provider", "prompt_version", "answer_policy", "answer_parser_version",
                    "adapter", "routed_model", "generation_settings"):
            with self.subTest(key=key):
                for path in paths:
                    change_json(path, lambda score: score["run_metadata"].update({key: "DO_NOT_LEAK"}))
                if key != "model":
                    column = "target_provider" if key == "provider" else key

                    def update_all(rows):
                        for row in rows:
                            row[column] = "DO_NOT_LEAK"

                    change_csv(results, update_all)
                self.invalid(folder)
                for path, data in original.items():
                    path.write_bytes(data)
        self.verified(folder)

    def test_custom_adapter_route_and_missing_optional_model(self):
        from chameleon.models.providers import TargetAdapter
        adapter = TargetAdapter({"provider": "python", "adapter": "custom", "routed_model": "local/fixture"},
                                answer_fn=lambda *args: "B")
        with patch("chameleon.evaluation.direct.create_target_adapter", return_value=adapter):
            folder = self.run_folder("B")
        self.assertEqual(self.verified(folder)["score"], 100)

    def test_score_changes_detected_even_if_both_copies_agree(self):
        folder = self.run_folder("B")
        for edit in (
            lambda score: score.update(chameleon_score=0),
            lambda score: score.update(dataset_sha256="a" * 64),
            lambda score: score.update(experiment_sha256="b" * 64),
            lambda score: score["coverage"].update(completed=1),
            lambda score: score["accuracy_by_miu"][0].update(weight=.1),
            lambda score: score["accuracy_by_miu"][1].update(accuracy=.5),
            lambda score: score["accuracy_by_miu"][1]["trials"][0].update(correct=0),
            lambda score: score["scoring"].update(aggregation="mean"),
            lambda score: score.update(score_version="unsupported"),
            lambda score: score["sample_plan"].update(total_requests=0),
            lambda score: score["answer_format"].update(compliant=99999),
            lambda score: score["accuracy_by_miu"][0].update(format_fraction=0.0),
            lambda score: score["accuracy_by_condition"][0].update(accuracy=0.0),
            lambda score: score.update(answer_agreement_with_baseline=0.5),
            lambda score: score.update(answer_retention_on_baseline_correct=0.5),
            lambda score: score.update(confidence_interval_95=[50.0, 60.0]),
            lambda score: score["bootstrap"].update(samples=9999999999),
            lambda score: score["score_by_subject"][0].update(chameleon_score=0.0),
        ):
            saved = (folder / "score.json").read_bytes()
            for path in (folder / "score.json", folder / "final_report" / "score.json"):
                change_json(path, edit)
            self.invalid(folder)
            for path in (folder / "score.json", folder / "final_report" / "score.json"):
                path.write_bytes(saved)
        (folder / "final_report" / "score.json").write_text("{}")
        self.invalid(folder)

    def test_failure_categories_cannot_be_swapped_while_preserving_counts(self):
        folder = self.run_folder("A")

        def swap_categories(rows):
            rows[0]["failure_type"], rows[1]["failure_type"] = rows[1]["failure_type"], rows[0]["failure_type"]

        change_csv(folder / "failures.csv", swap_categories)
        self.invalid(folder)

    def test_legacy_single_question_interval_and_missing_finish_telemetry(self):
        from chameleon.models.providers import TargetAdapter
        adapter = TargetAdapter({"provider": "python"}, answer_fn=lambda *args: "B",
                                telemetry_fn=lambda: {"finish_reason": "stop"})
        with patch("chameleon.evaluation.direct.create_target_adapter", return_value=adapter):
            folder = self.run_folder()
        # Older direct reports contain a degenerate interval and no provider finish column.
        def strip_reasons(rows):
            for row in rows:
                row.pop("finish_reason", None)

        change_csv(folder / "results.csv", strip_reasons)
        for path in (folder / "score.json", folder / "final_report" / "score.json"):
            score = read(path)
            score.pop("response_diagnostics", None)
            score["bootstrap"]["samples"] = 1000
            score["confidence_interval_95"] = [100.0, 100.0]
            path.write_text(json.dumps(score), encoding="utf-8")
        self.verified(folder)
        for path in (folder / "score.json", folder / "final_report" / "score.json"):
            change_json(path, lambda score: score.update(confidence_interval_95=[99.0, 100.0]))
        self.invalid(folder)

    def test_provider_finish_reasons_and_paired_diagnostics_must_match_journal(self):
        from chameleon.models.providers import TargetAdapter
        replies = iter(["B: 4", "unparsed"])
        reasons = iter(["stop", "length"])
        adapter = TargetAdapter({"provider": "python"}, answer_fn=lambda *args: next(replies),
                                telemetry_fn=lambda: {"finish_reason": next(reasons)})
        with patch("chameleon.evaluation.direct.create_target_adapter", return_value=adapter):
            folder = self.run_folder()
        self.assertEqual(self.verified(folder)["score"], 50.0)
        paths = [folder / "score.json", folder / "final_report" / "score.json"]
        original = paths[0].read_bytes()
        info = read(paths[0])["response_diagnostics"]
        self.assertEqual((info["finish_reason_reported"], info["output_limited"],
                          info["invalid_output_limited"], info["by_mu"][0]["lost"]), (2, 1, 1, 1))
        for edit in (lambda s: s["response_diagnostics"].update(output_limited=0),
                     lambda s: s["response_diagnostics"]["by_mu"][0].update(lost=0, retained=1),
                     lambda s: s.pop("response_diagnostics")):
            for path in paths:
                change_json(path, edit)
            self.invalid(folder)
            for path in paths:
                path.write_bytes(original)
        # Preserve total cutoffs while swapping their origin.
        def swap_reasons(rows):
            rows[0]["finish_reason"], rows[1]["finish_reason"] = "length", "stop"

        change_csv(folder / "results.csv", swap_reasons)
        self.invalid(folder)

    def test_missing_or_changed_markdown_score_and_estimate(self):
        from chameleon.models.pricing import estimate_project
        output = self.kernel.evaluate(self.project, answer_fn=lambda *args: "B",
                                      cost_estimate=estimate_project(self.project))
        folder = output["score"].parent
        self.verified(folder)
        for path in (folder / "REPORT.md", folder / "final_report" / "REPORT.md", folder / "estimate.json"):
            previous = path.read_bytes()
            path.write_text("{}")
            self.invalid(folder)
            path.unlink()
            self.invalid(folder)
            path.write_bytes(previous)

    def test_journal_and_configuration_drift(self):
        folder = self.run_folder()
        path = folder / "events.jsonl"
        original = path.read_bytes()
        for corrupt in (original.replace(b'"raw_model_answer":"A"', b'"raw_model_answer":"B"'),
                        b"\n".join(original.splitlines()[:-1]), original + b'{"missing":"DO_NOT_LEAK'):
            path.write_bytes(corrupt)
            self.invalid(folder)
            self.assertEqual(path.read_bytes(), corrupt)
        path.write_bytes(original)
        manifest = folder / "run.json"
        # The earlier format had no journal checksum. Keep verifying rows.
        change_json(manifest, lambda d: (d.pop("journal_sha256", None), d.pop("journal_event_count", None)))
        self.verified(folder)
        path.write_bytes(original.replace(b'"raw_model_answer":"A"', b'"raw_model_answer":"B"'))
        self.invalid(folder)
        path.write_bytes(original)
        change_json(manifest, lambda d: d["configuration"].update(base_url="DO_NOT_LEAK"))
        self.invalid(folder)

    def test_unsafe_and_legacy_runs_fail_without_disclosing_contents(self):
        folder = self.run_folder()
        source = folder / "score.json"
        os.link(source, folder / "other.json")
        self.invalid(folder)
        with tempfile.TemporaryDirectory() as empty:
            self.assertIn("legacy", verify_run(Path(empty))["errors"][0])

    def test_all_aggregations_and_weighting_methods(self):
        # The three trial accuracies are 1, 1/3 and 1/3. Only two questions
        # pass a majority of trials. All baselines are correct.
        q = pd.concat([questions().assign(question_id=str(i), subject="Math" if i else "Logic")
                       for i in range(3)])
        data = []
        for index in range(3):
            first, second = variants().to_dict("records")
            data.append(dict(first, question_id=str(index)))
            for slot in (1, 2, 3):
                data.append(dict(second, question_id=str(index), distorted_question=f"Find two plus two{'!' * slot}"))
        for method, weight in (("trial_median", "uniform"), ("mean", "severity"), ("question_median", "uniform")):
            with self.subTest(method=method):
                project = self.kernel.create_project(q, method, "test", [0, 1], 3, provider="python",
                                                     scoring={"aggregation": method, "weighting": weight,
                                                              "answer_policy": "strict"})
                self.kernel.save_variants(project, pd.DataFrame(data))
                self.kernel.review_variants(project, reviewer="Fixture", reason="Fixed arithmetic")
                replies = iter("BBBA" "BBAB" "BBAA")
                output = self.kernel.evaluate(project, answer_fn=lambda *args: next(replies))
                result = self.verified(output["score"].parent)
                self.assertAlmostEqual(result["score"], read(output["score"])["chameleon_score"])
                level = {"trial_median": 1/3, "question_median": 2/3, "mean": 5/9}[method]
                multiplier = math.exp(2) if weight == "severity" else 1
                self.assertAlmostEqual(result["score"], (1 + multiplier * level) / (1 + multiplier) * 100)
                directory = output["score"].parent
                for path in (output["score"], directory / "final_report" / "score.json"):
                    change_json(path, lambda s: s.update(confidence_interval_95=[55.0, 99.0]))
                self.invalid(directory)

    def test_reference_answers_remain_literal(self):
        q = pd.DataFrame([{"question_id": "001", "question_type": "reference_answer", "question": "Code?",
                           "answer_options": "{}", "correct_answer": "001"}])
        project = self.kernel.create_project(q, "literal", "fixture", [0, 1], 1, provider="python")
        rows = [{"question_id": "001", "question_type": "reference_answer", "question_text": "Code?",
                 "distorted_question": prompt, "options_json": "{}", "answer": "001", "miu": mu}
                for mu, prompt in ((0, "Code?"), (1, "Give the code."))]
        self.kernel.save_variants(project, pd.DataFrame(rows))
        self.kernel.review_variants(project, reviewer="Fixture", reason="Same code")
        replies = iter(["  001\n", "1"])
        directory = self.kernel.evaluate(project, answer_fn=lambda *args: next(replies))["score"].parent
        self.assertEqual(self.verified(directory)["score"], 50)
        change_csv(directory / "results.csv", lambda rows: rows[0].update(raw_model_answer="1"))
        self.invalid(directory)


class MediaVerificationTests(unittest.TestCase):
    setUp = journals.DurableMediaTests.setUp
    numeric_asset = journals.DurableMediaTests.numeric_asset
    numeric_project = journals.DurableMediaTests.numeric_project
    approve = journals.DurableMediaTests.approve

    def test_table_provenance(self):
        project = self.numeric_project()
        self.approve(project)
        folder = self.kernel.evaluate(project, answer_fn=lambda *args: "A")["score"].parent
        result = verify_run(folder)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["score"], 100)
        paths = (folder / "score.json", folder / "final_report" / "score.json")
        original = paths[0].read_bytes()
        for path in paths:
            change_json(path, lambda score: score["run_metadata"].update(input_representation="other"))
        self.assertFalse(verify_run(folder)["ok"])
        for path in paths:
            path.write_bytes(original)
        change_csv(folder / "results.csv", lambda rows: rows[1].update(asset_sha256="a" * 64))
        self.assertFalse(verify_run(folder)["ok"])
