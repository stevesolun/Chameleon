"""Release regressions across source integrity, review, inference and reports.

These deterministic checks complement the live-model journey. They never claim
that a Python fixture is real model inference or semantic review automation.
"""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from chameleon.benchmark import summarize_results
from chameleon.kernel import BenchmarkKernel
from chameleon.media.assets import sha256_file
from chameleon.media.transforms import transform_asset, validate_asset


class ReleaseInvariantTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.kernel = BenchmarkKernel(self.root / "projects")

    def numeric_asset(self):
        path = self.root / "measurements.csv"
        path.write_text("time,temperature\n0,20\n1,21\n2,22\n", encoding="utf-8")
        return path

    def numeric_project(self):
        originals = pd.DataFrame([{
            "question_id": "001", "question": "How many temperature samples are recorded?",
            "answer_options": '{"A":"Three","B":"Four"}', "correct_answer": "A",
            "asset_path": str(self.numeric_asset()), "subject": "Measurements",
            "invariants": "There are exactly three samples; perturbations retain all rows.",
        }])
        project = self.kernel.create_project(
            originals, "measurements", "fixture-target", [0, .5, 1], variants=1, modality="time_series",
            provider="python", experiment={"axis": "media", "transform": "jitter", "seed": 7},
        )
        self.assertEqual(self.kernel.generate_variants(project)["status"], "complete")
        return project

    def partial_text_project(self):
        originals = pd.DataFrame([{
            "question_id": qid, "question": question,
            "answer_options": json.dumps({"A": correct, "B": wrong}), "correct_answer": "A",
        } for qid, question, correct, wrong in (
            ("001", "What is 2 plus 2?", "4", "5"),
            ("002", "What is 1 plus 2?", "3", "4"),
            ("003", "What is 3 plus 3?", "6", "7"),
        )])
        project = self.kernel.create_project(originals, "partial", "fixture-generator", [0, .5, 1], variants=1,
                                            provider="openai-compatible", base_url="http://localhost:1234/v1")
        from chameleon.models.providers import TargetAdapter
        # Two valid stems, four slots exhausted after three rejected responses.
        replies = ["Calculate 2 plus 2."] + [""] * 6 + ["Find the sum of 1 and 2."] + [""] * 6
        adapter = TargetAdapter({}, complete_fn=Mock(side_effect=replies))
        with patch("chameleon.distortion.generator.create_target_adapter", return_value=adapter):
            result = self.kernel.generate_variants(project)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["incomplete"], 4)
        return project

    def approve(self, project):
        # This known fixture's task is a row count. Verify it before recording
        # the test's explicit review decision, rather than trusting a status flag.
        for path in self.kernel.load_variants(project).asset_path:
            self.assertEqual(len(pd.read_csv(project.project_dir / path)), 3)
        return self.kernel.review_variants(
            project, reviewer="Release fixture row-count check",
            reason="Opened every asset and verified exactly three retained sample rows.",
        )

    def test_numeric_import_rejects_blank_headers_before_pandas_renames_them(self):
        source = self.root / "bad.csv"
        for header in ("time,", "time, ", "time,temperature,"):
            with self.subTest(header=header):
                source.write_text(header + "\n0,1,2\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "nonempty and unique"):
                    validate_asset(source, "time_series")

    def test_numeric_import_rejects_ragged_rows_before_pandas_infers_an_index(self):
        source = self.root / "bad.csv"
        for row in ("0,20,999", "0", ""):
            with self.subTest(row=row):
                source.write_text("time,temperature\n" + row + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "matching its header"):
                    validate_asset(source, "sensor")

    def test_numeric_import_rejects_unclosed_csv_quoting(self):
        source = self.root / "bad.csv"
        source.write_text('time,temperature\n"0,20\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "valid CSV"):
            validate_asset(source, "time_series")

    def test_transform_cannot_overwrite_its_original_file(self):
        source = self.numeric_asset()
        original = source.read_bytes()
        with self.assertRaisesRegex(ValueError, "original asset must remain unchanged"):
            transform_asset(source, source, "time_series", "jitter", 1, 7)
        self.assertEqual(source.read_bytes(), original)

    def test_transform_cannot_overwrite_original_through_a_hardlink(self):
        source, alias = self.numeric_asset(), self.root / "alias.csv"
        try:
            os.link(source, alias)
        except OSError as exc:
            self.skipTest(f"Hard links unavailable: {type(exc).__name__}")
        original = source.read_bytes()
        with self.assertRaisesRegex(ValueError, "original asset must remain unchanged"):
            transform_asset(source, alias, "sensor", "jitter", 1, 7)
        self.assertEqual(source.read_bytes(), original)
        self.assertEqual(alias.read_bytes(), original)

    def test_unreviewed_or_rejected_media_never_reaches_target(self):
        project = self.numeric_project()
        calls = []

        def target(*args):
            calls.append(args)
            return "A"

        with self.assertRaisesRegex(ValueError, "Approve"):
            self.kernel.evaluate(project, answer_fn=target)
        self.assertEqual(calls, [])
        self.approve(project)
        variant_id = self.kernel.load_variants(project).query("miu == 1").distortion_id.iloc[0]
        self.kernel.review_variants(project, reviewer="Fixture reviewer", reason="Rejection path check",
                                    approved=False, distortion_ids=[variant_id])
        for require_review in (True, False):
            with self.subTest(require_review=require_review), self.assertRaisesRegex(ValueError, "Approve"):
                self.kernel.evaluate(project, answer_fn=target, require_review=require_review)
        self.assertEqual(calls, [])

    def test_stale_review_after_tampered_media_is_rejected_before_any_request(self):
        project = self.numeric_project()
        self.approve(project)
        rows = self.kernel.load_variants(project)
        index = rows.index[rows.miu.eq(1)][0]
        asset = project.project_dir / rows.loc[index, "asset_path"]
        changed = pd.read_csv(asset)
        changed.loc[0, "temperature"] += 1
        changed.to_csv(asset, index=False)
        # Even an editor who updates the asset digest cannot reuse approval of
        # different bytes. The reviewer fingerprint must bind to the new input.
        rows.loc[index, "asset_sha256"] = sha256_file(asset)
        rows.to_csv(project.distorted_data_dir / "distortions_complete.csv", index=False)
        calls = []
        with self.assertRaisesRegex(ValueError, "changed input"):
            self.kernel.evaluate(project, answer_fn=lambda *args: calls.append(args) or "A")
        self.assertEqual(calls, [])

    def test_media_transport_failure_withholds_score_and_redacts_diagnostics(self):
        project = self.numeric_project()
        self.approve(project)
        calls = []

        def target(question, choices, assets):
            self.assertEqual(question, "How many temperature samples are recorded?")
            self.assertEqual(choices, {"A": "Three", "B": "Four"})
            self.assertEqual(len(assets), 1)
            self.assertEqual(len(pd.read_csv(assets[0])), 3)
            calls.append(assets[0])
            if len(calls) == 2:
                raise TimeoutError("Authorization: SECRET-RELEASE-FIXTURE")
            return "A"

        output = self.kernel.evaluate(project, answer_fn=target)
        score = json.loads(output["score"].read_text(encoding="utf-8"))
        self.assertEqual(len(calls), 2)
        self.assertEqual(score["coverage"]["completed"], 1)
        self.assertEqual(score["status"], "incomplete")
        self.assertIsNone(score["chameleon_score"])
        failures = pd.read_csv(output["failures"])
        self.assertEqual(failures.evaluation_error.fillna("").tolist(), ["TimeoutError", ""])
        self.assertEqual(failures.failure_type.tolist(), ["request_failed_or_missing"] * 2)
        for path in output.values():
            self.assertNotIn("SECRET-RELEASE-FIXTURE", path.read_text(encoding="utf-8"))

    def test_each_media_run_makes_fresh_requests_and_retains_previous_evidence(self):
        project = self.numeric_project()
        self.approve(project)
        calls = []

        def target(*args):
            calls.append(args)
            return "A" if len(calls) <= 3 else "B"

        first = self.kernel.evaluate(project, answer_fn=target)
        first_bytes = {name: path.read_bytes() for name, path in first.items()}
        second = self.kernel.evaluate(project, answer_fn=target)
        self.assertEqual(len(calls), 6)
        self.assertNotEqual(first["score"].parent, second["score"].parent)
        self.assertEqual(json.loads(first["score"].read_text(encoding="utf-8"))["chameleon_score"], 100)
        self.assertEqual(json.loads(second["score"].read_text(encoding="utf-8"))["chameleon_score"], 0)
        self.assertEqual(first_bytes, {name: path.read_bytes() for name, path in first.items()})
        self.assertEqual(self.kernel.latest_report(project), second["score"].parent)

    def test_score_and_fingerprints_are_invariant_to_saved_row_order(self):
        project = self.numeric_project()
        self.approve(project)
        count = 0

        def target(*args):
            nonlocal count
            count += 1
            return "B" if count == 2 else "A"

        output = self.kernel.evaluate(project, answer_fn=target)
        rows = pd.read_csv(output["results"], keep_default_na=False, dtype={"question_id": str})
        expected = summarize_results(rows, bootstrap_samples=100)
        actual = summarize_results(rows.sample(frac=1, random_state=13), bootstrap_samples=100)
        self.assertEqual(actual, expected)

    def test_edited_wording_clears_stale_generator_attribution_only_on_changed_rows(self):
        originals = pd.DataFrame([{
            "question_id": "001", "question": "What is 2 plus 2?",
            "answer_options": '{"A":"4","B":"5"}', "correct_answer": "A",
        }])
        project = self.kernel.create_project(originals, "attribution", "fixture-target", [0, .5, 1], variants=1, provider="python")
        rows = pd.DataFrame([{
            "question_id": "001", "question_text": "What is 2 plus 2?", "options_json": '{"A":"4","B":"5"}',
            "answer": "A", "miu": mu, "distortion_id": f"001-{mu}",
            "distorted_question": text, "generator_provider": "fixture-generator" if mu else "",
            "generator_model": "initial-generator" if mu else "", "generation_error": "" if mu else "",
        } for mu, text in ((0, "What is 2 plus 2?"), (.5, "What is the sum of 2 and 2?"), (1, "Calculate 2 plus 2."))])
        self.kernel.save_variants(project, rows)
        reviewed = self.kernel.review_variants(project, reviewer="Fixture checker", reason="Equivalent arithmetic.")
        changed = reviewed.copy()
        changed.loc[changed.miu.eq(.5), "distorted_question"] = "Find the sum of 2 and 2."
        changed.loc[changed.miu.eq(.5), "generation_error"] = "stale generator failure"
        # Changing the slot ID at the same time must not preserve attribution.
        changed.loc[changed.miu.eq(.5), "distortion_id"] = "edited-slot"
        saved = self.kernel.save_variants(project, changed)
        edited, untouched = saved[saved.miu.eq(.5)].iloc[0], saved[saved.miu.eq(1)].iloc[0]
        self.assertEqual(edited.question_origin, "edited_input")
        self.assertEqual((edited.generator_provider, edited.generator_model, edited.generation_error), ("", "", ""))
        self.assertEqual(edited.semantic_review, "unreviewed")
        self.assertEqual((untouched.generator_provider, untouched.generator_model, untouched.semantic_review),
                         ("fixture-generator", "initial-generator", "approved"))
        self.kernel.review_variants(project, reviewer="Fixture checker", reason="Reviewed the edited arithmetic.",
                                    distortion_ids=["edited-slot"])
        output = self.kernel.evaluate(project, answer_fn=lambda *args: "A")
        score = json.loads(output["score"].read_text(encoding="utf-8"))
        self.assertEqual(score["experimental_design"]["question_origins"]["edited_input"], 1)
        exported = pd.read_csv(output["results"], keep_default_na=False)
        self.assertEqual(exported.loc[exported.miu.eq(.5), "generator_model"].iloc[0], "")
        self.assertEqual(exported.loc[exported.miu.eq(1), "generator_model"].iloc[0], "initial-generator")
        from chameleon.cli.reporting import render_report
        for report in (output["report"].read_text(encoding="utf-8"), render_report(output["report"].parent)):
            self.assertIn("Reviewer-approved variants: 2 / 2", report)
            self.assertNotIn("Human-approved", report)

    def test_edited_media_question_replaces_generator_claim_with_edit_provenance(self):
        originals = pd.DataFrame([{
            "question_id": "001", "question": "How many samples are recorded?",
            "answer_options": '{"A":"Three","B":"Four"}', "correct_answer": "A",
            "asset_path": str(self.numeric_asset()), "invariants": "Exactly three sample rows remain.",
        }])
        project = self.kernel.create_project(originals, "media-edit", "fixture-target", [0, 1], variants=1,
                                            modality="sensor", experiment={"axis": "joint", "transform": "jitter"})

        class Rewriter:
            def complete(self, messages):
                return "What is the count of recorded samples?"

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

        with patch("chameleon.models.providers.create_target_adapter", return_value=Rewriter()):
            self.assertEqual(self.kernel.generate_variants(project, model="fixture-generator")["status"], "complete")
        self.approve(project)
        rows = self.kernel.load_variants(project)
        before = json.loads(rows.loc[rows.miu.eq(1), "provenance_json"].iloc[0])
        original_transform = next(record for record in before if record["name"] == "jitter")
        self.assertTrue(any(record.get("model") == "fixture-generator" for record in before))
        rows.loc[rows.miu.eq(1), "distorted_question"] = "Count the samples recorded in this table."
        saved = self.kernel.save_variants(project, rows)
        variant = saved[saved.miu.eq(1)].iloc[0]
        provenance = json.loads(variant.provenance_json)
        edit = next(record for record in provenance if record["name"] == "question_rewrite")
        self.assertEqual(edit["method"], "edited_input")
        self.assertNotIn("model", edit)
        self.assertNotIn("provider", edit)
        self.assertIn(original_transform, provenance)
        self.assertEqual(variant.semantic_review, "unreviewed")
        self.assertEqual(variant.question_origin, "edited_input")
        self.kernel.validate_variants(project, saved)
        self.approve(project)
        output = self.kernel.evaluate(project, answer_fn=lambda *args: "A")
        self.assertIn("edited\\_input", output["report"].read_text(encoding="utf-8"))

    def test_partial_generation_can_be_repaired_one_slot_at_a_time_before_review(self):
        project = self.partial_text_project()
        rows = self.kernel.load_variants(project)
        selected = rows[rows.question_id.eq("003")].copy()
        selected.loc[selected.miu.eq(.5), "distorted_question"] = "Find the sum of 3 and 3."
        saved = self.kernel.save_variants(project, selected, question_ids=["003"], allow_incomplete=True)
        self.assertEqual(int(saved.distorted_question.eq("").sum()), 3)
        self.assertEqual(saved.loc[saved.question_id.eq("003") & saved.miu.eq(.5), "distorted_question"].iloc[0],
                         "Find the sum of 3 and 3.")
        before = (project.distorted_data_dir / "distortions_complete.csv").read_bytes()
        with self.assertRaisesRegex(ValueError, "Fill every missing rewrite"):
            self.kernel.save_variants(project, saved)
        with self.assertRaisesRegex(ValueError, "Fill every missing rewrite"):
            self.kernel.review_variants(project, reviewer="Fixture checker", reason="Arithmetic verified",
                                        question_ids=["003"])
        calls = []
        for require_review in (True, False):
            with self.subTest(require_review=require_review), self.assertRaisesRegex(ValueError, "Fill every missing rewrite"):
                self.kernel.evaluate(project, answer_fn=lambda *args: calls.append(args) or "A", require_review=require_review)
        self.assertEqual(calls, [])
        self.assertEqual((project.distorted_data_dir / "distortions_complete.csv").read_bytes(), before)
        for qid, mu, wording in (
            ("003", 1, "Calculate 3 plus 3."),
            ("001", 1, "What is the sum of 2 and 2?"),
            ("002", .5, "Calculate 1 plus 2."),
        ):
            selected = self.kernel.load_variants(project).query("question_id == @qid").copy()
            selected.loc[selected.miu.eq(mu), "distorted_question"] = wording
            self.kernel.save_variants(project, selected, question_ids=[qid], allow_incomplete=True)
            self.kernel.review_variants(project, reviewer="Fixture checker", reason="Same operands and addition task.",
                                        question_ids=[qid])
        completed = self.kernel.load_variants(project)
        self.assertFalse(completed.distorted_question.eq("").any())
        self.assertEqual(int(completed.semantic_review.eq("approved").sum()), 6)
        self.assertEqual(int(completed.question_origin.eq("edited_input").sum()), 4)
        output = self.kernel.evaluate(project, answer_fn=lambda *args: calls.append(args) or "A")
        self.assertEqual(len(calls), 9)
        self.assertEqual(json.loads(output["score"].read_text(encoding="utf-8"))["chameleon_score"], 100)

    def test_draft_saving_never_relaxes_source_or_grid_invariants(self):
        project = self.partial_text_project()
        rows = self.kernel.load_variants(project)
        path = project.distorted_data_dir / "distortions_complete.csv"
        before = path.read_bytes()
        mutations = {
            "baseline": ("distorted_question", "", rows.miu.eq(0)),
            "answer": ("answer", "B", rows.question_id.eq("003")),
            "options": ("options_json", '{"A":"99","B":"7"}', rows.question_id.eq("003")),
            "original": ("question_text", "Changed original", rows.question_id.eq("003")),
            "question_id": ("question_id", "unknown", rows.question_id.eq("003")),
            "grid": ("miu", .7, rows.question_id.eq("003") & rows.miu.eq(.5)),
        }
        for label, (column, value, mask) in mutations.items():
            changed = rows.copy()
            changed.loc[mask, column] = value
            with self.subTest(label=label), self.assertRaises(ValueError):
                self.kernel.save_variants(project, changed, allow_incomplete=True)
            self.assertEqual(path.read_bytes(), before)
        for malformed in (rows.iloc[:-1], pd.concat([rows, rows.iloc[[1]]], ignore_index=True)):
            with self.assertRaises(ValueError):
                self.kernel.save_variants(project, malformed, allow_incomplete=True)
            self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
