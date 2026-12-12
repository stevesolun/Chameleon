"""User-facing verification over the same on-disk CLI and dashboard runs."""

import json
import os
import unittest
from unittest.mock import MagicMock, patch

from chameleon.ui import _show_run_accounting, _show_saved_score, _verify_saved_run
from tests import test_cli_release as fixtures


class VerificationJourneyTests(unittest.TestCase):
    setUp = fixtures.CliReleaseTests.setUp
    invoke = fixtures.CliReleaseTests.invoke
    ok = fixtures.CliReleaseTests.ok
    create = fixtures.CliReleaseTests.create
    generate = fixtures.CliReleaseTests.generate
    approve = fixtures.CliReleaseTests.approve
    evaluate = fixtures.CliReleaseTests.evaluate

    def prepared(self):
        project = self.create()
        (code, _, errors), _ = self.generate()
        self.assertEqual(code, 0, errors)
        self.approve()
        (code, _, errors), _ = self.evaluate()
        self.assertEqual(code, 0, errors)
        return self.kernel.latest_report(project)

    def test_selected_and_default_report_are_checked_without_inference_or_writes(self):
        directory = self.prepared()
        original = {p.name: p.read_bytes() for p in directory.iterdir() if p.is_file()}
        with patch("chameleon.evaluation.direct.create_target_adapter", side_effect=AssertionError("Unexpected inference")):
            result = json.loads(self.ok("verify", "-p", "run", "--json"))
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["run_id"], directory.name)
            self.assertEqual(result["rows"], 3)
            self.assertEqual(result["completed"], 3)
            self.assertAlmostEqual(result["score"], 200 / 3)
            terminal = self.ok("verify", "-p", "run", "--run", directory.name)
            self.assertIn("Run evidence verified.", terminal)
            self.assertIn("66.67 / 100", terminal)
            st = MagicMock()
            st.button.return_value = True
            _verify_saved_run(st, directory)
            st.success.assert_called_once_with("Run evidence verified.")
            self.assertIn("66.67 / 100", st.write.call_args.args[0])
        self.assertEqual(original, {p.name: p.read_bytes() for p in directory.iterdir() if p.is_file()})

    def test_modified_evidence_fails_in_both_interfaces(self):
        directory = self.prepared()
        path = directory / "score.json"
        score = json.loads(path.read_text(encoding="utf-8"))
        score["chameleon_score"] = 100.0
        path.write_text(json.dumps(score), encoding="utf-8")
        code, result, errors = self.invoke("verify", "-p", "run", "--run", directory.name, "--json")
        self.assertEqual(code, 1)
        self.assertFalse(errors)
        self.assertFalse(json.loads(result)["ok"])
        self.assertTrue(json.loads(result)["errors"])
        st = MagicMock()
        st.button.return_value = True
        _verify_saved_run(st, directory)
        st.error.assert_called_once()
        st.success.assert_not_called()
        st.text.assert_any_call(json.loads(result)["errors"][0])

    def test_no_report_and_invalid_run_do_not_fall_back_to_other_runs(self):
        self.create()
        for args in ([], ["--run", "missing"], ["--run", "../outside"]):
            code, result, _ = self.invoke("verify", "-p", "run", "--json", *args)
            self.assertEqual(code, 1)
            self.assertFalse(json.loads(result)["ok"])
            self.assertTrue(json.loads(result)["errors"])

    def test_damaged_accounting_files_still_allow_verification_and_other_sections(self):
        directory = self.prepared()
        project = self.kernel.load_project("run")
        for name, content in (("run.json", b"{"), ("run.json", b"[]"), ("events.jsonl", b"null\n"),
                              ("estimate.json", b"{"), ("estimate.json", b"false")):
            with self.subTest(name=name, content=content):
                path = directory / name
                original = path.read_bytes()
                path.write_bytes(content)
                try:
                    st = MagicMock()
                    _show_run_accounting(st, self.kernel, project, directory)
                    st.warning.assert_called_once()
                    self.assertIn(name, st.warning.call_args.args[0])
                    if name == "estimate.json":
                        st.json.assert_not_called()
                        st.subheader.assert_called_once_with("Usage and cost")
                    else:
                        st.json.assert_called_once()
                    st.button.return_value = True
                    _verify_saved_run(st, directory)
                    st.error.assert_called_once()
                    self.assertEqual(path.read_bytes(), content)
                finally:
                    path.write_bytes(original)

    def test_malformed_nested_score_does_not_disable_run_accounting(self):
        directory = self.prepared()
        (directory / "score.json").write_text('{"coverage": null}', encoding="utf-8")
        st = MagicMock()
        st.columns.return_value = [MagicMock() for _ in range(4)]
        _show_saved_score(st, directory)
        st.error.assert_called_once()
        _show_run_accounting(st, self.kernel, self.kernel.load_project("run"), directory)
        st.subheader.assert_called_with("Usage and cost")

    def test_linked_quote_is_not_shown(self):
        directory = self.prepared()
        project = self.kernel.load_project("run")
        quote = directory / "estimate.json"
        quote.unlink()
        os.link(self.source, quote)
        st = MagicMock()
        _show_run_accounting(st, self.kernel, project, directory)
        st.json.assert_not_called()
        self.assertTrue(any("estimate.json" in call.args[0] for call in st.warning.call_args_list))

    def test_no_automatic_verification_and_no_claim_of_completion_for_paused_run(self):
        st = MagicMock()
        st.button.return_value = False
        with patch("chameleon.verification.verify_run") as verify:
            _verify_saved_run(st, self.root)
            verify.assert_not_called()
            verify.return_value = {"ok": True, "run_id": "test", "status": "paused", "completed": 1,
                                   "rows": 5, "score": None, "errors": [], "checks": ["Run configuration"]}
            st.button.return_value = True
            _verify_saved_run(st, self.root)
            self.assertIn("Score withheld", st.write.call_args.args[0])
