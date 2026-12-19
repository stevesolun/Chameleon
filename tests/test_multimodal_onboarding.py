"""The CLI should guide users through the same supported inputs as the dashboard."""

from contextlib import redirect_stderr
from io import StringIO
import json
import sys
import unittest
from unittest.mock import patch

from chameleon.media import server
from tests import test_cli_journeys as fixtures


class MultimodalOnboardingTests(unittest.TestCase):
    setUp = fixtures.CliJourneyTests.setUp
    invoke = fixtures.CliJourneyTests.invoke
    ok = fixtures.CliJourneyTests.ok
    media_questions = fixtures.CliJourneyTests.media_questions

    def test_help_lists_only_executable_modalities(self):
        expected = {item["id"] for item in self.kernel.list_modules()}
        for command in ("init", "validate"):
            with self.subTest(command=command):
                choices = self.ok(command, "--help").split("--modality {", 1)[1].split("}", 1)[0]
                self.assertEqual(set("".join(choices.split()).split(",")), expected)

    def test_audio_next_steps_put_review_before_evaluation(self):
        with patch("socket.socket.connect", side_effect=AssertionError("Unexpected network access")):
            setup = self.ok(*self.media_questions(), "--local-server", "media")
            self.assertLess(setup.index("chameleon distort"), setup.index("chameleon review"))
            self.assertLess(setup.index("chameleon review"), setup.index("chameleon evaluate"))
            self.assertIn("--approve", setup)
            self.assertNotIn("Paraphrase generation", self.ok("doctor", "-p", "run"))
            listing = self.ok("list")
            self.assertIn("Local transform: gain", listing)
            self.assertNotIn("Type: API", listing)
            code, _, error = self.invoke("evaluate", "-p", "run")
            self.assertEqual(code, 1)
            self.assertNotIn("paraphrase", error.lower())
            self.assertIn("chameleon review", error)

    def test_media_server_missing_dependencies_show_installable_package(self):
        error = StringIO()
        with patch.object(sys, "argv", ["server", "--modality", "audio"]), \
                patch.dict(sys.modules, {"aiohttp": None}), redirect_stderr(error), self.assertRaises(SystemExit):
            server.main()
        self.assertIn('python -m pip install "chameleon-eval[ui,local-media]"', error.getvalue())

    def test_text_cannot_silently_discard_media_or_break_blank_column_exports(self):
        self.media_questions()
        source = self.root / "audio.json"
        setup = ("init", "--name", "run", "--data", str(source), "--model", "text-model", "--yes")
        for args in (("validate", "--data", str(source)), setup, (*setup, "--evaluation-mode", "batch")):
            with self.subTest(args=args):
                code, _, error = self.invoke(*args)
                self.assertEqual(code, 1)
                self.assertIn("asset_path", error)
                self.assertFalse((self.projects / "run").exists())
        rows = json.loads(source.read_text())
        rows[0]["asset_path"] = "  "
        source.write_text(json.dumps(rows))
        self.ok(*setup)
        self.ok("validate", "-p", "run")
        exported = json.loads(self.ok("questions", "-p", "run", "--json"))
        self.assertEqual(exported["questions"][0]["correct_answer"], "A")

    def test_validate_decodes_the_selected_input_and_uses_saved_numeric_time_column(self):
        self.media_questions()
        source = self.root / "audio.json"
        self.ok("validate", "--data", str(source), "--modality", "audio")
        rows = json.loads(source.read_text())
        rows[0]["asset_path"] = "values.csv"
        source.write_text(json.dumps(rows))
        (self.root / "values.csv").write_text("step,volts\n0,3\n1,8\n")
        code, _, error = self.invoke("validate", "--data", str(source), "--modality", "audio")
        self.assertEqual(code, 1)
        self.assertIn("WAV", error)
        for kind in ("time_series", "sensor"):
            flags = ("--data", str(source), "--modality", kind)
            self.assertEqual(self.invoke("validate", *flags)[0], 1)
            self.ok("validate", *flags, "--time-column", "step")
            self.ok("init", "--name", kind, "--model", "text-model", *flags, "--yes",
                    "--parameters", '{"time_column":"step"}')
            self.ok("validate", "-p", kind)

    def test_missing_video_tools_give_a_clean_input_error(self):
        self.media_questions()
        source = self.root / "audio.json"
        rows = json.loads(source.read_text())
        rows[0]["asset_path"] = "clip.mp4"
        source.write_text(json.dumps(rows))
        (self.root / "clip.mp4").write_bytes(b"video")
        flags = ("--data", str(source), "--modality", "video")
        with patch("shutil.which", return_value=None):
            for command in (("validate",), ("init", "--name", "run", "--local-server", "media", "--yes")):
                code, _, error = self.invoke(*command, *flags)
                self.assertEqual(code, 1)
                self.assertIn("ffprobe", error.lower())
                self.assertFalse((self.projects / "run").exists())

    def test_unsupported_media_provider_rejected_before_creation_or_edit(self):
        args = self.media_questions()
        with patch("socket.socket.connect", side_effect=AssertionError("Unexpected network access")):
            code, _, error = self.invoke(*args, "--provider", "anthropic", "--model", "test")
            self.assertEqual(code, 1)
            self.assertIn("does not implement audio", error)
            self.assertFalse((self.projects / "run").exists())
            self.ok(*args, "--local-server", "media")
            before = self.ok("settings", "-p", "run", "--json")
            code, _, error = self.invoke("settings", "-p", "run", "--target-provider", "anthropic",
                                         "--target-model", "test")
            self.assertEqual(code, 1)
            self.assertIn("does not implement audio", error)
            self.assertEqual(self.ok("settings", "-p", "run", "--json"), before)
