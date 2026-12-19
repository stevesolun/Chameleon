"""The CLI should guide users through the same supported inputs as the dashboard."""

from contextlib import redirect_stderr
from io import StringIO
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
