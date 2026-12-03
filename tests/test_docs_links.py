"""Document checker distinguishes broken links from unverified network access."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError


spec = importlib.util.spec_from_file_location("check_docs", Path(__file__).parents[1] / "scripts/check_docs.py")
check_docs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_docs)


class DocumentLinkTests(unittest.TestCase):
    def test_local_file_anchor_and_screenshot_failures_are_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "docs").mkdir()
            (root / "docs/guide.md").write_text("# Guide\n## My settings\n", encoding="utf-8")
            (root / "bad.png").write_text("not an image")
            (root / "README.md").write_text(
                "[Good](docs/guide.md#my-settings)\n[Bad](docs/guide.md#absent)\n"
                "![Broken](bad.png)\n[Gone](missing.md)\n"
                "```sh\n[Example](not-a-real-link)\n```\n", encoding="utf-8")
            rows = check_docs.local_links(root)
            self.assertEqual([r["status"] for r in rows], ["passed", "failed", "failed", "failed"])

    def test_rate_limits_and_network_failures_are_not_marked_successful(self):
        for code, expected in [(404, "failed"), (410, "failed"), (429, "unverified"), (403, "unverified")]:
            with self.subTest(code=code), patch.object(check_docs, "urlopen", side_effect=HTTPError("https://example.org", code, "", {}, None)):
                self.assertEqual(check_docs.check_external("https://example.org")["status"], expected)
        with patch.object(check_docs, "urlopen", side_effect=URLError("unavailable")):
            self.assertEqual(check_docs.check_external("https://example.org")["status"], "unverified")


if __name__ == "__main__":
    unittest.main()
