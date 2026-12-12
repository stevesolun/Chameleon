"""The real-model workflow must exercise the packaged application and all journeys."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import chameleon
from scripts import check_release


class ReleaseGateTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "result.xml"

    def test_junit_requires_every_journey_without_skips(self):
        for name, required in check_release.REQUIRED.items():
            with self.subTest(suite=name):
                root = ET.Element("testsuites")
                suite = ET.SubElement(root, "testsuite")
                for test in required:
                    ET.SubElement(suite, "testcase", name=test)
                tree = ET.ElementTree(root)
                tree.write(self.path)
                self.assertEqual(check_release.check_junit(name, self.path)["passed"], len(required))
                for status in ("skipped", "error", "failure"):
                    marker = ET.SubElement(suite[0], status)
                    tree.write(self.path)
                    with self.assertRaisesRegex(ValueError, "skipped or failed"):
                        check_release.check_junit(name, self.path)
                    suite[0].remove(marker)
                suite.remove(suite[0])
                tree.write(self.path)
                with self.assertRaisesRegex(ValueError, "missing"):
                    check_release.check_junit(name, self.path)

    def test_wheel_digest_and_import_must_match_the_install(self):
        wheel = self.path.with_suffix(".whl")
        wheel.write_bytes(b"fixture")
        sha = hashlib.sha256(wheel.read_bytes()).hexdigest()
        with patch.object(check_release.metadata, "distribution") as distribution:
            package = distribution.return_value
            package.version = chameleon.__version__
            package.read_text.return_value = json.dumps({"archive_info": {"hashes": {"sha256": sha}}})
            package.locate_file.return_value = Path(chameleon.__file__)
            self.assertEqual(check_release.check_wheel(wheel)["sha256"], sha)
            package.locate_file.return_value = self.path.parent / "other/__init__.py"
            with self.assertRaisesRegex(ValueError, "Imported code"):
                check_release.check_wheel(wheel)
            package.locate_file.return_value = Path(chameleon.__file__)
            wheel.write_bytes(b"other build")
            with self.assertRaisesRegex(ValueError, "built wheel"):
                check_release.check_wheel(wheel)
            package.read_text.return_value = None
            with self.assertRaisesRegex(ValueError, "built wheel"):
                check_release.check_wheel(wheel)
