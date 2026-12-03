"""A transient public catalog timeout must not hide evidence or stale prices."""

import unittest
from unittest.mock import patch

from scripts.check_pricing import refresh_catalog


class PricingProbeTests(unittest.TestCase):
    def test_timeout_then_success_retains_both_attempts(self):
        timeout = {"data": {}, "refresh_error": "TimeoutError", "stale": True}
        success = {"data": {"data": [{"id": "fixture"}]}, "refresh_error": None, "stale": False}
        with patch("scripts.check_pricing.load_catalog", side_effect=[timeout, success]) as load, patch("scripts.check_pricing.time.sleep") as wait:
            catalog, attempts = refresh_catalog("openrouter", "/fixture/cache")
        self.assertEqual(catalog, success)
        self.assertEqual([row["refresh_error"] for row in attempts], ["TimeoutError", None])
        self.assertEqual(load.call_count, 2)
        wait.assert_called_once_with(1)

    def test_cached_data_after_repeated_failure_is_not_success(self):
        stale = {"data": {"fixture": {}}, "refresh_error": "TimeoutError", "stale": True}
        with patch("scripts.check_pricing.load_catalog", return_value=stale) as load, patch("scripts.check_pricing.time.sleep") as wait:
            catalog, attempts = refresh_catalog("litellm", "/fixture/cache")
        self.assertEqual(load.call_count, 3)
        self.assertEqual(wait.call_count, 2)
        self.assertEqual(len(attempts), 3)
        self.assertEqual(catalog["refresh_error"], "TimeoutError")
        self.assertTrue(catalog["stale"])


if __name__ == "__main__":
    unittest.main()
