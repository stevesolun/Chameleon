"""Encrypted credentials through the public CLI, with network inference replaced."""

import json
import os
import unittest
import warnings
from unittest.mock import Mock, patch

from chameleon.cli.credentials import PASSPHRASE_ENV, _hidden
from chameleon.cli.onboarding import project_api_key
from chameleon.cli.validators import ValidationError
from chameleon.models.providers import TargetAdapter
from chameleon.storage import CredentialVault
from tests import test_cli_release as fixtures


class CliCredentialTests(unittest.TestCase):
    setUp = fixtures.CliReleaseTests.setUp
    invoke = fixtures.CliReleaseTests.invoke
    ok = fixtures.CliReleaseTests.ok
    create = fixtures.CliReleaseTests.create
    approve = fixtures.CliReleaseTests.approve
    phrase = "correct horse vault phrase"

    def save(self, provider="openai-compatible", endpoint="http://localhost:1234/v1", secret="private-provider-credential"):
        options = ["--provider", provider]
        if endpoint:
            options.extend(["--base-url", endpoint])
        with patch.dict(os.environ, {PASSPHRASE_ENV: self.phrase}), patch("getpass.getpass", return_value=secret):
            result = json.loads(self.ok("keys", "set", *options, "--json"))
        self.assertEqual(result["status"], "saved")
        return secret

    def test_status_is_offline_locked_and_does_not_prompt(self):
        with patch("getpass.getpass", side_effect=AssertionError("Status must not unlock")), patch("socket.socket.connect", side_effect=AssertionError("No network")):
            self.assertEqual(json.loads(self.ok("keys", "status", "--json")), {"exists": False, "locked": True})
        self.assertFalse(CredentialVault(self.projects).exists())
        self.save()
        with patch("getpass.getpass", side_effect=AssertionError("Status must not unlock")):
            self.assertEqual(json.loads(self.ok("keys", "status", "--json")), {"exists": True, "locked": True})
            self.assertIn("Encrypted credential vault present (locked)", self.ok("doctor"))

    def test_set_list_update_delete_only_emit_metadata_and_encrypt_file(self):
        secret = self.save()
        self.save(provider="openai", endpoint=None, secret="separate-native-secret")
        self.save(secret="updated-private-credential")
        with patch.dict(os.environ, {PASSPHRASE_ENV: self.phrase}):
            output = self.ok("keys", "list", "--json")
            entries = json.loads(output)
            self.assertEqual(len(entries), 2)
            self.assertTrue(all(set(row) == {"provider", "base_url", "updated_at"} for row in entries))
            self.assertNotIn(secret, output)
            self.assertNotIn(self.phrase, output)
            self.assertEqual(json.loads(self.ok("keys", "delete", "--provider", "openai-compatible", "--base-url", "http://localhost:1234/v1", "--json"))["status"], "deleted")
            self.assertEqual(json.loads(self.ok("keys", "delete", "--provider", "openai-compatible", "--base-url", "http://localhost:1234/v1", "--json"))["status"], "not_found")
            self.assertEqual(len(json.loads(self.ok("keys", "list", "--json"))), 1)
        raw = (self.projects / ".chameleon" / "vault.json").read_text()
        for sensitive in (secret, self.phrase, "separate-native-secret", "updated-private-credential"):
            self.assertNotIn(sensitive, raw)

    def test_wrong_passphrase_stops_before_provider_and_preserves_vault(self):
        self.create()
        self.save()
        path = self.projects / ".chameleon" / "vault.json"
        previous = path.read_bytes()
        with patch.dict(os.environ, {PASSPHRASE_ENV: "wrong phrase long enough"}), patch("chameleon.models.providers.create_target_adapter") as adapter:
            code, output, errors = self.invoke("connect", "-p", "run", "--vault")
        self.assertEqual(code, 1)
        adapter.assert_not_called()
        self.assertNotIn("private-provider-credential", output + errors)
        self.assertNotIn("wrong phrase", output + errors)
        self.assertEqual(previous, path.read_bytes())

    def test_credentials_never_cross_provider_or_custom_endpoint(self):
        self.create()
        self.save(provider="openai", endpoint=None)
        self.save(endpoint="http://localhost:9999/v1")
        with patch.dict(os.environ, {PASSPHRASE_ENV: self.phrase}), patch("chameleon.models.providers.create_target_adapter") as adapter:
            code, output, errors = self.invoke("connect", "-p", "run", "--vault")
        self.assertEqual(code, 1)
        self.assertIn("exact provider and endpoint", errors)
        adapter.assert_not_called()

    def test_environment_and_project_env_keep_explicit_precedence_without_unlock(self):
        project = self.create()
        self.save()
        (project.project_dir / ".env").write_text("CHAMELEON_TEST_KEY=project-key\n")
        with patch.dict(os.environ, {PASSPHRASE_ENV: "wrong phrase long enough", "CHAMELEON_TEST_KEY": "environment-key"}), patch("chameleon.storage.CredentialVault.unlock", side_effect=AssertionError("Explicit key must take priority")):
            self.assertEqual(project_api_key(project.project_dir, "CHAMELEON_TEST_KEY", provider="openai-compatible", base_url="http://localhost:1234/v1", vault=True), "environment-key")
            with patch.dict(os.environ, {"CHAMELEON_TEST_KEY": ""}):
                self.assertEqual(project_api_key(project.project_dir, "CHAMELEON_TEST_KEY", provider="openai-compatible", base_url="http://localhost:1234/v1", vault=True), "project-key")

    def test_saved_destination_drives_connect_generate_and_evaluate_without_exporting_secrets(self):
        project = self.create()
        secret = self.save()
        with patch.dict(os.environ, {PASSPHRASE_ENV: self.phrase}):
            with patch("chameleon.models.providers.create_target_adapter", return_value=TargetAdapter({}, complete_fn=lambda messages: "OK")) as connect:
                self.ok("connect", "-p", "run", "--vault")
                self.assertEqual(connect.call_args.kwargs["api_key"], secret)
            with patch("chameleon.distortion.generator.create_target_adapter", return_value=TargetAdapter({}, complete_fn=Mock(side_effect=["Which total comes from adding two to two?", "Adding two and two gives what sum?"]))) as generate:
                self.ok("distort", "-p", "run", "--yes", "--vault", "--json")
                self.assertEqual(generate.call_args.kwargs["api_key"], secret)
            self.approve()
            with patch("chameleon.evaluation.direct.create_target_adapter", return_value=TargetAdapter({}, answer_fn=lambda q, options: "B")) as evaluate:
                report = json.loads(self.ok("evaluate", "-p", "run", "--vault", "--json"))
                self.assertEqual(evaluate.call_args.kwargs["api_key"], secret)
                self.assertEqual(report["summary"]["chameleon_score"], 100)
        for path in project.project_dir.rglob("*"):
            if path.is_file():
                self.assertNotIn(secret.encode(), path.read_bytes(), str(path))
                self.assertNotIn(self.phrase.encode(), path.read_bytes(), str(path))

    def test_vault_is_opt_in_without_environment_unlock_and_no_local_prompt(self):
        project = self.create()
        self.save()
        with patch.dict(os.environ, {PASSPHRASE_ENV: "", "OPENAI_API_KEY": ""}), patch("getpass.getpass", side_effect=AssertionError("Do not prompt implicitly")):
            self.assertIsNone(project_api_key(project.project_dir, None, provider="openai-compatible", base_url="http://localhost:1234/v1"))
            with self.assertRaises(ValidationError):
                project_api_key(project.project_dir, "OPENAI_API_KEY", provider="openai")
        with patch.dict(os.environ, {PASSPHRASE_ENV: ""}), patch("getpass.getpass", return_value=self.phrase) as prompt:
            self.assertEqual(project_api_key(project.project_dir, None, provider="openai-compatible", base_url="http://localhost:1234/v1/", vault=True), "private-provider-credential")
        prompt.assert_called_once()

    def test_env_unlock_can_supply_exact_destination_without_vault_flag(self):
        project = self.create()
        self.save()
        with patch.dict(os.environ, {PASSPHRASE_ENV: self.phrase}), patch("getpass.getpass", side_effect=AssertionError("Env unlock must not prompt")):
            self.assertEqual(project_api_key(project.project_dir, None, provider="openai-compatible", base_url="http://localhost:1234/v1"), "private-provider-credential")
            self.assertIsNone(project_api_key(project.project_dir, None, provider="openai-compatible", base_url="http://localhost:9999/v1"))

    def test_hidden_input_refuses_getpass_echo_fallback(self):
        import getpass
        def echoed_fallback(prompt):
            warnings.warn("Cannot control echo on the terminal.", getpass.GetPassWarning)
            self.fail("Must stop before echoed input")
        with patch("getpass.getpass", side_effect=echoed_fallback):
            with self.assertRaisesRegex(ValidationError, "Hidden input requires a terminal"):
                _hidden("Secret: ")

    def test_cancel_mismatch_and_empty_key_do_not_create_a_vault(self):
        for answers in (KeyboardInterrupt(), [self.phrase, "different confirmation"], [self.phrase, self.phrase, ""]):
            with self.subTest(answers=type(answers).__name__), patch.dict(os.environ, {PASSPHRASE_ENV: ""}), patch("getpass.getpass", side_effect=answers):
                code, output, errors = self.invoke("keys", "set", "--provider", "openai", "--json")
            self.assertIn(code, (1, 130))
            self.assertFalse(CredentialVault(self.projects).exists())
            self.assertNotIn(self.phrase, output + errors)

    def test_vault_option_is_rejected_by_legacy_batch_before_provider(self):
        self.create()
        code, _, errors = self.invoke("evaluate", "-p", "run", "--mode", "batch", "--vault")
        self.assertEqual(code, 1)
        self.assertIn("--vault", errors)
        self.assertIn("direct", errors)

    def test_interruption_resume_hint_preserves_vault_activation_without_secret(self):
        self.create()
        secret = self.save()
        complete = Mock(side_effect=["Which total comes from adding two to two?", KeyboardInterrupt()])
        with patch.dict(os.environ, {PASSPHRASE_ENV: self.phrase}), patch(
            "chameleon.distortion.generator.create_target_adapter", return_value=TargetAdapter({}, complete_fn=complete)
        ):
            code, output, errors = self.invoke("distort", "-p", "run", "--yes", "--vault", "--json")
        self.assertEqual(code, 130, errors)
        self.assertIn("--vault", json.loads(output)["resume_command"])
        self.assertNotIn(secret, output + errors)
        self.assertNotIn(self.phrase, output + errors)


if __name__ == "__main__":
    unittest.main()
