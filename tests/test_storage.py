"""Restart, isolation, confidentiality and interrupted-write storage checks."""
import base64
import errno
import json
import os
from pathlib import Path
import pickle
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from chameleon.storage import (CredentialVault, DraftStore, DraftConflictError,
                               StorageBusyError, StorageError, VaultLockedError, _lock)


PASSPHRASE = "release fixture passphrase only"
SECRET = "secret-fixture-DO-NOT-PERSIST-PLAINTEXT-1928"


class WindowsLockTests(unittest.TestCase):
    def test_existing_locked_byte_is_never_read_and_contention_is_safe(self):
        from chameleon.storage import _acquire_windows_lock
        stream = Mock()
        stream.fileno.return_value = 123
        stream.read.side_effect = AssertionError("Windows forbids reading another writer's locked byte")
        runtime = SimpleNamespace(LK_NBLCK=2, locking=Mock(side_effect=PermissionError(errno.EACCES, "fixture lock contention")))
        with patch.dict(sys.modules, {"msvcrt": runtime}), patch("chameleon.storage.os.fstat", return_value=SimpleNamespace(st_size=1)):
            with self.assertRaises(StorageBusyError):
                _acquire_windows_lock(stream)
        stream.read.assert_not_called()
        stream.write.assert_not_called()
        stream.seek.assert_called_once_with(0)
        runtime.locking.assert_called_once_with(123, 2, 1)

    def test_empty_lock_initialization_race_is_reported_as_busy(self):
        from chameleon.storage import _acquire_windows_lock
        stream = Mock()
        stream.fileno.return_value = 456
        stream.write.side_effect = PermissionError(errno.EACCES, "fixture other writer acquired empty lock first")
        runtime = SimpleNamespace(LK_NBLCK=2, locking=Mock())
        with patch.dict(sys.modules, {"msvcrt": runtime}), patch("chameleon.storage.os.fstat", return_value=SimpleNamespace(st_size=0)):
            with self.assertRaises(StorageBusyError):
                _acquire_windows_lock(stream)
        stream.read.assert_not_called()
        runtime.locking.assert_not_called()

    def test_empty_lock_initializes_once_and_acquires(self):
        from chameleon.storage import _acquire_windows_lock
        stream = Mock()
        stream.fileno.return_value = 789
        runtime = SimpleNamespace(LK_NBLCK=2, locking=Mock())
        with patch.dict(sys.modules, {"msvcrt": runtime}), patch("chameleon.storage.os.fstat", return_value=SimpleNamespace(st_size=0)):
            _acquire_windows_lock(stream)
        stream.read.assert_not_called()
        stream.write.assert_called_once_with(b"0")
        stream.flush.assert_called_once()
        runtime.locking.assert_called_once_with(789, 2, 1)


class DraftStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = DraftStore(self.root)

    def test_restart_restores_step_settings_csv_and_assets_and_preserves_uploads(self):
        state = {"setup_step": 2, "new_project_name": "medical", "new_mu": "random:10",
                 "new_variants": 10, "target": {"provider": "openai", "api_key_env": "OPENAI_API_KEY"}}
        uploads = [{"slot": "questions", "name": "questions.csv", "data": b"question,answer\nx,A\n"},
                   {"slot": "assets", "name": "nested/image.png", "data": b"image-fixture"}]
        first = self.store.save(state, uploads, expected_revision=None)
        reopened = DraftStore(self.root)
        value = reopened.load()
        self.assertEqual(value["state"], state)
        self.assertEqual(value["uploads"], uploads)
        self.assertEqual(value["revision"], first["revision"])
        reopened.save({**state, "setup_step": 3}, expected_revision=first["revision"])
        self.assertEqual(reopened.load()["uploads"], uploads)
        reopened.clear()
        self.assertIsNone(self.store.load())
        self.assertEqual(list((self.store.root / "draft_uploads").iterdir()), [])

    def test_stale_revision_and_two_empty_tabs_cannot_overwrite_newer_draft(self):
        first = self.store.save({"step": 1}, expected_revision=None)
        with self.assertRaises(DraftConflictError):
            self.store.save({"step": 0}, expected_revision=None)
        second = self.store.save({"step": 2}, expected_revision=first["revision"])
        with self.assertRaises(DraftConflictError):
            self.store.save({"step": 1}, expected_revision=first["revision"])
        self.assertEqual(self.store.load()["revision"], second["revision"])
        with self.assertRaises(DraftConflictError):
            self.store.clear(expected_revision=first["revision"])
        self.assertEqual(self.store.load()["revision"], second["revision"])
        self.store.clear(expected_revision=second["revision"])
        self.assertIsNone(self.store.load())

    def test_drafts_reject_secret_fields_at_any_depth_and_nonjson_bypasses(self):
        for key in ("api_key", "apiKey", "api-key", "target_key_endpoint", "password", "secret", "access_token", "headers", "vault_passphrase"):
            with self.subTest(key=key), self.assertRaises(StorageError):
                self.store.save({"nested": [{key: SECRET}]})
        with self.assertRaises(StorageError):
            self.store.save({"tuple": ({"api_key": SECRET},)})
        self.assertIsNone(self.store.load())
        for path in self.root.rglob("*"):
            if path.is_file():
                self.assertNotIn(SECRET.encode(), path.read_bytes())

    def test_credential_urls_and_corrupt_nonfinite_drafts_are_rejected(self):
        for name in ("create_url", "base_url", "create_generator_url", "endpointURL"):
            for value in ("https://user:fixture-key@host/v1", "https://host/v1?api_key=fixture-token", "https://host/v1#token"):
                with self.subTest(name=name, value=value), self.assertRaises(StorageError):
                    self.store.save({name: value})
        self.assertIsNone(self.store.load())
        self.store.save({"new_variants": 10})
        text = self.store.path.read_text().replace('"new_variants":10', '"new_variants":NaN')
        self.store.path.write_text(text)
        with self.assertRaises(StorageError):
            self.store.load()

    def test_failed_manifest_replace_preserves_previous_draft_and_uploads(self):
        self.store.save({"step": 1}, [{"slot": "assets", "name": "old.png", "data": b"old"}])
        before = self.store.load()
        original_replace = os.replace
        def fail_manifest(source, destination):
            if Path(destination).name == "setup.json":
                raise OSError("fixture interrupted write")
            return original_replace(source, destination)
        with patch("chameleon.storage.os.replace", side_effect=fail_manifest), self.assertRaises(OSError):
            self.store.save({"step": 2}, [{"slot": "assets", "name": "new.png", "data": b"new"}], expected_revision=before["revision"])
        self.assertEqual(self.store.load(), before)

    def test_upload_traversal_corruption_and_size_limits_fail_closed(self):
        for name in ("../file", "/absolute", "C:\\bad", "folder/../file"):
            with self.assertRaises(StorageError):
                self.store.save({}, [{"slot": "assets", "name": name, "data": b"x"}])
        with patch("chameleon.storage.MAX_UPLOAD_BYTES", 2), self.assertRaises(StorageError):
            self.store.save({}, [{"slot": "assets", "name": "file", "data": b"abc"}])
        self.store.save({}, [{"slot": "assets", "name": "file", "data": b"safe"}])
        asset = next((self.store.root / "draft_uploads").iterdir())
        asset.write_bytes(b"changed")
        with self.assertRaisesRegex(StorageError, "missing or changed"):
            self.store.load()

    def test_symlinks_hardlinks_and_concurrent_writers_are_rejected(self):
        outside = self.root / "outside"
        outside.write_text("untouched")
        self.store.path.symlink_to(outside)
        with self.assertRaises(StorageError):
            self.store.save({"step": 1})
        self.assertEqual(outside.read_text(), "untouched")
        self.store.path.unlink()
        os.link(outside, self.store.path)
        with self.assertRaises(StorageError):
            self.store.save({"step": 1})
        self.store.path.unlink()
        with _lock(self.store.root, "draft.lock"), self.assertRaises(StorageBusyError):
            self.store.save({"step": 1})


class CredentialStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.vault = CredentialVault(self.root)
        self.session = self.vault.unlock(PASSPHRASE, create=True)
        self.addCleanup(self.session.lock)

    def test_encrypted_restart_permissions_no_plaintext_and_delete(self):
        self.session.set("openai", SECRET)
        self.assertNotIn(SECRET, repr(self.session))
        self.assertNotIn(PASSPHRASE, repr(self.session))
        self.assertEqual(self.session.get("openai"), SECRET)
        entries = self.session.list_entries()
        self.assertEqual(entries[0]["provider"], "openai")
        self.assertNotIn("key", entries[0])
        for path in self.root.rglob("*"):
            if path.is_file():
                content = path.read_bytes()
                self.assertNotIn(SECRET.encode(), content)
                self.assertNotIn(PASSPHRASE.encode(), content)
                if os.name != "nt":
                    self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        if os.name != "nt":
            self.assertEqual(stat.S_IMODE(self.vault.root.stat().st_mode), 0o700)
        self.session.lock()
        reopened = CredentialVault(self.root).unlock(PASSPHRASE)
        self.addCleanup(reopened.lock)
        self.assertEqual(reopened.get("openai"), SECRET)
        self.assertTrue(reopened.delete("openai"))
        self.assertFalse(reopened.delete("openai"))
        self.assertIsNone(reopened.get("openai"))
        with self.assertRaises(VaultLockedError):
            self.session.list_entries()
        with self.assertRaises(TypeError):
            pickle.dumps(reopened)

    def test_new_process_and_moved_persistent_volume_restore_without_master_key_file(self):
        self.session.set("openai", SECRET)
        draft = DraftStore(self.root)
        draft.save({"setup_step": 3}, [{"slot": "questions", "name": "questions.csv", "data": b"saved-upload"}])
        moved = self.root / "mounted-volume"
        moved.mkdir()
        shutil.copytree(self.vault.root, moved / ".chameleon")
        program = """import hashlib,json,sys
from chameleon.storage import CredentialVault,DraftStore
value=json.load(sys.stdin)
session=CredentialVault(value['root']).unlock(value['passphrase'])
try:
 print(json.dumps({'key_hash':hashlib.sha256(session.get('openai').encode()).hexdigest(),
                   'step':DraftStore(value['root']).load()['state']['setup_step'],
                   'upload':DraftStore(value['root']).load()['uploads'][0]['data'].decode()}))
finally:
 session.lock()
"""
        completed = subprocess.run([sys.executable, "-c", program], input=json.dumps({"root": str(moved), "passphrase": PASSPHRASE}),
                                   capture_output=True, text=True, check=True)
        import hashlib
        self.assertEqual(json.loads(completed.stdout), {"key_hash": hashlib.sha256(SECRET.encode()).hexdigest(),
                                                      "step": 3, "upload": "saved-upload"})
        self.assertNotIn(SECRET, completed.stdout + completed.stderr)
        self.assertEqual({path.name for path in moved.joinpath('.chameleon').iterdir()},
                         {"vault.json", "vault.lock", "setup.json", "draft.lock", "draft_uploads"})

    def test_scope_isolation_and_aliases_never_reuse_native_key_for_custom_url(self):
        self.session.set("claude", SECRET)
        self.assertEqual(self.session.get("anthropic"), SECRET)
        self.assertIsNone(self.session.get("openai"))
        url = "http://localhost:8080/v1"
        self.session.set("openai", "local-key", base_url=url + "/")
        self.assertEqual(self.session.get("local", base_url=url), "local-key")
        for changed in ("http://localhost:8081/v1", "http://localhost:8080/v2", "http://127.0.0.1:8080/v1", "https://localhost:8080/v1"):
            self.assertIsNone(self.session.get("openai-compatible", base_url=changed))
        for bad in ("http://user:pass@localhost/v1", "http://localhost/v1?api_key=x", "http://localhost/v1#x", "http://localhost:fixture-secret/v1"):
            with self.assertRaises(StorageError) as caught:
                self.session.get("local", base_url=bad)
            self.assertNotIn("fixture-secret", str(caught.exception))
            self.assertTrue(caught.exception.__suppress_context__)

    def test_wrong_passphrase_tamper_and_hostile_kdf_never_overwrite(self):
        self.session.set("openai", SECRET)
        path = self.vault.root / "vault.json"
        original = path.read_bytes()
        with self.assertRaises(StorageError):
            self.vault.unlock("wrong passphrase value", create=True)
        self.assertEqual(path.read_bytes(), original)
        envelope = json.loads(original)
        encrypted = bytearray(base64.b64decode(envelope["ciphertext"]))
        encrypted[0] ^= 1
        envelope["ciphertext"] = base64.b64encode(encrypted).decode()
        path.write_text(json.dumps(envelope))
        with self.assertRaises(StorageError):
            self.session.get("openai")
        envelope["kdf"]["n"] = 2 ** 40
        path.write_text(json.dumps(envelope))
        with patch("cryptography.hazmat.primitives.kdf.scrypt.Scrypt") as kdf:
            with self.assertRaises(StorageError):
                self.vault.unlock(PASSPHRASE)
        kdf.assert_not_called()

    def test_two_unlocked_sessions_merge_updates_without_lost_credentials(self):
        other = self.vault.unlock(PASSPHRASE)
        self.addCleanup(other.lock)
        self.session.set("openai", SECRET)
        other.set("gemini", "second-key")
        self.assertEqual(self.session.get("gemini"), "second-key")
        self.assertEqual(other.get("openai"), SECRET)
        other.delete("gemini")
        self.assertIsNone(self.session.get("gemini"))
        with _lock(self.vault.root, "vault.lock"), self.assertRaises(StorageBusyError):
            self.session.set("xai", "busy-key")

    def test_failed_write_keeps_existing_keys_and_replacement_locks_old_session(self):
        self.session.set("openai", SECRET)
        path = self.vault.root / "vault.json"
        original = path.read_bytes()
        with patch("chameleon.storage.os.replace", side_effect=OSError("fixture write failure")), self.assertRaises(OSError):
            self.session.set("xai", "new-key")
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(self.session.get("openai"), SECRET)
        path.unlink()
        replacement = self.vault.unlock("replacement vault passphrase", create=True)
        self.addCleanup(replacement.lock)
        with self.assertRaises(VaultLockedError):
            self.session.get("openai")

    def test_vault_symlink_and_size_limits_fail_before_decryption(self):
        path = self.vault.root / "vault.json"
        original = path.read_bytes()
        outside = self.root / "outside.json"
        outside.write_bytes(original)
        path.unlink(); path.symlink_to(outside)
        with self.assertRaises(StorageError):
            self.vault.unlock(PASSPHRASE)
        self.assertEqual(outside.read_bytes(), original)
        path.unlink(); path.write_bytes(original)
        with patch("chameleon.storage.MAX_VAULT_BYTES", 10), self.assertRaises(StorageError):
            self.vault.unlock(PASSPHRASE)
        with patch("chameleon.storage.MAX_CREDENTIAL_BYTES", 2), self.assertRaises(StorageError):
            self.session.set("openai", "long-key")
