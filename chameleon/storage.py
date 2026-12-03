"""Single-user local drafts and passphrase-encrypted, destination-bound keys.

Drafts are ordinary local data with restricted permissions. Credentials are
stored separately using authenticated encryption; no passphrase or master key
is written to disk. Losing the passphrase means losing access to saved keys.
"""

import base64
import errno
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
from uuid import uuid4


MAX_DRAFT_BYTES = 8 * 1024 * 1024
MAX_UPLOAD_BYTES = 512 * 1024 * 1024
MAX_UPLOAD_FILES = 5000
MAX_VAULT_BYTES = 2 * 1024 * 1024
MAX_CREDENTIAL_BYTES = 64 * 1024
_ANY_REVISION = object()
KDF = {"name": "scrypt", "n": 2 ** 17, "r": 8, "p": 1}


class StorageError(ValueError):
    """Safe user-facing storage error, without secrets or raw diagnostics."""


class StorageBusyError(StorageError):
    pass


class DraftConflictError(StorageError):
    pass


class VaultLockedError(StorageError):
    pass


def _now():
    return datetime.now(timezone.utc).isoformat()


def _json(value):
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise StorageError("Storage values must be finite JSON data.") from None


def _directory(path):
    path = Path(path)
    if path.is_symlink():
        raise StorageError("Storage directories cannot be symbolic links.")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not path.is_dir():
        raise StorageError("Storage location must be a directory.")
    if os.name != "nt":
        path.chmod(0o700)
    return path


def _root(projects_dir):
    projects = Path(projects_dir).expanduser().resolve()
    projects.mkdir(parents=True, exist_ok=True)
    return _directory(projects / ".chameleon")


def _check_file(path):
    if path.is_symlink():
        raise StorageError("Storage files cannot be symbolic links.")
    if path.exists():
        info = path.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise StorageError("Storage files must be ordinary, unlinked files.")


def _sync_directory(path):
    if os.name != "nt":
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _read(path, limit):
    _check_file(path)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except FileNotFoundError:
        return None
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
            raise StorageError("Storage file is invalid or exceeds its size limit.")
        if os.name != "nt":
            os.fchmod(stream.fileno(), 0o600)
        content = stream.read(limit + 1)
        if len(content) > limit:
            raise StorageError("Storage file exceeds its size limit.")
        return content


def _atomic(path, content):
    _check_file(path)
    temporary = path.with_name("." + path.name + "." + uuid4().hex + ".tmp")
    try:
        descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        _check_file(path)
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _acquire_windows_lock(stream):
    """Inspect metadata, never read a byte that another writer may have locked."""
    import msvcrt
    try:
        if os.fstat(stream.fileno()).st_size == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError as error:
        if isinstance(error, PermissionError) or error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK) or getattr(error, "winerror", None) in (5, 32, 33):
            raise StorageBusyError("Storage is being updated by another session. Retry shortly.") from None
        raise StorageError("The storage lock could not be acquired safely.") from None


@contextmanager
def _lock(root, name):
    _directory(root)
    path = root / name
    _check_file(path)
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    # Unbuffered writes ensure an initialization error cannot be repeated by
    # close() and replace the safe busy/error raised during acquisition.
    stream = os.fdopen(descriptor, "r+b", buffering=0)
    acquired = False
    try:
        if os.name == "nt":
            import msvcrt
            _acquire_windows_lock(stream)
        else:
            import fcntl
            os.fchmod(stream.fileno(), 0o600)
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise StorageBusyError("Storage is being updated by another session. Retry shortly.") from None
        acquired = True
        yield
    finally:
        if acquired:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()


def _decode(content):
    try:
        value = json.loads(content, parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite stored data")))
    except (ValueError, UnicodeError, RecursionError):
        raise StorageError("Stored data is corrupt; it was not overwritten.") from None
    if not isinstance(value, dict):
        raise StorageError("Stored data has an unsupported format.")
    return value


def _safe_state(value, depth=0):
    if depth > 20:
        raise StorageError("Draft settings are nested too deeply.")
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise StorageError("Draft setting names must be strings.")
            lower = key.lower()
            if isinstance(item, str) and item and ("_url" in lower or lower.endswith("url")):
                from chameleon.models.providers import validate_endpoint
                try:
                    validate_endpoint(item)
                except ValueError:
                    raise StorageError("Draft endpoints must be valid HTTP(S) URLs without embedded credentials, query strings or fragments.") from None
            if lower.endswith("api_key_env") or lower.endswith("api_key_env_var"):
                if item is not None and (not isinstance(item, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", item)):
                    raise StorageError("Only environment variable names may appear in draft connection settings.")
            elif any(word in re.sub(r"[^a-z0-9]", "", lower) for word in ("apikey", "password", "passphrase", "secret", "credential", "authorization", "vault", "headers", "cookie", "bearer", "accesstoken", "refreshtoken", "privatekey")) or lower.startswith(("target_key", "generator_key")):
                raise StorageError("Credentials cannot be stored in a setup draft. Use the encrypted vault.")
            _safe_state(item, depth + 1)
    elif isinstance(value, list):
        for item in value:
            _safe_state(item, depth + 1)
    elif isinstance(value, float) and not math.isfinite(value):
        raise StorageError("Draft settings must contain finite values.")
    elif value is not None and not isinstance(value, (str, bool, int, float)):
        raise StorageError("Draft settings accept JSON values only.")


def _upload_name(name):
    if not isinstance(name, str) or not name or len(name) > 1024 or "\\" in name or ":" in name or "\x00" in name:
        raise StorageError("Draft upload names must be safe relative file names.")
    path = PurePosixPath(name)
    if path.is_absolute() or name == "." or any(part in ("..", "") for part in path.parts):
        raise StorageError("Draft upload names cannot escape the draft directory.")
    return name


class DraftStore:
    def __init__(self, projects_dir):
        self.root = _root(projects_dir)
        self.path = self.root / "setup.json"

    def _manifest(self):
        content = _read(self.path, MAX_DRAFT_BYTES)
        if content is None:
            return None
        value = _decode(content)
        if value.get("schema_version") != 1 or not isinstance(value.get("state"), dict) or not isinstance(value.get("uploads"), list) or not isinstance(value.get("revision"), str):
            raise StorageError("The setup draft has an unsupported version or format.")
        _safe_state(value["state"])
        return value

    def load(self):
        with _lock(self.root, "draft.lock"):
            value = self._manifest()
            if value is None:
                return None
            assets = _directory(self.root / "draft_uploads")
            uploads, total, names = [], 0, set()
            if len(value["uploads"]) > MAX_UPLOAD_FILES:
                raise StorageError("The setup draft contains too many files.")
            for item in value["uploads"]:
                if not isinstance(item, dict) or item.get("slot") not in ("questions", "assets"):
                    raise StorageError("The setup draft contains invalid upload metadata.")
                name = _upload_name(item.get("name"))
                digest = item.get("sha256")
                if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest) or (item["slot"], name) in names:
                    raise StorageError("The setup draft contains invalid or duplicate upload identities.")
                names.add((item["slot"], name))
                data = _read(assets / digest, MAX_UPLOAD_BYTES - total)
                if data is None or hashlib.sha256(data).hexdigest() != digest:
                    raise StorageError("A setup upload is missing or changed. The draft was not overwritten.")
                total += len(data)
                uploads.append({"slot": item["slot"], "name": name, "data": data})
            return {**value, "uploads": uploads}

    def save(self, state, uploads=None, expected_revision=None):
        if not isinstance(state, dict):
            raise StorageError("Draft settings must be a JSON object.")
        _safe_state(state)
        if len(_json(state)) > MAX_DRAFT_BYTES // 2:
            raise StorageError("Draft settings exceed the size limit; use an uploaded CSV for larger datasets.")
        prepared = None
        if uploads is not None:
            if not isinstance(uploads, list) or len(uploads) > MAX_UPLOAD_FILES:
                raise StorageError("Draft uploads must be a bounded list of files.")
            prepared, total, names = [], 0, set()
            for item in uploads:
                if not isinstance(item, dict) or item.get("slot") not in ("questions", "assets") or not isinstance(item.get("data"), bytes):
                    raise StorageError("Draft uploads need a slot, file name and bytes.")
                name, data = _upload_name(item.get("name")), item["data"]
                if (item["slot"], name) in names:
                    raise StorageError("Draft upload names must be unique within each slot.")
                names.add((item["slot"], name)); total += len(data)
                if total > MAX_UPLOAD_BYTES:
                    raise StorageError("Draft uploads exceed the total size limit.")
                prepared.append(({"slot": item["slot"], "name": name, "sha256": hashlib.sha256(data).hexdigest()}, data))
        with _lock(self.root, "draft.lock"):
            previous = self._manifest()
            if (previous or {}).get("revision") != expected_revision:
                raise DraftConflictError("This draft changed in another session. Reload or explicitly discard it before saving.")
            assets = _directory(self.root / "draft_uploads")
            metadata = (previous or {}).get("uploads", []) if prepared is None else [item for item, _ in prepared]
            for item, data in prepared or []:
                path = assets / item["sha256"]
                if _read(path, MAX_UPLOAD_BYTES) != data:
                    _atomic(path, data)
            value = {"schema_version": 1, "revision": uuid4().hex, "updated_at": _now(), "state": state, "uploads": metadata}
            encoded = _json(value)
            if len(encoded) > MAX_DRAFT_BYTES:
                raise StorageError("The complete setup draft exceeds the size limit.")
            _atomic(self.path, encoded)
            retained = {item["sha256"] for item in metadata}
            for path in assets.iterdir():
                if re.fullmatch(r"[0-9a-f]{64}", path.name) and path.name not in retained:
                    _check_file(path); path.unlink()
            return {key: value[key] for key in ("schema_version", "revision", "updated_at")}

    def clear(self, expected_revision=_ANY_REVISION):
        with _lock(self.root, "draft.lock"):
            if expected_revision is not _ANY_REVISION and (self._manifest() or {}).get("revision") != expected_revision:
                raise DraftConflictError("This draft changed in another session. Its newer version was preserved.")
            _check_file(self.path)
            self.path.unlink(missing_ok=True)
            assets = self.root / "draft_uploads"
            if assets.exists() or assets.is_symlink():
                _directory(assets)
                for path in assets.iterdir():
                    _check_file(path); path.unlink()
            _sync_directory(self.root)


def _crypto():
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
        from cryptography.exceptions import InvalidTag
    except ImportError:
        raise StorageError('Encrypted storage requires: pip install "chameleon-eval[storage]"') from None
    return AESGCM, Scrypt, InvalidTag


def _scope(provider, base_url=None):
    from chameleon.models.providers import normalize_provider, validate_endpoint
    if base_url is not None and (not isinstance(base_url, str) or len(base_url) > 4096):
        raise StorageError("Credential endpoints must be URLs within 4096 characters.")
    try:
        url = validate_endpoint(base_url)
        provider = normalize_provider(provider, url)
    except ValueError:
        raise StorageError("Choose a supported provider and a valid HTTP(S) endpoint without embedded credentials, query strings or fragments.") from None
    if provider == "python":
        raise StorageError("Python callable models do not use stored API credentials.")
    value = {"provider": provider, "base_url": url}
    return hashlib.sha256(_json(value)).hexdigest(), value


def _b64(data):
    return base64.b64encode(data).decode("ascii")


def _unb64(value, length=None):
    try:
        result = base64.b64decode(value, validate=True)
    except (ValueError, TypeError):
        raise StorageError("The encrypted vault is corrupt or unsupported.") from None
    if length is not None and len(result) != length:
        raise StorageError("The encrypted vault is corrupt or unsupported.")
    return result


def _envelope(root):
    content = _read(root / "vault.json", MAX_VAULT_BYTES)
    if content is None:
        raise StorageError("No encrypted credential vault exists. Create one first.")
    value = _decode(content)
    if value.get("schema_version") != 1 or value.get("cipher") != "AES-256-GCM" or value.get("kdf") != KDF:
        raise StorageError("The encrypted vault is corrupt or uses an unsupported format.")
    _unb64(value.get("salt"), 16); _unb64(value.get("nonce"), 12)
    _unb64(value.get("ciphertext"))
    return value


def _aad(envelope):
    return _json({key: envelope[key] for key in ("schema_version", "cipher", "kdf", "salt")})


def _decrypt(envelope, key):
    AESGCM, _, InvalidTag = _crypto()
    try:
        plaintext = AESGCM(bytes(key)).decrypt(_unb64(envelope["nonce"], 12), _unb64(envelope["ciphertext"]), _aad(envelope))
    except InvalidTag:
        raise StorageError("Unable to unlock the vault. Check the passphrase; damaged vaults also fail this check.") from None
    value = _decode(plaintext)
    entries = value.get("entries")
    if not isinstance(entries, dict) or len(entries) > 1000:
        raise StorageError("The encrypted credential data is invalid.")
    for identity, entry in entries.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("key"), str) or not 0 < len(entry["key"].encode()) <= MAX_CREDENTIAL_BYTES:
            raise StorageError("The encrypted credential data is invalid.")
        expected, _ = _scope(entry.get("provider"), entry.get("base_url"))
        if expected != identity:
            raise StorageError("The encrypted credential scope is invalid.")
    return value


def _encrypt(root, key, salt, value):
    AESGCM, _, _ = _crypto()
    envelope = {"schema_version": 1, "cipher": "AES-256-GCM", "kdf": dict(KDF), "salt": _b64(salt), "nonce": _b64(os.urandom(12))}
    envelope["ciphertext"] = _b64(AESGCM(bytes(key)).encrypt(_unb64(envelope["nonce"]), _json(value), _aad(envelope)))
    content = _json(envelope)
    if len(content) > MAX_VAULT_BYTES:
        raise StorageError("The encrypted vault exceeds its size limit.")
    _atomic(root / "vault.json", content)


class CredentialVault:
    def __init__(self, projects_dir):
        self.root = _root(projects_dir)

    def exists(self):
        _check_file(self.root / "vault.json")
        return (self.root / "vault.json").is_file()

    def unlock(self, passphrase, create=False):
        if not isinstance(passphrase, str) or len(passphrase) < 12 or len(passphrase.encode()) > 1024:
            raise StorageError("Use a vault passphrase of at least 12 characters and at most 1024 encoded bytes.")
        _, Scrypt, _ = _crypto()
        with _lock(self.root, "vault.lock"):
            if self.exists():
                envelope = _envelope(self.root)
                salt = _unb64(envelope["salt"], 16)
            elif create:
                envelope, salt = None, os.urandom(16)
            else:
                raise StorageError("No encrypted credential vault exists. Create one first.")
            key = bytearray(Scrypt(salt=salt, length=32, n=KDF["n"], r=KDF["r"], p=KDF["p"]).derive(passphrase.encode()))
            try:
                if envelope is None:
                    _encrypt(self.root, key, salt, {"entries": {}, "updated_at": _now()})
                else:
                    _decrypt(envelope, key)
                return VaultSession(self.root, key, salt)
            except BaseException:
                key[:] = b"\x00" * len(key)
                raise


class VaultSession:
    def __init__(self, root, key, salt):
        self._root, self._key, self._salt = root, key, salt

    def __repr__(self):
        return "<VaultSession unlocked>" if self._key else "<VaultSession locked>"

    def __getstate__(self):
        raise TypeError("Unlocked credential sessions cannot be serialized. Unlock again after restarting.")

    def lock(self):
        if self._key:
            self._key[:] = b"\x00" * len(self._key)
        self._key = None

    def _read(self):
        if not self._key:
            raise VaultLockedError("The credential vault is locked. Unlock it for this session.")
        envelope = _envelope(self._root)
        if _unb64(envelope["salt"], 16) != self._salt:
            self.lock()
            raise VaultLockedError("The vault was replaced. Unlock it again before continuing.")
        return _decrypt(envelope, self._key)

    def list_entries(self):
        with _lock(self._root, "vault.lock"):
            value = self._read()
            return [{key: entry.get(key) for key in ("provider", "base_url", "updated_at")} for _, entry in sorted(value["entries"].items())]

    def get(self, provider, base_url=None):
        identity, _ = _scope(provider, base_url)
        with _lock(self._root, "vault.lock"):
            return self._read()["entries"].get(identity, {}).get("key")

    def set(self, provider, key, base_url=None):
        identity, scope = _scope(provider, base_url)
        if not isinstance(key, str) or not key.strip() or len(key.encode()) > MAX_CREDENTIAL_BYTES:
            raise StorageError("Provide a nonempty API key within the credential size limit.")
        with _lock(self._root, "vault.lock"):
            value = self._read()
            if identity not in value["entries"] and len(value["entries"]) >= 1000:
                raise StorageError("The vault has reached its credential count limit.")
            value["entries"][identity] = {**scope, "key": key, "updated_at": _now()}
            value["updated_at"] = _now()
            _encrypt(self._root, self._key, self._salt, value)

    def delete(self, provider, base_url=None):
        identity, _ = _scope(provider, base_url)
        with _lock(self._root, "vault.lock"):
            value = self._read()
            if identity not in value["entries"]:
                return False
            del value["entries"][identity]
            value["updated_at"] = _now()
            _encrypt(self._root, self._key, self._salt, value)
            return True
