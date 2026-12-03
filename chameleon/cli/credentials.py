"""Explicit, hidden-input access to the shared encrypted credential vault."""

import getpass
import json
import os
import sys
import warnings

from chameleon.cli.validators import ValidationError


PASSPHRASE_ENV = "CHAMELEON_VAULT_PASSPHRASE"


def _hidden(prompt):
    # getpass otherwise falls back to echoed stdin when a terminal is unavailable.
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        try:
            return getpass.getpass(prompt)
        except (getpass.GetPassWarning, EOFError) as error:
            raise ValidationError("Hidden input requires a terminal. Run this command in an interactive terminal.") from error


def _passphrase(*, creating=False):
    phrase = os.getenv(PASSPHRASE_ENV)
    if phrase:
        return phrase
    phrase = _hidden("New vault passphrase (at least 12 characters): " if creating else "Vault passphrase: ")
    if creating and _hidden("Confirm vault passphrase: ") != phrase:
        raise ValidationError("Vault passphrases do not match; nothing was saved.")
    return phrase


def resolve_vault_key(projects_dir, provider, base_url=None, *, required=False):
    """Read an exact destination only after explicit activation or env unlock."""
    if not required and not os.getenv(PASSPHRASE_ENV):
        return None
    from chameleon.storage import CredentialVault
    vault = CredentialVault(projects_dir)
    if not vault.exists():
        if required:
            raise ValidationError("No encrypted credential vault exists here. Use chameleon keys set --provider PROVIDER first.")
        return None
    session = vault.unlock(_passphrase())
    try:
        value = session.get(provider, base_url=base_url)
        if not value and required:
            raise ValidationError("The vault has no credential for this exact provider and endpoint. Save one with chameleon keys set.")
        return value
    finally:
        session.lock()


def cmd_keys(args):
    """Manage credentials without accepting or printing a secret argument."""
    session = None
    try:
        from chameleon.storage import CredentialVault
        from chameleon.models.providers import normalize_provider
        from chameleon.evaluation.direct import validate_endpoint
        from chameleon.cli.reporting import _safe
        action = args.action
        if action in {"set", "delete"} and not args.provider:
            raise ValidationError("Supply --provider for keys set or keys delete.")
        if action in {"status", "list"} and (args.provider or args.base_url):
            raise ValidationError("--provider and --base-url apply to keys set or keys delete.")
        vault = CredentialVault(args.projects_dir)
        if action == "status":
            payload = {"exists": vault.exists(), "locked": True}
            print(json.dumps(payload) if args.json else (
                "Encrypted credential vault: present (locked). Use keys list to unlock and inspect saved destinations."
                if payload["exists"] else "Encrypted credential vault: not created. Use keys set --provider PROVIDER."
            ))
            return 0
        endpoint = validate_endpoint(args.base_url)
        provider = normalize_provider(args.provider, endpoint) if args.provider else None
        if provider == "python":
            raise ValidationError("Python answer functions do not use provider credentials.")
        if action != "set" and not vault.exists():
            raise ValidationError("No encrypted credential vault exists here. Use keys set first.")
        # Validate all hidden input before creating a new vault file.
        phrase = _passphrase(creating=action == "set" and not vault.exists())
        secret = _hidden("Provider API key (hidden): ").strip() if action == "set" else None
        if action == "set" and not secret:
            raise ValidationError("The provider API key must not be empty; nothing was saved.")
        session = vault.unlock(phrase, create=action == "set")
        if action == "list":
            entries = [{name: row.get(name) for name in ("provider", "base_url", "updated_at")} for row in session.list_entries()]
            print(json.dumps(entries, indent=2, ensure_ascii=False, allow_nan=False) if args.json else (
                "\n".join(f"{_safe(row['provider'])} | {_safe(row.get('base_url') or 'native endpoint')} | updated {_safe(row.get('updated_at', 'unknown'))}" for row in entries)
                or "No provider credentials are saved."
            ))
        elif action == "set":
            session.set(provider, secret, base_url=endpoint)
            payload = {"status": "saved", "provider": provider, "base_url": endpoint}
            print(json.dumps(payload) if args.json else f"Saved encrypted credential for {_safe(provider)} / {_safe(endpoint or 'native endpoint')}.")
        else:
            removed = session.delete(provider, base_url=endpoint)
            payload = {"status": "deleted" if removed else "not_found", "provider": provider, "base_url": endpoint}
            print(json.dumps(payload) if args.json else ("Deleted the saved credential." if removed else "No credential was saved for this exact destination."))
        return 0
    except KeyboardInterrupt:
        print("Credential operation cancelled.", file=sys.stderr)
        return 130
    except ImportError:
        print("Install chameleon-eval[storage] to use encrypted credential storage.", file=sys.stderr)
        return 1
    except (ValueError, OSError, ValidationError) as error:
        print(f"Could not access credential vault. {error}", file=sys.stderr)
        return 1
    finally:
        if session is not None:
            session.lock()
