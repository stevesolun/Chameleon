# Saved setup and API keys

Chameleon keeps setup drafts and optional saved API keys in your local Projects directory. The dashboard and CLI use the same storage when they use the same `--projects-dir`. There are no Chameleon accounts or cloud synchronization.

## Continue an unfinished setup

The dashboard automatically saves setup choices, pasted questions, uploaded manifests and uploaded assets as you work. Reopening the browser or restarting the server restores the draft. The saved timestamp appears above setup. Finish editing a field or move to the next step, then check that the saved timestamp updated before closing the page.

Use **Discard saved setup draft** to start over. **Remove saved questions file** and **Remove saved assets** remove retained uploads. Creating a project clears its unchanged setup draft after the project has been saved. Each Projects directory has one setup draft; if another session changes it, the dashboard asks you to reload instead of overwriting the newer version.

Draft settings are JSON in `Projects/.chameleon/setup.json`; uploads are stored in `Projects/.chameleon/draft_uploads/`. API-key fields and passphrases are excluded from drafts. Drafts, CSV files, media and reports are ordinary local files, not encrypted by the credential vault. Chameleon restricts storage permissions on systems that support them.

## Save keys in the dashboard

1. Open **Encrypted API key storage** in the sidebar.
2. Create the vault with a passphrase of at least 12 characters, or choose **Unlock saved keys** for an existing vault.
3. Choose **Saved-key provider**. For a compatible server, enter its exact **Saved-key API base URL**. Enter the key and select **Save API key**.
4. Run a connection check, generation or evaluation normally. An unlocked saved key is available only to its matching provider and endpoint.

Use **Replace saved API key**, **Delete saved API key** or **Lock saved keys** when needed. Unlock again in each new browser session or after a server restart. Saving or unlocking a key does not itself send a model request.

Keys are encrypted in `Projects/.chameleon/vault.json` using AES-256-GCM; scrypt derives the encryption key from your passphrase. Neither the passphrase nor the derived master key is saved. **A lost passphrase cannot be recovered**: you would need to create a new vault and re-enter the provider keys.

## Use the vault from the CLI

The dashboard installation and Docker image include vault support. For a minimal CLI installation, add it from the checkout with `python -m pip install -e '.[storage]'`.

```sh
chameleon keys set --provider openai
chameleon keys status
chameleon keys list
chameleon connect -p first-run --vault
chameleon distort -p first-run --vault --yes
chameleon evaluate -p first-run --vault
```

`keys set` asks for the passphrase and API key through hidden terminal prompts. The first use confirms the new passphrase. `keys list` shows destinations and update times, never key values; `keys status` needs no unlock. To remove an entry, use `chameleon keys delete --provider openai`.

For an authenticated compatible server, bind the entry to its URL:

```sh
chameleon keys set --provider openai-compatible --base-url http://localhost:1234/v1
```

`--vault` is available on `connect`, `distort`, direct `evaluate`, and direct `workflow`. It unlocks the matching entry for the command. A media-only distortion run needs no generator key. The CLI will not fall back to echoed secret input when there is no terminal.

Automation can inject `CHAMELEON_VAULT_PASSPHRASE` through its secret-management mechanism. This also enables vault lookup without an interactive passphrase prompt. The provider key remains in the vault. Passphrases and API keys are not accepted as literal command-line arguments.

## Credential priority and backups

The dashboard uses a typed session key first, then the configured environment variable, then that variable in the project's `.env`, then the unlocked vault. The CLI checks the configured environment variable and project `.env` before the vault, even when `--vault` is supplied. Remove an overriding value when you intend to use a different saved key.

Vault entries are isolated by provider and endpoint. A key saved for a native provider is not forwarded to a custom server. Changing a custom URL requires its own matching entry. Existing `.env` files remain manually managed plaintext files; creating a vault does not import or encrypt them.

Back up the **entire persistent Projects directory, including the hidden `.chameleon` directory**. This preserves projects, reports, the unfinished draft, uploaded assets and encrypted keys. Keep the vault passphrase separately. Docker uses the mounted Projects directory, so retain that mount when replacing or restarting the container.

The [release gate](release-verification.md) includes a real browser test that restarts the server twice to check draft restoration, vault locking and completed-draft cleanup. Its CI result records whether those checks passed.
