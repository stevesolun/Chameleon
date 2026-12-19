# Browser release gate

These are real Chromium tests of the installed Streamlit app. The text journey
uses a running local OpenAI-compatible model for generation, connection checking,
and evaluation. It does not mock HTTP inference or require hosted API keys.

```sh
python -m pip install -e '.[dev,ui,analysis,media]' playwright
python -m playwright install --with-deps chromium
CHAMELEON_BROWSER_TESTS=1 \
CHAMELEON_MODEL_BASE_URL=http://127.0.0.1:8080/v1 \
CHAMELEON_MODEL_ID=chameleon-ci \
CHAMELEON_BROWSER_ARTIFACTS=browser-artifacts \
python -m pytest tests/browser -v -s
```

The tests start and stop an isolated Streamlit server. Ordinary `pytest` runs
skip this directory unless explicitly enabled. CI provides the downloaded model
and inference server separately. Retain the artifact directory even on failure.

| Journey or action | Check |
| --- | --- |
| Download template, upload question CSV | Actual browser download and file upload |
| Verify and compare | Inspect the answer key in setup, verify saved evidence and view wording changes. Run the same project again through the CLI and compare the dashboard JSON download with CLI output. |
| Four-step guided setup and Back | Data, model connection, experiment, review/create; choices persist across navigation; generator uses the same model |
| Pre-create cost calculator | Planned request count, unknown local price, downloaded quote before project creation |
| Choose custom μ grid, N=2 and scoring settings | Browser controls, sample-count plan and saved settings |
| Select local endpoint and exact model ID | Browser creation and HTTP requests |
| Generate variants | Actual model call; original draft CSV retained |
| Review baseline and two nonzero trials | Locked baseline, selected row, distinct editable rewrites |
| Save wording, reject, approve | Exact authored arithmetic fixture, bound decisions |
| Download and import variants | Actual file controls; changed import loses old approval |
| Test connection | Actual local-model request |
| Evaluation consent and run | Disabled gate followed by actual model evaluation |
| Cost calculator | Live catalog refresh control, manual rates, estimated tokens and downloaded quote |
| Results and complete-run download | Coverage, model ID, per-μ medians and baseline changes, filtering and restoring the answer table, CSV and ZIP contents |
| Download Markdown, prepare and download PDF | Read actual files, verify model and score, compare with the same run reopened in the CLI |
| Manual reference-answer launch | Structured configuration, diagnostic reply, estimate, consent and launch with a simulated HTTP provider |
| Pause and quota recovery | Pause during generation, review, inject HTTP 429 during evaluation, resume only unfinished requests |
| Run history and event downloads | Saved generation/evaluation records, persisted activity and exported evidence |
| Forced HTTP 503 during real evaluation | Local forwarding proxy fails the second request; saved first response survives and incomplete score is withheld |
| Load saved connection and resume | Correct destination restored, explicit consent, only the unresolved request repeated |
| Save unfinished image setup | CSV and PNG uploads, μ, N and current wizard step persisted alongside a separately encrypted fixture key |
| Restart the Streamlit process | Saved uploads/settings restored; vault starts locked; wrong passphrase rejected and correct passphrase unlocks |
| Isolate saved credential destinations | The unlocked fixture key is available only for its exact provider and endpoint |
| Complete setup and restart again | Created project remains available; completed setup draft stays cleared |
| Upload image manifest plus ZIP assets | Actual browser upload and project creation |
| Select asset-only brightness transform | Real Pillow transform; distinct content hashes |
| Inspect paired image previews | Both original and transformed image widgets present |
| Review transformed image | Known two-rectangle fixture and bound approval |
| Change μ with existing variants | Refusal before archive consent, successful archive after |
| Invalid input, connection and generation recovery | `tests/test_ui_release.py` AppTest journeys |
| All six modality settings | AppTest axis, parameter and transform controls |
| Separate target and generator | AppTest configuration and persistence; the Chromium fixture uses one model for both |
| Explicit/range/random μ and configurable repetitions | AppTest defaults, uncapped counts, reproducible grid and configuration persistence |
| Credential destination switching | Existing `tests/test_ui.py` AppTest journeys |

Generated wording is never automatically claimed to preserve semantics. The
browser test saves the untouched model draft, then explicitly edits a known
arithmetic paraphrase and records a fixture reviewer before evaluation. This
exercises the same correction and approval steps a user performs. The separate
model release script retains generated drafts and a ledger of reviewed
corrections, then evaluates that approved corpus through the actual model.

A high score is **not** a release-test assertion. Model mistakes and malformed
answers are valid benchmark findings. Missing requests, incorrect provenance,
broken controls or report inconsistencies fail the release gate.

Evidence includes a Playwright trace, named screenshots of setup, settings, costs,
history, results and recovery, a screenshot of the real CLI report, `restart-result.json`, a Streamlit log,
original generated CSV, reviewed/imported CSVs, report ZIP and score JSON.
This verifies Chromium on the release runner. It does not claim Safari/mobile
coverage or real hosted-provider credentials.
The inventory describes release-gate assertions; consult the linked workflow
result for their observed pass/fail status.


## Additional modality checks

Each additional Chromium run creates a project, uploads a manifest and asset,
checks a transformed file before approving it, probes the real model, evaluates,
verifies and downloads Markdown, PDF and ZIP evidence. The installed CLI
independently verifies the dashboard run, repeats the evaluation, compares both
runs and builds a fresh project from the same inputs. For numeric CSVs, a
loopback recorder compares the actual request JSON across the three evaluations
and checks raw replies against each export. Two model calls can yield different
answers even when all saved results verify. Start the [local video target](../../docs/release-verification.md#media-inference)
and use the same Python environment in another terminal.

```sh
CHAMELEON_BROWSER_TESTS=1 CHAMELEON_MEDIA_TEST=1 CHAMELEON_MEDIA_MODALITY=video \
CHAMELEON_MODEL_BASE_URL=http://127.0.0.1:8090/v1 \
CHAMELEON_MODEL_ID=microsoft/xclip-base-patch32 \
CHAMELEON_BROWSER_ARTIFACTS=browser-artifacts/video \
python -m pytest tests/browser/test_media_inference.py -v --junitxml=video.xml
python -m scripts.check_release media-browser video.xml
```

For image and audio, use the corresponding [model ID](../../docs/modalities.md#local-media-models)
and server. For `time_series` or `sensor`, use the text suite's Qwen endpoint
and model ID. Each modality has its own evidence directory and JUnit result.
