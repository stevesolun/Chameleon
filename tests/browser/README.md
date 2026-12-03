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
| Choose custom μ grid, save experiment | Browser controls and saved settings |
| Select local endpoint and exact model ID | Browser creation and HTTP requests |
| Generate variants | Actual model call; original draft CSV retained |
| Review baseline and nonzero variant | Locked baseline, selected row, editable rewrite |
| Save wording, reject, approve | Exact authored arithmetic fixture, bound decisions |
| Download and import variants | Actual file controls; changed import loses old approval |
| Test connection | Actual local-model request |
| Evaluation consent and run | Disabled gate followed by actual model evaluation |
| Results and complete-run download | Coverage, model ID, score, CSV and ZIP contents |
| Upload image manifest plus ZIP assets | Actual browser upload and project creation |
| Select asset-only brightness transform | Real Pillow transform; distinct content hashes |
| Inspect paired image previews | Both original and transformed image widgets present |
| Review transformed image | Known two-rectangle fixture and bound approval |
| Change μ with existing variants | Refusal before archive consent, successful archive after |
| Invalid input, connection and generation recovery | `tests/test_ui_release.py` AppTest journeys |
| All six modality settings | AppTest axis, parameter and transform controls |
| Credential destination switching | Existing `tests/test_ui.py` AppTest journeys |

Generated wording is never automatically claimed to preserve semantics. The
browser test saves the untouched model draft, then explicitly edits a known
arithmetic paraphrase and records a fixture reviewer before evaluation. This
exercises the same correction and approval steps a user performs. The separate
model release script measures untouched generated variants as provisional data.

A high score is **not** a release-test assertion. Model mistakes and malformed
answers are valid benchmark findings. Missing requests, incorrect provenance,
broken controls or report inconsistencies fail the release gate.

Evidence includes a Playwright trace, full-page screenshot, Streamlit log,
original generated CSV, reviewed/imported CSVs, report ZIP and score JSON.
This verifies Chromium on the release runner. It does not claim Safari/mobile
coverage, real hosted-provider credentials, or real multimodal model inference.
