# Release verification

Chameleon has two complementary release gates. The ordinary CI workflow tests
the package, shared kernel, CLI and dashboard on Linux, macOS and Windows. The
real-model workflow downloads pinned public models, runs CPU inference
and exercises the actual CLI and Chromium dashboard over HTTP. See the
[support boundaries](general-availability.md) before interpreting the results.

## Release decision

For [all six local modalities](general-availability.md), check **both workflows on the
same revision**. The real model job builds a wheel and installs it outside the
source checkout. It checks the imported package, version and installed archive
digest, then runs the CLI, Chromium and disk recovery against that installation.
The release artifact includes the wheel, its SHA-256 in `evidence/wheel.json`,
the dependency inventory and separate browser and recovery JUnit results.
Require the five original browser journeys, five additional modality journeys,
three audited media jobs and the 10,100-response recovery test to pass. A skipped required case fails the job. A green optional
provider job alone says nothing about a live account. Read its route matrix.

## Publishing 2.2.0

The two test workflows only collect evidence. The separate `publish.yml` job
runs on the version change merged into `main` with the title
`Release Chameleon v2.2.0 (#4)`. A maintainer can also dispatch it on `main`.
It waits for both push workflows on that exact commit and checks that the
commit is still current. Only then does it create the stable GitHub release
and tag, download the published files and compare their checksums with the
tested wheel and source archive in `chameleon-distribution`.

For PyPI, configure a trusted publisher for `chameleon-eval` with owner
`stevesolun`, repository `Chameleon`, workflow `publish.yml` and environment
`pypi`. The upload job uses GitHub's short-lived identity and verifies the
two published file digests against the same checksum file. If only PyPI fails,
correct the publisher settings and rerun failed jobs on the original workflow
while its artifacts are available. Keep the existing tag and packages intact.
A changed commit or rebuilt package requires fresh verification.

## Media inference

The release workflow runs separate image, audio and video jobs on CPU. Each
installs the same project wheel, checks its digest, loads a pinned model
and sends actual bytes to the local server. To reproduce one job from a checkout,
start this in a terminal with a fresh Python 3.11 or 3.12 environment and FFmpeg.
On Linux, installing the CPU build of PyTorch first reduces the download.

```sh
python -m pip install -e '.[dev,ui,local-media]' playwright
python -m playwright install chromium
python -m chameleon.media.server --modality video --audit trial/inference.jsonl
```

Run the next command from the same checkout in a second terminal with the same
environment. Use a fresh output directory for each run.

```sh
python -m scripts.release_media --root trial --modality video --audit trial/inference.jsonl
```

The generated public inputs are two colored tiles, a pure tone and broadband
noise, or two clips of moving squares. Only the input file distinguishes the
correct choices within each task. Each job checks the original and the two
transformed versions independently by decoding the pixels, waveform or video
frames. It stops after two committed replies, verifies that the incomplete
score is withheld and resumes in a fresh kernel. Six distinct predictions
must agree with the server's logged hashes, revision and highest-scoring
choice. The raw scores must differ between the two assets at each μ.
Only the pinned video target samples eight frames. The test checks the
specific frame indices used for the 16-frame clips.

Inspect `evidence/<modality>/journey.json` under the chosen root for the
verified score and summary. Each corresponding Actions artifact contains the
report, raw answers, audit and Playwright trace. See [browser reproduction](../tests/browser/README.md#additional-modality-checks).
The original Qwen job also runs Chromium on time series and sensor projects.
A successful release workflow requires a real request for every input type.
No hosted inference is required.

## Reproduce the real model journey

The Linux x64 release runner uses Qwen's official
[Qwen2.5-0.5B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF),
Q8_0 weights: **675,710,816 bytes**, with **0.49 billion parameters** according
to the original model card. Both the model revision and the official llama.cpp
binary are pinned and SHA256-verified by `scripts/release_model.py`. Model
weights and runtime downloads are excluded from Git and the installable package.

```sh
python -m pip install -e '.[dev,analysis,ui,media]' playwright
python -m playwright install --with-deps chromium
python scripts/release_model.py download
python scripts/release_model.py serve
```

Keep the server running in that terminal. In another terminal using the same
Python environment, run:

```sh
python scripts/release_model.py journey
CHAMELEON_BROWSER_TESTS=1 \
CHAMELEON_BROWSER_ARTIFACTS=.release-test/browser \
python -m pytest tests/browser -v -s
```

The first command exercises three original questions at μ = 0, 0.5 and 1,
two variants per nonzero level, through the normal CLI: **15 target responses**.
This small release fixture explicitly overrides the product defaults of ten
nonzero μ levels and ten variants per level. It retains the actual
model-generated drafts, checks checkpoint resume and review enforcement, and
saves evaluation outputs and terminal reports. The raw drafts are preserved
before review. Exact previously inspected equivalent rewrites are retained;
missing or unsuitable drafts are explicitly replaced with authored paraphrases
through the normal CSV review workflow in that same project. A per-row ledger
records every retained draft and every correction. The final run requires
approved wording and complete real inference, without claiming that the tiny
model produced every final rewrite. Unknown new wording is never automatically
given semantic approval.

The same journey then runs three additional checks.

* **Default grid.** One fixed question and 100 reviewed, authored variants
  exercise all ten positive μ levels with ten trials per level plus the
  baseline. The test checks 101 distinct real responses, usage, trial medians,
  score and both document exports. A separate offline arithmetic test exercises
  10,100 simulated response rows. The authored fixture isolates evaluation
  from the small generator's ability to produce 100 distinct valid rewrites.
* **Numeric tables.** Two fixtures use Qwen on time series and sensor data,
  each at three levels. Independent checks ensure the peak time and ordering
  of the two sensors remain unchanged. Inputs are CSV text.
* **Vision.** A second loopback server uses pinned, hash-checked SmolVLM-256M
  weights and a vision projector. The six scored requests pair identical
  wording with two different correct answers at three brightness levels.
  Three separate unscored requests compare a text-only prompt with two
  image-first controls. Inspect response excerpts, parsing and output counts
  in the vision evidence. Only invalid responses with a provider-confirmed
  cutoff are replayed, once per affected image, with the same prompt and a
  128-token server limit instead of 32. This adds at most six unscored local
  requests. The evidence separates replies that stop naturally but still fail
  parsing from usable answers and further cutoffs. Use `python scripts/release_model.py journey --text-only`
  to omit the vision model while retaining the CSV-as-text checks.

The script independently recomputes each trial's accuracy, the median at each
μ, and the final uniformly weighted score from the saved responses. It also
writes `answer-policy-comparison.json`: strict and choice-aware parsing of those
identical raw responses, with no additional inference. Formatting failures stay
visible even when a verbose but unambiguous choice receives correctness credit.
See [the score calculation](scoring.md) for formulas and a worked example.

The direct CLI run requests both Markdown and PDF. The release check reads
the generated documents, extracts the text from each PDF page, and compares
the model name and score with the saved JSON. The browser journey downloads
both documents, checks the ZIP contents and opens that same run by ID in the
CLI. The CSV checks verify one row per question, level and trial, with blank
correctness for interrupted requests.

A separate reference-answer run uses a known equivalent rewrite. It compares
two real model replies with the literal answer after Unicode, case and
whitespace normalization. The test checks that the target prompt omits the
answer key and independently calculates the score from the raw responses.

The journey also interrupts another real evaluation after two responses have
been durably saved, then resumes it through a separate CLI process. It verifies
that each of the fifteen planned row identities was requested once, that the
first two stored responses remain unchanged, and that the journal's token totals
equal the provider-reported usage on those requests. This adds fifteen actual
target requests to the release check. It tests interruption after response
commit; an in-flight request can remain indeterminate across a crash.

Local endpoint costs are verified as unknown when no price was supplied. A
separate explicit-zero manual-rate estimate is labeled as an assumption rather
than a provider bill. The test does not call a paid cloud provider.

The first browser journey uploads questions and completes the four-step guided
setup, including Back navigation, model connection selection, experiment settings
and a pre-create cost estimate. It creates the project, changes saved settings,
generates actual model drafts, edits and reviews wording, imports a changed
review file, checks the connection, evaluates and downloads the report ZIP.
It also exercises the live-price refresh control, explicit manual-rate estimates,
run history and persisted event downloads. The dashboard verifies the first
run, then compares it with another evaluation of the same project from the
CLI. The downloaded comparison must match the CLI JSON exactly.
Separate target/generator configuration and persistence are covered by the
Streamlit AppTest suite; the Chromium journey uses the same model for both.
An image journey uploads a ZIP, transforms the image, checks paired previews,
reviews the result and archives drafts when the experiment changes.
A third browser journey places a local forwarding proxy in front of the real
model. It deliberately returns HTTP 503 for the second evaluation request, checks
that the incomplete score is withheld, loads the saved run connection and resumes.
The first completed response stays unchanged; only the unresolved request is retried.

The fourth browser journey is a restart test for unfinished setup and key storage.
It uploads a CSV and PNG, saves μ, N and the current setup step, and stores a
fixture key in the encrypted vault. It terminates and restarts the Streamlit
process, then checks restored uploads/settings and a locked vault. It tests an
incorrect passphrase, a successful unlock and exact endpoint isolation. Finally,
it creates the project, restarts the process again and checks that the completed
setup draft stays cleared. Its assertions and `restart-result.json` are part of
the release gate; the linked CI outcome determines whether they passed.

## Rehearse a large recovery without credentials

CI requires this test on the installed wheel. Locally, the opt-in disk test runs the kernel with a controlled Python answer function.
It builds 100 indexed copies of a known question, creates 10,100 response slots,
interrupts after 2,500 durable completions, verifies the partial evidence and
resumes through a new kernel. It checks each distinct prompt was submitted once,
recomputes the expected 65/100 and inspects Markdown and PDF. The temporary
project is removed on exit. This measures software behavior on a large journal.

```sh
CHAMELEON_RECOVERY_STRESS=1 python -m unittest tests.test_release_scale.DefaultGridTests.test_recover_10100_responses
```

## Coverage and evidence

| Layer | Release check |
| --- | --- |
| CLI | Every command's help, entrypoint, settings, validation, generation, resume, review/import/export, connection, evaluation, terminal/JSON reports, cancellation and project deletion |
| Review integrity | Baseline, choices and answer keys stay fixed; edited content loses approval; rejected/unreviewed variants are blocked by default |
| Experiment design | Mandatory baseline; default 10 nonzero μ levels × N=10; explicit/range/seeded-random grids; more than 1,000 levels and N above 100; persistent trial slots reused across models |
| Scoring | Independent trial-median arithmetic, per-μ means/medians/counts/contributions, selected aggregation and weights, cluster-bootstrap confidence intervals, format compliance, coverage, fingerprints and retained earlier reports |
| Dashboard | Four-step guided setup and advanced controls; actual Chromium uploads, clicks, costs, history, downloads and local-model HTTP requests; forced HTTP 503 and resume |
| Media | Every implemented transform and each question/media/joint axis using actual image, PCM WAV, FFmpeg video and numeric CSV assets |
| Provider adapters | SDK serialization, routing, credential isolation, unsupported transport rejection; real local OpenAI-compatible inference |
| Execution history | Real interruption after two committed responses, process restart, row-level resume without repeating saved successes, event history and usage reconciliation |
| Draft and key storage | Two actual Streamlit restarts; uploaded CSV/PNG and setup restored; vault relocked, passphrase/scope checks and completed-draft cleanup |
| Costs | Unknown local prices stay unknown; explicit manual rates remain estimates; provider token telemetry is distinct from monetary charges |
| Installation | Wheel in a clean environment outside the checkout; Docker build, launcher health check, persistence and installed media tests |
| Platforms | Linux Python 3.9/3.11/3.12, macOS Python 3.12 and Windows Python 3.12 regression jobs; Linux x64 Docker and browser/model jobs |

A fifth browser journey uses a controlled HTTP server to exercise manual
reference-answer entry, connection verification, launch consent, mid-request
pause, review, quota exhaustion and continuation. Its simulated answers test
recovery and are excluded from the real model results.

The exact browser action inventory is in
[`tests/browser/README.md`](../tests/browser/README.md). Run the ordinary suite
with `python -m pytest tests`. Real-browser tests are opt-in and do not download
or launch a model during ordinary test collection. Video tests require FFmpeg;
the Docker release job includes it and runs these tests without that omission.

GitHub Actions retains the `real-model-release-evidence` artifact for 30 days:
model identity and hashes, original/generated/reviewed CSVs, command transcript,
raw target responses, score JSON, answer-policy comparison, durable resume journal,
reported token usage, cost estimates, Markdown and PDF reports, `restart-result.json`, browser screenshots and
Playwright traces. Keep or download these artifacts when publishing a release.

For repository documentation, `scripts/export_release_evidence.py` emits only an
allowlist of the public fixture's Markdown, PDF, results CSV, score JSON and named screenshots. Each
base64 chunk includes a byte count and SHA-256 digest. It does not export general
logs, user project paths or credentials. The [checked example](example-report.md)
is a durable snapshot of real inference evidence.

The [verification record](example-evidence.json) identifies the passing
model and browser workflow, commit and SHA-256 values for the [Markdown](example-report.md),
[PDF](example-report.pdf), [response CSV](example-results.csv), [score JSON](example-score.json)
and screenshots. The CLI run includes a separate test with one reviewed rewrite
copied verbatim from the model's own output. That test runs the original and
rewrite through the review gate and checks both responses without any authored
replacement. The larger 15-response example records the origin of each rewrite.
The [guided setup](images/setup-wizard.png) and [saved settings](images/dashboard-settings.png)
captures come from that real Chromium journey; the README shows its results and
the separate CLI fixture's captured terminal report.

## Optional hosted-provider smoke checks

Hosted requests are disabled by default. Each selected route sends one small
public fixture, with a 64-output-token limit, a 30-second timeout and no automatic
retries. Supply an exact model ID that supports the requested input; no model is
guessed or silently substituted by Chameleon.

| Provider | Credential environment variable | Exact text-model environment variable |
| --- | --- | --- |
| OpenAI | `OPENAI_API_KEY` | `CHAMELEON_LIVE_OPENAI_MODEL` |
| Anthropic / Claude | `ANTHROPIC_API_KEY` | `CHAMELEON_LIVE_ANTHROPIC_MODEL` |
| Gemini | `GEMINI_API_KEY` | `CHAMELEON_LIVE_GEMINI_MODEL` |
| xAI / Grok | `XAI_API_KEY` | `CHAMELEON_LIVE_XAI_MODEL` |
| OpenRouter | `OPENROUTER_API_KEY` | `CHAMELEON_LIVE_OPENROUTER_MODEL` |
| Mistral | `MISTRAL_API_KEY` | `CHAMELEON_LIVE_MISTRAL_MODEL` |

With the chosen credentials and model IDs already in the environment, run:

```bash
CHAMELEON_LIVE_PROVIDER_TESTS=1 python -m unittest tests.live.test_provider_smoke -v
```

For another modality, set `CHAMELEON_LIVE_<PROVIDER>_<MODALITY>_MODEL`, where the
modality is `IMAGE`, `AUDIO`, `VIDEO`, `TIME_SERIES` or `SENSOR`. Mistral currently
supports text and numeric CSV through this adapter; its image, audio and video
routes explicitly skip. A real video fixture requires FFmpeg.

In GitHub Actions, store keys as repository secrets and exact model IDs as
repository variables with the names above. Enable the workflow's
`live_providers` input, or set repository variable
`CHAMELEON_LIVE_PROVIDER_TESTS=1` for trusted repository runs. Fork pull requests
cannot enable paid calls. Optional repository variable
`CHAMELEON_LIVE_MEDIA_MODELS_JSON` maps provider → modality → exact model ID, for
example `{"gemini":{"image":"YOUR_EXACT_MODEL_ID"}}`.

The `live-provider-smoke-evidence` artifact contains
`provider-matrix.json`: 36 provider/modality entries with passed, failed or
explicit skipped status. Missing credentials, missing model IDs, unsupported
transports and disabled opt-in are not successful validation. No raw SDK
diagnostics or credentials are exported.
When explicitly enabled, the gate fails if no route ran or if a selected
route was skipped. The matrix is written even if this configuration check fails.

The release workflow separately refreshes the public OpenRouter and LiteLLM
pricing catalogs, verifies exact lookups for six provider routes and retains
`pricing-probe.json`. This makes no model requests and does not establish model
availability or invoice accuracy. CI also retains the resolved Docker dependency
versions, `pip check` result and unsuppressed `pip-audit` advisories.

## What a passing gate means

These checks establish the observed software journeys and data integrity. A high
model score is not required: incorrect answers and invalid formats are legitimate
benchmark results. A tiny model may need its generated drafts corrected during
review. Semantic review is still required for each new dataset and transformation.

The local checks cover the specified text, image, audio, video and numeric fixtures.
Verify each additional provider and model with an actual sample before a study.
The browser gate covers Chromium on Linux. Safari, mobile devices and
other setting combinations may behave differently.
