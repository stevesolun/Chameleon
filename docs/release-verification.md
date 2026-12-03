# Release verification

Chameleon has two complementary release gates. The ordinary CI workflow tests
the package, shared kernel, CLI and dashboard on Linux, macOS and Windows. The
real-model workflow downloads a pinned public model, starts a CPU inference
server and exercises the actual CLI and Chromium dashboard over HTTP.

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

The script independently recomputes each trial's accuracy, the median at each
μ, and the final uniformly weighted score from the saved responses. It also
writes `answer-policy-comparison.json`: strict and choice-aware parsing of those
identical raw responses, with no additional inference. Formatting failures stay
visible even when a verbose but unambiguous choice receives correctness credit.
See [the score calculation](scoring.md) for formulas and a worked example.

The browser journey uploads questions, creates a project, changes settings,
generates actual model drafts, edits and reviews wording, imports a changed
review file, checks the connection, evaluates and downloads the report ZIP.
An image journey uploads a ZIP, transforms the image, checks paired previews,
reviews the result and archives drafts when the experiment changes.

## Coverage and evidence

| Layer | Release check |
| --- | --- |
| CLI | Every command's help, entrypoint, settings, validation, generation, resume, review/import/export, connection, evaluation, terminal/JSON reports, cancellation and project deletion |
| Review integrity | Baseline, choices and answer keys stay fixed; edited content loses approval; rejected/unreviewed variants are blocked by default |
| Experiment design | Mandatory baseline; default 10 nonzero μ levels × N=10; explicit/range/seeded-random grids; more than 1,000 levels and N above 100; persistent trial slots reused across models |
| Scoring | Independent trial-median arithmetic, per-μ means/medians/counts/contributions, selected aggregation and weights, cluster-bootstrap confidence intervals, format compliance, coverage, fingerprints and retained earlier reports |
| Dashboard | Streamlit widget journeys plus actual Chromium uploads, clicks, downloads and local-model HTTP requests |
| Media | Every implemented transform and each question/media/joint axis using actual image, PCM WAV, FFmpeg video and numeric CSV assets |
| Provider adapters | SDK serialization, routing, credential isolation, unsupported transport rejection; real local OpenAI-compatible inference |
| Installation | Wheel in a clean environment outside the checkout; Docker build, launcher health check, persistence and installed media tests |
| Platforms | Linux Python 3.9/3.11/3.12, macOS Python 3.12 and Windows Python 3.12 regression jobs; Linux x64 Docker and browser/model jobs |

The exact browser action inventory is in
[`tests/browser/README.md`](../tests/browser/README.md). Run the ordinary suite
with `python -m pytest tests`. Real-browser tests are opt-in and do not download
or launch a model during ordinary test collection. Video tests require FFmpeg;
the Docker release job includes it and runs these tests without that omission.

GitHub Actions retains the `real-model-release-evidence` artifact for 30 days:
model identity and hashes, original/generated/reviewed CSVs, command transcript,
raw target responses, score JSON, answer-policy comparison, Markdown reports, browser screenshots and
Playwright traces. Keep or download these artifacts when publishing a release.

## What a passing gate means

These checks establish the observed software journeys and data integrity. A high
model score is not required: incorrect answers and invalid formats are legitimate
benchmark results. A tiny model may need its generated drafts corrected during
review. Semantic review is still required for each new dataset and transformation.

Live local text inference does not certify every hosted vendor or a particular
audio, image or video model. Media lifecycle tests use explicitly identified
Python targets that compute answers from real assets; they do not impersonate
multimodal LLMs. The browser gate covers Chromium on Linux, not Safari, mobile
devices or every possible setting combination. Scores on three example questions
are an integration test, not a publishable comparison of model capability.
