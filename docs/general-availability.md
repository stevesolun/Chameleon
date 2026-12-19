# General availability and support boundaries

Chameleon supports **six local benchmark types** in the dashboard and CLI.
Use a trusted single-operator machine and keep projects on persistent storage.
Each project fixes one input type and one reviewed transformation schedule.
Questions, reviewed inputs, raw responses and scores are shared across interfaces.

## What to rely on

| Input | Tested local target | Scope |
| --- | --- | --- |
| Text | Qwen2.5-0.5B-Instruct through llama.cpp | Multiple choice and literal reference answers. Review generated wording before scoring. |
| Image | CLIP ViT-B/32 | Multiple-choice classification of a single still. A separate SmolVLM test records generative answers and output cutoffs. |
| Audio | CLAP HTSAT unfused | Multiple-choice sound recognition, up to 10 seconds of PCM WAV mixed to mono at 48 kHz. |
| Video | X-CLIP base patch32 | Multiple-choice recognition using eight frames across the full timeline. It ignores sound and can miss brief events. |
| Time series | Qwen through llama.cpp | The question and complete numeric CSV are sent as text. |
| Sensors | Qwen through llama.cpp | Recorded measurements and optional units. Live device control is outside this workflow. |

[Start the local models](modalities.md#local-media-models) using the native Python installation.
The three media classifiers rank a fixed set of choices. A generative model is required for
free-form answers or rewriting question text. The web app has no account system.
Keep it local. The optional media server listens on loopback and handles one prediction at a time.

The test suite exercises Chromium on Linux, the Linux Docker dashboard, and
native Python tests on Linux, Windows and macOS. Use Python 3.11 or 3.12 for the
model server. Test other browsers, custom endpoints and every hosted provider/model
combination on the intended setup. Hosted checks are opt-in and may incur charges.

See [release verification](release-verification.md) for commands and the exact
coverage in the two GitHub Actions workflows. A successful test run establishes
that Chameleon recorded and scored the responses correctly. Model accuracy is
allowed to be low.

## Before a large evaluation

1. Use a fresh directory and record the checkout with `git rev-parse HEAD`.
   Follow the [installation guide](../README.md). Keep keys in the encrypted
   vault or environment, separate from reports and project exports.
2. Start with a few questions that include an easy known answer and a case where
   wording matters. Check the imported answer key, target reply, generator,
   request count and prices. Unknown prices require your own budget check.
3. Review each variant. Correct any changed answer, missing condition or
   misleading media transformation. Inspect the wording diagnostic. A large μ
   alone provides no guarantee that the wording changed substantially.
4. Freeze the reviewed inputs before evaluating a second model. Read the raw
   correct count, answer format, coverage and [per-μ calculation](scoring.md)
   alongside the headline. Use `chameleon verify` and `chameleon compare` to
   check saved evidence and obtain a paired difference.
5. Store the entire project privately. Treat logs, question sets, raw answers
   and report ZIPs as sensitive. Share only reviewed exports.

## Upgrading and recovering

Pause active operations and wait for their checkpoint. Stop the dashboard,
back up the full projects directory and retain the old checkout and environment.
Install the new checkout in a separate directory. Test against a copy of one
project. Verify a completed direct run, export its reports and launch a small
new run. Legacy reports may lack a journal or supported fingerprint. Preserve
them with the version that wrote them. To roll back, stop the new process and
reopen the untouched backup with the original version.

If a provider connection drops, [inspect the saved run](run-management.md)
before resuming. A completed, persisted response is reused. A request accepted
by the provider immediately before a crash can still be charged twice.

## Before publishing model rankings

Use enough independent original questions across the intended domains. Record
selection rules, review decisions, model revisions, scoring policy and all
excluded questions. Have a second reviewer check meaning and difficulty at
each μ. Quantify reviewer agreement and repeat inference to measure run-to-run
variation. A trial median across many rewrites of one question cannot substitute
for independent questions. The small release fixtures exercise software and
should never be used as a model leaderboard.
