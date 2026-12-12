# General availability and support boundaries

The supported workflow for **Chameleon 2.1** is a local, single-operator text
benchmark. Run the dashboard or CLI from a tested Git checkout, use a local
OpenAI-compatible endpoint and keep the project on persistent storage. Both
interfaces use the same questions, reviewed variants, saved responses and score.
There is no account system. Keep the dashboard on a trusted machine.

## What to rely on

| Area | Release evidence | Boundary |
| --- | --- | --- |
| Local text | Qwen2.5-0.5B-Instruct on llama.cpp CPU, CLI and Chromium. Multiple choice, literal reference answers, pause and recovery, Markdown and PDF exports. | Test a new model with **Check connection**. A model may generate unusable rewrites or ignore the requested answer format. |
| Packaging | Installed wheel, Linux Docker dashboard, native Python tests on Linux, Windows and macOS. | Use Python 3.11 or 3.12 for a new installation. Desktop Docker variants and other browsers need their own validation. |
| Images | SmolVLM-256M receives six images with controlled brightness changes. | Preview. Two solid colors exercise the transport and scoring only. Inspect raw answers and model format compliance. |
| Time series and sensors | Qwen receives complete numeric CSV tables. The checks independently verify the answer after transformation. | Preview. No real-time streams or native sensor model inference. |
| Audio and video | Actual WAV and FFmpeg assets, transformations, review and adapter tests. | Preview pending a real audio or video model journey. |
| Hosted providers | Offline SDK tests and a separate opt-in matrix for exact provider and model selections. | Confirm each specific route against a live account before relying on it. Skipped routes give no evidence of service availability. |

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
