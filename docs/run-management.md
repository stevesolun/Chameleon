# Progress, saved runs and costs

The dashboard and CLI share the same projects and execution records. A completed run keeps its own inputs and report. Starting another target model does not replace earlier evidence.

Unfinished setup also persists across restarts. Provider keys can be stored separately in a passphrase-encrypted vault; see [saved setup, API keys and backups](storage.md). Unlock the vault before resuming a hosted run, or supply its configured environment variable as usual.

## Inspect and resume

```sh
chameleon runs -p first-run
chameleon runs -p first-run --json
chameleon runs -p first-run --run RUN_ID --logs
chameleon evaluate -p first-run --resume RUN_ID
chameleon report -p first-run --run RUN_ID
```

Choose the saved run ID printed by the original evaluation. Resume reuses completed responses from that run and attempts unresolved rows. It validates the saved experiment and target connection before continuing. Changing questions, choices, assets, scoring or the target requires a new run instead of mixing results.

Execution events preserve row attempts, completed results, failures and reported usage. A successful response and an invalid-format response are both completed model requests; neither is repeated just because evaluation resumes. Failed or unfinished requests remain unresolved until retried. An interruption after the provider accepted a request but before the client saved its response can still require another request. The journal cannot guarantee provider-side exactly-once execution across that boundary.

The UI displays progress for the active operation and lets you inspect saved runs and their events. Reopening a report makes no model request. Reports retain missing coverage and withhold the headline score until every required response is available and the review requirements are satisfied.

## Continue generation

Run `chameleon distort -p first-run --yes` again to fill missing variant components. The saved variant table remains authoritative, including wording you edited and reviewed. Completed variants are skipped. For joint media experiments, a saved transformed asset is reused when only the question needs another attempt, and a valid question is retained when its asset transformation failed.

Each invocation that has work to do creates a generation journal in the project's `results/generation/` directory. It records individual rewrite attempts and local transformation events. Local image, audio, video and numeric transformations do not consume model tokens. Generation progress counts the pending slots attempted in that invocation; failed slots remain visible for repair or a later attempt.

An evaluation ZIP includes `generation_run.json` and `generation_events.jsonl`
from the latest generation invocation when evaluation starts. Earlier generation
invocations remain available in Runs History. This snapshot's usage and cost
cover that invocation, not the combined cost of every earlier generation session.

## Estimate before calling a model

```sh
chameleon estimate -p first-run
chameleon estimate -p first-run --refresh-prices
chameleon estimate -p first-run --input-tokens 700 --output-tokens 40 \
  --generator-input-tokens 800 --generator-output-tokens 100 --json
```

The calculator separates the target and generator. Target request count is `Q × (1 + M × N)`. Question-generation attempts are additional; asset-only transformations do not call a wording generator. Connection checks are separate requests.

Token counts before execution are explicit assumptions. OpenRouter prices come from its public model catalog. Other supported hosted-provider estimates use the identified LiteLLM maintained catalog. A refresh is explicit, and the result records its source and retrieval date. Stale, missing and unmatched prices remain visible; a different model's price is never silently substituted.

For an exact local/custom endpoint, enter manual rates if appropriate:

```sh
chameleon estimate -p local-run --input-rate 0 --output-rate 0 \
  --generator-input-rate 0 --generator-output-rate 0
```

Rates are USD per million tokens. An explicit zero means a zero API rate for the estimate, not zero electricity or hardware cost. Without a known or manually supplied price, cost remains **unknown**, rather than zero.

## Measured usage after execution

When a provider returns token usage, request/response identifiers or a charge, the run records those reported values. Provider-reported charges, catalog-based estimates and assumed pre-run budgets are different quantities. Missing usage is not fabricated. Local llama.cpp can report tokens without reporting a monetary charge.

Media tokenization, caching, context tiers, routing and provider-specific charges can differ from a simple input/output-token estimate. The report retains the available pricing provenance and usage coverage so the estimate can be assessed against what was actually returned.
