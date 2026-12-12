# Progress, saved runs and costs

The dashboard and CLI share the same projects and execution records. A completed run keeps its own inputs and report. Starting another target model does not replace earlier evidence.

Unfinished setup also persists across restarts. Provider keys can be stored separately in a passphrase-encrypted vault; see [saved setup, API keys and backups](storage.md). Unlock the vault before resuming a hosted run, or supply its configured environment variable as usual.

## Review, check and launch

```sh
chameleon plan -p first-run --all-questions
chameleon connect -p first-run --role generator --json
chameleon connect -p first-run --role target --json
chameleon launch -p first-run --yes
```

`plan` shows the saved dataset, question types, exact μ grid, N, model connections,
transforms, scoring, request counts and cost assumptions. It makes no model
request; `--json` exports the plan. Without `--all-questions`, the preview is
limited and reports how many questions it shows.

To carry explicit budget assumptions into execution, export a JSON plan or
estimate and pass `launch --estimate-file FILE`. The saved quote is retained when
continuing; changing cost assumptions must not silently change a recorded run.

Connection checks send one bounded diagnostic request per checked connection.
Their receipts show the request, actual reply, destination, time and available
usage. A reply establishes that this model answered that request; it does not
establish correctness or support for every input. Diagnostics are outside the
benchmark's score and evaluation usage totals and can incur provider charges.
CLI receipts are saved under the project's `connection_checks/` directory.

`launch` checks the connections and starts generation. Generation ends at
`needs_review`: inspect and approve each variant before continuing to evaluation.
Reviewing the setup does not approve rewrites that have not yet been generated.
The dashboard's Launch action follows the same review gate. Saving a project
without launching it makes no model request.

## Pause and continue an operation

```sh
chameleon operations -p first-run
chameleon pause -p first-run
chameleon continue -p first-run --yes
chameleon operations -p first-run --operation OPERATION_ID --logs --json
```

The dashboard runs generation and evaluation in a background worker and exposes
**Pause** and **Continue operation**. The CLI launch/continue command stays in
the foreground; another terminal can issue `pause`. Supply `--operation ID` to
select an earlier saved operation explicitly.
In the foreground CLI, Ctrl-C also requests a cooperative pause and waits for the
current request to settle.

Pause is cooperative. An already running provider request is allowed to finish
and save its response before the next request is stopped. The intermediate
status is `pausing`, then `paused`; pressing Pause does not cancel a provider
charge. Completed work is retained on Continue. Rate, quota and network failures
pause the operation for an explicit retry after the endpoint or account is
ready, rather than repeatedly sending requests in the background.

Continuing after generation requires approved variants and begins target
evaluation. Continuing a paused evaluation reuses its recorded run and completed
responses. A server restart does not silently restart model calls: reconnect or
unlock credentials and explicitly continue the saved operation. Runs History
retains the per-request evidence; operation records describe the workflow stage.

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

## Check the saved evidence

Run `chameleon verify -p first-run --run RUN_ID --json` or click **Verify saved
run** in Results. This read-only check reconstructs completed rows from the
journal, checks their inputs and answers, and compares the recalculated score,
coverage and usage with the saved run. An intact interrupted run can pass
verification while its score is withheld. Unreviewed results remain provisional.
A passing check establishes internal consistency. Human review still decides
whether a rewrite preserved the question and answer.

New checkpoints include the length and SHA-256 digest of the saved journal
prefix. If that prefix is missing, shortened or altered, resume stops before
new requests. Keep the project together, including its logs. Restore a complete
backup if verification fails. Avoid deleting the journal or editing the score
to force a restart. Older checkpoints can only be checked against the evidence
they recorded. These checks cannot authenticate an untrusted project.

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
