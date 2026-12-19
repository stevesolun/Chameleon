# One kernel, two interfaces, six modality modules

The dashboard and CLI use the same `BenchmarkKernel`. A project records its modality, μ grid, variant count, transformation, generator and target connection. Changing interfaces does not create another copy of the experiment or a different score.

A **modality module** owns input validation, transformations and the checks required by its data. A **provider adapter** owns the request format for the selected model. A model can therefore be evaluated on the same saved image variants through different providers, without regenerating the benchmark.

## Responsibilities

| Component | Responsibility | Source |
| --- | --- | --- |
| Kernel | Register modules; create/load projects; read and change settings; generate, review and evaluate; locate reports | [`kernel.py`](../chameleon/kernel.py) |
| Text module | Fixed-choice question import, wording changes and text evaluation | [`modules/text.py`](../chameleon/modules/text.py) |
| Media modules | Image, audio, video, time-series and sensor inputs; paired assets; media transformations and multimodal evaluation | [`modules/media.py`](../chameleon/modules/media.py), [`media/`](../chameleon/media/) |
| Local media server | Load one pinned CPU model, decode the complete upload, rank supplied choices and optionally log per-choice scores | [`server.py`](../chameleon/media/server.py), [`decoding.py`](../chameleon/media/decoding.py) |
| Provider adapters | Selected provider credentials, model requests and transport capability checks | [`models/providers.py`](../chameleon/models/providers.py), [`models/multimodal.py`](../chameleon/models/multimodal.py) |
| Scoring | Question-balanced accuracy, coverage, uncertainty, paired failure evidence and experiment fingerprints | [`benchmark.py`](../chameleon/benchmark.py) |
| Run records | Persist inputs, attempts, responses and events; validate and resume interrupted evaluations | [`runs.py`](../chameleon/runs.py) |
| Local storage | Persist unfinished setup and uploads; separately encrypt destination-bound provider keys with a user passphrase | [`storage.py`](../chameleon/storage.py) |
| Usage and pricing | Retain reported usage; estimate generator and target cost with explicit token assumptions and dated sources | [`models/pricing.py`](../chameleon/models/pricing.py) |
| CLI | Parse commands, invoke the kernel and render settings/reports in the terminal | [`cli/`](../chameleon/cli/) |
| Dashboard | Edit the same settings, preview assets, record reviews and display the same saved reports | [`ui.py`](../chameleon/ui.py) |

## Experiment lifecycle

1. **Import.** Validate each original question, its ordered choices and one correct label. Media projects also require a local asset and explicit task invariants. Copy assets into the project and record content hashes.
2. **Configure.** Save the μ grid, number of variants, experiment axis, transform and parameters. Baseline μ = 0 remains unchanged. A settings change that invalidates saved variants requires an explicit reset; existing reports remain records of their original runs.
3. **Generate.** Question changes use the selected text generator. Media changes use the modality's transformation with a recorded seed and parameters. The `joint` sweep changes both at the same μ. Each generated file has its own content hash and provenance.
4. **Review.** Compare each presented question and asset with the original. Structural checks protect the fixed key and choices; a named reviewer decides whether the same answer is still valid. Approval is bound to the reviewed content, so edited content needs another review.
5. **Evaluate.** The selected target receives the presented question, ordered choices and, for media projects, the presented asset. It does not receive the answer key or review rationale. Unsupported transport combinations fail explicitly. Successful and invalid-format responses are saved as completed attempts; an interrupted run can resume unresolved rows after its saved input and connection checks pass.
6. **Report.** Save one isolated run containing the exact results and experimental design. Both the dashboard and `chameleon report` read it. Transport failures, incorrect answers and unreviewed variants remain distinguishable.

## Shared Python API

This example inspects an existing project without making a model request:

```python
from chameleon.kernel import BenchmarkKernel

kernel = BenchmarkKernel(projects_dir="Projects")
project = kernel.load_project("first-run")
print(kernel.list_modules())
print(kernel.get_settings(project))
variants = kernel.load_variants(project)
validated = kernel.validate_variants(project, variants)
print(len(validated), "paired rows")
```

Use `kernel.configure(...)` to change settings and `kernel.review_variants(...)` to record review decisions. `kernel.generate_variants(...)` and `kernel.evaluate(...)` dispatch to the project's registered module. Credentials are supplied at execution time or resolved from the selected provider's environment variable; they are not experiment settings.

## Add another module

Implement the lifecycle used by `BenchmarkModule`: `validate_input`, `create_project`, `validate_variants`, `generate_variants` and `evaluate`. Supply a lowercase `module_id`, title and description, then call `kernel.register_module(instance)`. The registry rejects duplicate or incomplete modules. `kernel.list_modules()` lists executable modules, not a roadmap.

An extension must define what remains unchanged, how μ maps to a reproducible transformation, how the target receives the input, and what evidence a reviewer must inspect. Reuse the common report fields and include modality-specific provenance. Never reuse a text transport by silently dropping an image, audio track or timestamp.

See [modality inputs and transformations](modalities.md) for the built-in modules, input formats and model transport limits.

See [saved runs, resume and costs](run-management.md) for execution history and the distinction between assumed budgets, catalog estimates and reported usage.
