# Kernel and benchmark modules

A **modality module** defines what counts as a valid benchmark item, how to produce a variant and how to present that item to a model. A **target provider** supplies the model that answers it. For example, the same text module can evaluate Claude and Gemini on an identical set of variants. Changing the target leaves the original questions, choices and answer keys in place.

## Follow a text benchmark

| Stage | Responsibility | Implementation |
| --- | --- | --- |
| Select the module | Look up the registered module for the project’s modality. Only text is built in today. | [Benchmark kernel](../chameleon/kernel.py) |
| Create the project | Normalize the uploaded data, check option labels and keys, and save one record per original question. | [Text module](../chameleon/modules/text.py), [dataset validation](../chameleon/core/datasets.py) |
| Generate or import variants | Keep an exact original at μ = 0. For other levels, use the default Mistral runner, choose another hosted or local generator through the shared adapters, or import prepared stems with their original question IDs. | [Text module](../chameleon/modules/text.py), [provider-based generator](../chameleon/distortion/generator.py), [Mistral runner](../chameleon/distortion/runner.py) |
| Review | Anchor each variant to the project's original choices and key. A reviewer checks whether the rewritten stem preserves their meaning. | [Text module](../chameleon/modules/text.py), [review interface](../chameleon/ui.py) |
| Evaluate | Submit each presented stem and its choices to the target. Record response, normalized answer and completion status for every item. | [Direct evaluator](../chameleon/evaluation/direct.py) |
| Connect the provider | Resolve a provider name and its credential for the selected generation or evaluation operation. Native Claude, Gemini, Grok and OpenRouter use LiteLLM. OpenAI and compatible endpoints use the OpenAI SDK. A Python callable can supply the answer directly. | [Provider adapters](../chameleon/models/providers.py) |
| Score and report | Pair by original question ID, weight the level accuracies, resample whole questions and export item-level evidence. | [Scoring and reports](../chameleon/benchmark.py) |

## Check prepared variants in Python

After running `chameleon demo`, this example loads its project and validates the prepared variants against its original records. It runs locally without a model credential.

```python
from pathlib import Path

import pandas as pd

from chameleon.kernel import BenchmarkKernel

projects = Path("Projects")
kernel = BenchmarkKernel(projects_dir=projects)
project = kernel.load_project("demo")
variants = pd.read_csv(
    project.distorted_data_dir / "distortions_complete.csv",
    dtype={"question_id": str},
    keep_default_na=False,
)
validated = kernel.validate_variants(project, variants)
print(len(validated), "validated rows")
```

The expected count for the bundled fixture is 36. Structural validation confirms fields and pairings. It cannot decide whether a new phrase subtly changes an answer, which is why the review interface shows the original alongside each rewrite.

## Add a modality

Implement the module lifecycle used by the kernel and register an instance with `kernel.register_module(...)`. A module has a lowercase identifier, a title and a description, validates its own input, creates projects, generates and validates variants, and evaluates them. Register a module only after it can actually serve those operations. Call `kernel.list_modules()` to inspect the active registry. The built-in text module is a working example.

For a new media modality, specify the task invariant first. For instance, a left/right image question and a count-the-cats question have different requirements for a flip or crop. The [modality contracts](modalities.md) describe immutable media references, question and media perturbations, review evidence and future adapter requirements.
