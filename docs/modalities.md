# Modality modules

Chameleon currently runs **text multiple-choice benchmarks**. Image, audio, video,
time-series, and sensor modules are planned extensions, not available model integrations. The
contracts in [`chameleon/modalities.py`](../chameleon/modalities.py) define the
boundary for those extensions without changing the working text CSV format.

The shared question is: **does the model retain the correct answer when the
presentation changes while the underlying task stays the same?** The answer
choices, their order, the correct label, and the task remain fixed for every pair.
Only the presentation is allowed to change.

## Separate the experiment axes

Use two strengths rather than combining unrelated perturbations into one μ:

| Experiment | Question strength | Media strength | What changes |
|---|---:|---:|---|
| Baseline | 0 | 0 | Nothing |
| Question only | >0 to 1 | 0 | Wording, structure, controlled typos |
| Media only | 0 | >0 to 1 | A validated media transformation |
| Joint | >0 to 1 | >0 to 1 | Both channels independently |

Every strength is finite and in [0, 1]. Zero means unchanged, not a weak random
augmentation. Media strength is specific to the transformation family. A blur
level of 0.5 and an audio-noise level of 0.5 are not intrinsically comparable.
Calibrate and version those schedules before comparing models.

For multimodal results, show a question-strength × media-strength accuracy matrix
and per-transformation failures. Keep these separate from the text-only Chameleon
Score until the weighting and sampling policy for that module are explicitly
specified and validated. Do not silently average incompatible modality scores.

## What each module must preserve

| Module | Possible transformations | Example task-specific validation |
|---|---|---|
| Text, working | Paraphrase, changed syntax, unambiguous typos | Same factual constraints, units, negation and unique correct option |
| Images, planned | Flip, mild blur, lighting/compression | Counting cats requires both cats to remain distinguishable. A flip can invalidate a left/right answer. A crop may remove the counted object. |
| Audio, planned | Gain, noise, encoding, controlled speed | Speech remains intelligible; speaker identity/count, order, timing or pitch must be preserved whenever the question depends on them. |
| Video, planned | Encoding, frame-level appearance changes | Counted events and temporal order remain observable. Frame sampling can hide a dog or duplicate a tracked animal. Define whether the question counts unique animals or appearances. |
| Time series, planned | Calibrated noise, encoding or representation changes | Preserve timestamp order, sampling interval, units and the queried trend, event, or forecast target. Resampling must not erase peaks or create new events. |
| Sensors / physical AI, future | Calibrated noise, coordinate transforms, sampling changes | Preserve the task, timestamps, units, reference frame and event observability; respect calibration and physical constraints. |

A transform may be valid for one task and invalid for another. A generator cannot
declare answer preservation merely because it produced a file. Reject or repair
ambiguous variants; never change the ground truth to make them pass.

## Extension contract

The dependency-free records and protocols provide these boundaries:

1. `BenchmarkItem` holds the original question, fixed ordered choices, correct
   label, modality, immutable content references and explicit task invariants.
2. `VariantGenerator.generate(original, plan)` returns a `BenchmarkVariant` with
   transformed input and versioned `TransformRecord` provenance, including seed
   and JSON parameters. Preserve source assets; never overwrite them.
3. `validate_variant_structure` checks IDs, choices, key, modality, declared
   invariants, and the untouched axes. It checks content hashes, not media meaning.
4. `SemanticValidator.review(original, variant)` returns a named review decision
   with an explanation. Approval is bound to the exact variant fingerprint, so
   editing a reviewed question, asset, plan or provenance invalidates that review.
   `require_approved_variant` enforces this before an extension evaluates a variant.
5. `TargetAdapter.answer(question, choices, assets)` sends only the question,
   choices and assets to the target. It receives neither the answer key nor the
   validation rationale. A future adapter declares supported input formats and
   capabilities and records preprocessing details for reproducibility.

These media contracts do not implement a media runner or automatic plugin loader.
The real [`BenchmarkKernel`](../chameleon/kernel.py) registers the working
[`TextModule`](../chameleon/modules/text.py) and dispatches project creation,
generation, review validation and evaluation to it. An extension is explicitly
registered with `kernel.register_module(instance)` and must implement the same
lifecycle; `kernel.list_modules()` reflects those executable registered modules.
The built-in `available_modalities()` helper returns only text, while
`require_available_modality` rejects planned built-ins with an explicit error.
The text module uses its validated tabular schema and a provider adapter or Python
callable; `answer_fn(question, options)` is the text-only target boundary.

## Rollout and acceptance criteria

Start with image question-only evaluation on fixed assets, then add reviewed image
transforms and joint experiments. Follow with audio, video, time series and sensors.
For each module, ship a small annotated offline fixture, a real target adapter,
transformation-specific validation, and a review screen before advertising support.

An accepted module must demonstrate:

- An unchanged baseline and reproducible pairing with every variant.
- Tests proving the key and ordered choices cannot change and no key reaches the target.
- Task-aware human or independently evaluated semantic review with rejection reasons.
- Coverage reporting for rejected variants, unavailable model capabilities and transport failures.
- Explicit media preprocessing, sampling and temporal-identity policies.
- Confidence intervals resampled by original question/asset rather than treating
  correlated variants or video frames as independent examples.

Success is empirical evidence of robustness on the reviewed task distribution.
It is not proof of general understanding, and results from different question sets,
media schedules or review policies should not be presented as directly comparable.
