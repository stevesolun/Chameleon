# Chameleon Benchmark Report

**Chameleon Score: 66.67 / 100**

Model: chameleon-ci  
Provider: openai-compatible  
Modality: text. Perturbation axis: question.  
Scoring version: `chameleon-repeated-v2`  
Dataset fingerprint: `ff8b3c5fc39f578b04abd922af939cf104f446083ea73a76f0f99e982dd44107`  
Experiment fingerprint: `aca89c6489a2d630445aae77209f900ede3aa2f9c66e2f4bb2145b5e5a32cc77`

Coverage: 15 / 15 requests.
Original questions: 3. μ levels: 0.0, 0.5, 1.0.
Reviewer-approved variants: 12 / 12.

## Execution and request accounting

Run: `20261203T101733223245Z-646edb13`. Status: `complete`. Resume count: 0.
Responses reused on this invocation: 0.
Request time (sum across attempts): 3.710 seconds.
Per-request events and responses are saved in `events.jsonl`; the immutable input snapshot is `inputs.csv`.
An interrupted in-flight request may have reached the provider without a committed response; explicit resume can repeat that request.
Usage: {"cache\_read\_tokens": 448, "cache\_write\_tokens": null, "input\_tokens": 861, "output\_tokens": 50, "reasoning\_tokens": null, "total\_tokens": 911}.
Usage coverage: {"cache\_read\_tokens": 15, "cache\_write\_tokens": 0, "input\_tokens": 15, "output\_tokens": 15, "reasoning\_tokens": 0, "reported\_requests": 15, "requests": 15, "total\_tokens": 15, "unavailable\_requests": 0, "unresolved\_requests": 0}.
Cost: {"estimated\_requests": 0, "estimated\_usd": null, "reported\_requests": 0, "reported\_usd": null, "unavailable\_requests": 15}.
Missing usage or charges are unknown. Estimated cost is separate from provider-reported cost; catalog/manual estimates use measured tokens at base rates without cache discounts.

## Sample counts

Target requests per model: `3 * (1 + 2 * 2) = 15` using `Q * (1 + M * N)`.
Q = 3 original questions; M = 2 nonzero μ levels; N = 2.
The baseline runs once per question: 3 baseline requests and 12 distorted requests.

Aggregation: `trial_median`. Level weighting: `uniform`. Answer policy: `choice`.

Strict label-format compliance: 5 / 15 (33.3%). Correct answers accepted despite extra answer text: 10. Content correctness and strict output-format compliance are reported separately.

## Experiment settings

Question μ levels: \[0.0, 0.5, 1.0\].
Media μ levels: \[0.0\].
Transforms: question wording.
Joint runs apply the same requested μ to question and media. The score is conditional on this design.

- axis: "question"
- levels: \[0.0, 0.5, 1.0\]
- modality: "text"
- mu\_generation: {"method": "explicit"}
- parameters: {}
- scoring: {"aggregation": "trial\_median", "answer\_policy": "choice", "weighting": "uniform"}
- seed: 0
- transform: "paraphrase"
- transport: {"max\_asset\_bytes": 8388608, "max\_table\_chars": 100000, "units": {}}
- variants: 2
- Observed generator: not recorded / not recorded
- Observed generator: openai-compatible / chameleon-ci
- Question wording origin: edited\_input (9 variants)
- Question wording origin: model\_generated\_reviewed (3 variants)

## Coverage and accuracy by condition

| Axis | Question μ | Media μ | Accuracy | Completed / expected | Questions |
|---|---:|---:|---:|---:|---:|
| baseline | 0.0 | 0.0 | 66.7% | 3 / 3 | 3 |
| question | 0.5 | 0.0 | 66.7% | 6 / 6 | 3 |
| question | 1.0 | 0.0 | 66.7% | 6 / 6 | 3 |

## Accuracy by distortion

| μ | Trials per question | Correct / expected | Completed | Mean | Trial median | Selected | Weight | Contribution / 100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 1 | 2 / 3 | 3 | 66.67% | 66.67% | 66.67% | 0.33333333 | 22.222222 |
| 0.5 | 2 | 4 / 6 | 6 | 66.67% | 66.67% | 66.67% | 0.33333333 | 22.222222 |
| 1.0 | 2 | 4 / 6 | 6 | 66.67% | 66.67% | 66.67% | 0.33333333 | 22.222222 |

## Answer format by distortion

| μ | Strict label-format compliant / measured | Compliance | Correct despite extra answer text |
|---|---:|---:|---:|
| 0.0 | 1 / 3 | 33.33% | 2 |
| 0.5 | 2 / 6 | 33.33% | 4 |
| 1.0 | 2 / 6 | 33.33% | 4 |

## Trial accuracy calculations

Each trial uses one saved variation of every original question. Trial accuracy is correct answers divided by original questions. Trial assignments are saved as `trial_index` in results.csv; baseline uses trial 0. A missing response withholds its trial accuracy rather than reducing the denominator.

- μ=0.0: t=0: 2/3=0.66666667
- μ=0.5: t=1: 2/3=0.66666667; t=2: 2/3=0.66666667
- μ=1.0: t=1: 2/3=0.66666667; t=2: 2/3=0.66666667

95% question-bootstrap interval: **0.00 to 100.00**.

Baseline accuracy: 66.7%.
Answer retention among baseline-correct questions: 100.0%.
Answer agreement with baseline (correct or wrong): 100.0%.


## Performance by subject

| Subject | Chameleon Score | Questions |
|---|---:|---:|
| arithmetic | 0.00 | 1 |
| geography | 100.00 | 1 |
| science | 100.00 | 1 |

## How the score works

Per-level calculation: `A(mu,t) = sum_q(correct(q,mu,t)) / Q; S(mu) = median_t(A(mu,t))`.
Weights: `w(mu) = 1 / (M + 1)`.
Final score: `100 * sum_mu(w(mu) * S(mu))`.
S(0) = mean_q(correct(q,0)); one baseline response per question.
For an even number of trials, median is the arithmetic mean of the two central trial accuracies.

The final score is the sum of the Contribution column above. Every original question receives equal weight within a trial. Every configured μ, including the baseline, contributes its selected accuracy using the stated normalized weight. Each report covers one model, modality and perturbation axis; different experiments are not pooled.

The 95% interval uses 1,000 bootstrap samples of original questions (seed 42). All variants belonging to a question stay together, and the configured mean or median is recomputed in each resample. It measures question-sampling uncertainty for this fixed test set, not variability across repeated model or generator runs.

## Failure evidence

These are observed answer changes and format/request failures. They do not establish the model's internal reason for an error. Review semantic equivalence and answer ambiguity before attributing a failure to lack of understanding. Every failure, including the fixed choices, original/presented pair, media hashes and transformation provenance where available, is exported in `failures.csv`. Asset references are retained; media bytes are not embedded in this report.

- wrong\_at\_baseline\_and\_rewrite: 4
- baseline\_wrong: 1

### addition, μ=0.0, trial=0

- Failure: baseline\_wrong
- Original: What is 2 plus 2?
- Reworded: What is 2 plus 2?
- Choices: {"A": "3", "B": "4", "C": "5"}
- Correct answer: B
- Baseline model answer: C
- Reworded model answer: C
- Raw response: C
- Semantic review: baseline

### addition, μ=0.5, trial=1

- Failure: wrong\_at\_baseline\_and\_rewrite
- Original: What is 2 plus 2?
- Reworded: What is the sum of 2 and 2?
- Choices: {"A": "3", "B": "4", "C": "5"}
- Correct answer: B
- Baseline model answer: C
- Reworded model answer: C
- Raw response: C
- Semantic review: approved

### addition, μ=0.5, trial=2

- Failure: wrong\_at\_baseline\_and\_rewrite
- Original: What is 2 plus 2?
- Reworded: What total is obtained by adding 2 and 2?
- Choices: {"A": "3", "B": "4", "C": "5"}
- Correct answer: B
- Baseline model answer: C
- Reworded model answer: C
- Raw response: C
- Semantic review: approved

### addition, μ=1.0, trial=1

- Failure: wrong\_at\_baseline\_and\_rewrite
- Original: What is 2 plus 2?
- Reworded: Adding 2 to 2 gives which result?
- Choices: {"A": "3", "B": "4", "C": "5"}
- Correct answer: B
- Baseline model answer: C
- Reworded model answer: C
- Raw response: C
- Semantic review: approved

### addition, μ=1.0, trial=2

- Failure: wrong\_at\_baseline\_and\_rewrite
- Original: What is 2 plus 2?
- Reworded: When 2 is added to 2, what number results?
- Choices: {"A": "3", "B": "4", "C": "5"}
- Correct answer: B
- Baseline model answer: C
- Reworded model answer: C
- Raw response: C
- Semantic review: approved

## Interpretation and validation limits

- The score measures correctness under the supplied perturbations, not proof of understanding.
- Compare runs only with matching dataset and experiment fingerprints, scoring version, aggregation, answer policy, prompt, and model generation settings.
- μ is requested distortion intensity within this transform configuration; equal μ does not mean equal difficulty across modalities or transforms.
- This is a small question sample; confidence intervals may be unstable or degenerate.

## Run artifacts

- `results.csv`: every question, variant, answer, request status, and recorded media provenance.
- `score.json`: precise score, weights, coverage, confidence interval, and provenance.
- `failures.csv`: all failed or missing responses with their baseline pair.
