# Experiment size and score calculation

A project fixes its original questions, question types, any answer choices, correct answers, μ grid,
variants and review decisions. Evaluate different target models against that same
saved experiment. Each evaluation writes its own report; changing the target does
not regenerate the questions or redraw random μ values.

## Defaults and request counts

New projects use ten nonzero levels, `0.1, 0.2, …, 1.0`, and ten variants per
question at each of those levels. The unchanged baseline `μ=0` is always included
and is evaluated **once per question**, regardless of N.

For Q original questions, M nonzero μ levels and N variants at each nonzero level:

\[
\text{target requests per model} = Q(1 + MN).
\]

For 100 questions with the defaults, this is
`100 × (1 + 10 × 10) = 10,100` target requests: 100 baselines plus 10,000
distorted questions. Generation attempts and connection checks are additional
requests. A second target model makes another 10,100 target requests against the
same reviewed inputs.

N must be a positive integer. There is no application-imposed upper cap. μ values
must be finite, with `0 < μ ≤ 1` for distortions; the baseline is added if omitted.
Explicit lists, exact decimal ranges and seeded random grids are supported:

```sh
chameleon init --name custom --data questions.csv --model "$MODEL_ID" \
  --mu 0.05,0.2,0.7,1 --variants 10 --yes

chameleon init --name dense --data questions.csv --model "$MODEL_ID" \
  --mu 0.001-1:0.001 --variants 20 --yes

chameleon init --name random-grid --data questions.csv --model "$MODEL_ID" \
  --mu random:1000 --mu-seed 42 --variants 10 --yes
```

Random μ values are sampled once and saved along with their seed. Reopening the
project or evaluating another model uses the saved values. Changing a generated
experiment's μ grid or N requires an explicit archive/reset and new review.

N specifies the required number of distinct variants. Some inputs and transforms
cannot produce that many distinct valid outputs at a particular μ, especially
when pixel values or other measurements are quantized. Generation keeps those
slots incomplete after bounded retries; it does not pad the experiment with
duplicates. Repair the variants during review or revise the experiment settings.

## Default: median of trial accuracies

At a nonzero μ, trial j contains one variant of every original question. Its
accuracy is:

\[
A_{\mu,j}=\frac{1}{Q}\sum_{q=1}^{Q}c_{q,\mu,j},
\qquad c_{q,\mu,j}\in\{0,1\}.
\]

The default performance for that μ is the median across the N trial accuracies:

\[
P_\mu=\operatorname{median}(A_{\mu,1},\ldots,A_{\mu,N}).
\]

For even N, the median is the arithmetic average of the two middle sorted trial
accuracies. The baseline has one trial, so `P₀` is its ordinary accuracy.

Generated variants store `trial_index=1..N`; the baseline uses `trial_index=0`.
Imported variants without trial indices receive a recorded assignment when
saved. Keep those indices in review CSVs so subsequent row sorting cannot change
trial membership. Reports use the persisted indices, never invent new groupings.

This calculation differs from taking a median of binary answers within each
question. With binary outcomes, that alternative mainly measures whether a
majority of a question's variants were correct. It remains available as the
explicit `question_median` option. The `mean` option averages correctness across
variants within each question, then averages questions.

## Headline score and μ weights

New projects give every selected μ, including the baseline, equal weight:

\[
w_\mu=\frac{1}{M+1},\qquad
\text{Chameleon Score}=100\sum_{\mu}w_\mu P_\mu.
\]

The report shows the selected performance, normalized weight and contribution
`100 × wμ × Pμ` for every μ. Contributions sum to the headline score before
display rounding. It also shows every trial accuracy, mean and median, sample
counts, response coverage and error counts.

For example, four questions, two nonzero levels and N=3 require 28 requests:

| μ | Trial accuracies | Mean | Median used | Weight | Score contribution |
| --- | --- | --- | --- | --- | --- |
| 0 | 100% | 100% | 100% | 1/3 | 33.333… |
| 0.5 | 100%, 75%, 0% | 58.333…% | 75% | 1/3 | 25 |
| 1 | 50%, 25%, 0% | 25% | 25% | 1/3 | 8.333… |

The final median-based score is **66.666…/100**. Selecting mean aggregation for
the same responses gives **61.111…/100**. Neither result should be presented
without its aggregation setting.

Optional `severity` weighting uses `exp(2μ) / Σ exp(2μ)`, giving higher μ more
weight. Choose settings before comparing models:

```sh
chameleon settings -p custom --aggregation trial_median \
  --mu-weighting uniform --answer-format choice
```

## Why can 28 correct answers score zero?

On the one-question Qwen release fixture, raw accuracy was 28/101 (27.7%).
The original was wrong. At every positive μ, at most four of the ten variants
were correct. Sorting the ten binary answers puts zeros in both middle slots,
so each median is zero. Five correct would yield a median of 0.5 and six would
yield 1.0. Equal weights across eleven zeros give **0/100**. Repeating one
question tests software behavior. It cannot measure a model's general accuracy.

### Changes from baseline

Each nonzero trial is paired with the same question at μ=0. A flat curve can
hide equal numbers of losses and recoveries. For example, two questions can
both change correctness and still leave accuracy at 50%. The per-μ table counts
answers that stayed correct, became wrong, recovered, or stayed wrong. Invalid
replies count as wrong. If either side is missing, that pair is unpaired.
These are raw counts. They do not affect the headline or represent independent
questions. In **Results** open **Every answer and failure** to inspect the rows.

The CSV field `finish_reason` records the provider's reported stop condition.
`length`, `max_tokens` and `max_output_tokens` flag output limits. A blank
field means the reason was unavailable. Token counts alone cannot establish a
cutoff. A truncated answer can still parse, and a complete answer can fail the
format rule. `score.json` keeps counts and paired transitions under
`response_diagnostics`. No diagnostic triggers a retry or changes correctness.

## Correctness and answer format are separate

New projects use the `choice` answer policy. A bare label is accepted, as is a
label with the exact corresponding choice text, such as `A: Paris`, or a unique
exact choice text. Conflicting label/text pairs, multiple answers and ambiguous
explanations are rejected. Parsing does not receive the answer key and does not
use another model to guess what a response meant.

For multiple-choice questions, the report retains the raw response, extracted choice, correctness, parsing
status and whether the response followed the requested label-only format.
`strict` preserves the original label-only answer contract. Changing parsing
policy changes the experiment's scoring metadata; it does not rewrite old runs.

## Reference-answer matching

A `reference_answer` question has no answer choices and stores one literal
`correct_answer`. The target receives a request for a concise direct answer; it
does not receive the reference. Matching happens after inference using Unicode
NFC normalization, case folding and collapsed whitespace. No judge model is used.

For example, `  PARIS  ` matches `Paris`. Punctuation, mathematical notation and
units remain significant: `Paris.` does not match `Paris`, `4.0` does not match
`4`, and `2 m` does not match `200 cm`. Synonyms and explanations are not graded
for semantic equivalence. Use this question type when this matching rule fits
the task and its reference answer.

A nonempty unmatched response is a completed incorrect answer. An empty response
is invalid. Reference rows do not enter the multiple-choice label-format
compliance denominator. Both question types produce binary correctness values
for the same trial-median or mean calculation; mixed projects retain each row's
type. Reports and fingerprints record the question type and answer parser
version, so changing the answer contract cannot silently reuse earlier results.

## Incomplete results and uncertainty

A missing or failed target request withholds the headline score. Rejected
variants also withhold it. Unreviewed evaluation requires an explicit opt-out and
is marked provisional. The question-cluster bootstrap resamples whole original
questions and recomputes the chosen aggregation, keeping their associated
variants together. It estimates question-sampling uncertainty for this fixed
experiment. It excludes generation and inference randomness. With one original
question, resampling cannot estimate variation across questions. New direct runs
return `confidence_interval_95: null` and use zero bootstrap samples for this case.
Older saved reports may still contain a degenerate interval.

## How much did the wording change?

μ requests a strength from the generator. **Observed wording changes** measures
what happened to the actual questions after review. Each rewritten question is
compared with its own original. Chameleon normalizes Unicode to NFC, folds case,
collapses whitespace and adds a space at each end before counting overlapping
three-character sequences. For each sequence, count the smaller of its two
frequencies toward the overlap. The distance is
`1 − 2 × overlap / (original count + variant count)` using the total sequence
counts. Zero means identical trigram counts and one means no shared trigrams.

The report gives the median distance at each question μ. It counts rows whose
normalized wording already appeared at a lower μ for the same question, and
steps where the median falls. Review these rows before interpreting a flat or
irregular curve. This diagnostic has no effect on the score. A single changed
digit can change the answer even if the distance is tiny. Asset-only runs omit
this measurement.

## Existing projects and comparisons

Projects without an explicit scoring configuration retain legacy mean
aggregation, severity weighting and strict answer parsing. Their existing report
files remain unchanged. New configurable scoring is versioned separately.

Compare model runs with the same dataset, trial assignment, μ grid, N, review
decisions, scoring settings and prompt. Different μ grids or aggregation methods
can give different scores even for the same model. μ is requested distortion
strength within a transform; equal μ across modalities is not calibrated equal
difficulty. Scores measure performance on the supplied tasks, not proof of
general understanding.

`chameleon compare` verifies two saved direct evaluations and reports
**candidate score minus reference score** in points. It pairs responses by
original question, μ and trial. Gains count incorrect-to-correct flips and
losses count the reverse. Because a median is nonlinear, the net number of
flips need not equal the change in headline score.

For each of 1,000 bootstrap samples (seed 42), draw original questions with
replacement and use the same draws for both models, keeping all their trials.
Recompute the configured aggregation and weights, subtract, then take the 2.5th
and 97.5th percentiles of the differences. One original gives no interval.
Small samples can give misleadingly narrow intervals. The interval excludes
variation from new rewrites, sampling model responses and provider changes.
