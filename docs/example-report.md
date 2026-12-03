# A real local-model run

These results come from [release journey 47066507667](https://github.com/stevesolun/Chameleon/actions/runs/47066507667), completed on 3 December 2026. They are recorded model responses, not synthetic answers. The exact saved summary is [example-score.json](example-score.json).

The model was **Qwen2.5-0.5B-Instruct**, served by the pinned llama.cpp CPU runtime under the local alias `chameleon-ci`. Its official Q8_0 download is **675,710,816 bytes**; the model card specifies **0.49 billion parameters**. The fixture used three questions, μ = 0, 0.5 and 1, and N = 2: `3 × (1 + 2 × 2) = 15` target requests.

## Observed results

| Measure | Recorded value |
| --- | --- |
| Chameleon Score | **66.67 / 100** |
| Aggregation | Median trial accuracy |
| μ weighting | Uniform, including the baseline |
| Answer policy | Choice-aware |
| Response coverage | 15 / 15 |
| Correct responses | 10 / 15 |
| Reviewed nonzero variants | 12 / 12 |
| Baseline accuracy | 66.67% |
| Correct-answer retention | 100% of baseline-correct questions |
| Agreement with baseline | 66.67% |
| Strict label-format compliance | 5 / 15 |
| 95% question-bootstrap interval | 0 to 100 |

The interval is very wide because this fixture has only three original questions. It checks the software journey; it is not evidence for ranking models.

| μ | Requests | Trial accuracies | Median used | Weight | Contribution / 100 |
| --- | ---: | --- | ---: | ---: | ---: |
| 0 | 3 | 2/3 | 2/3 | 1/3 | 22.222… |
| 0.5 | 6 | 2/3, 2/3 | 2/3 | 1/3 | 22.222… |
| 1 | 6 | 2/3, 2/3 | 2/3 | 1/3 | 22.222… |

The arithmetic question failed at baseline and at all four variants. The model answered `A` at baseline and `C` on its reworded versions; the fixed correct choice was `B`, representing four. The report preserves those original/presented pairs and raw answers.

## What generation actually did

The small model did not generate every required valid paraphrase. **Two exact inspected model rewrites were retained; ten slots were repaired with explicitly authored equivalent wording.** All twelve final variants were reviewed before evaluation. The original drafts, missing-slot errors and each repair were retained in the CI evidence. The final score therefore evaluates a reviewed mixed-origin corpus and must not be described as fully automatic generation.

## Content versus output format

Using the same fifteen saved responses, choice-aware parsing scored **66.67**, while strict label-only parsing scored **0**. This comparison made no additional model requests. Ten correct responses contained exact choice text beyond the requested bare label. The parser reports correctness and format compliance separately; it never receives the correct-answer key.

## Reproduce and inspect

Follow [release verification](release-verification.md) to download the pinned weights and run the CLI and Chromium journeys. The CI artifact retains the original questions, raw generated drafts, review ledger, final variants, raw target responses, complete report, screenshots and browser traces. The repository example is a durable snapshot of the run linked above; new runs may produce different model outputs.
