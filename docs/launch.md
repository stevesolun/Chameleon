# Publishing Chameleon

## Release checks

1. Require green regression, installed-wheel, Docker and real-model/browser workflows on the exact commit being published.
2. Open the real-run report and inspect the generated/repaired wording, response coverage, usage coverage and saved screenshots.
3. Merge the reviewed branch, then repeat the documented install command from the public default branch.
4. Link the repository and the checked example report. Do not describe the three-question fixture as a scientific model ranking.

The [release verification guide](release-verification.md) records what the workflows exercise. A release is not a promise that every hosted model, browser or physical device has been tested.

## Short post

> I built Chameleon to test a simple question: does a model keep answering correctly when the same task is phrased differently?
>
> Bring your questions, fixed choices and answer keys. Generate variants at controlled μ levels, review meaning, run a hosted or local model, and inspect one score with per-μ results and failure pairs.
>
> Shared dashboard + CLI, Docker installation, saved runs and reports. Modules cover text, images, audio, video and recorded sensor/time-series data.
>
> The release checks use a real 0.49B Qwen model, not canned model answers. Small-model generation errors and reviewer corrections are retained in the evidence.
>
> Code and example report: https://github.com/stevesolun/Chameleon

## Compact Twitter/X version

> Does your model answer the same question correctly when you change its wording?
>
> Chameleon tests that with controlled μ distortions, semantic review, one score and failure reports. Dashboard + CLI, hosted/local models, Docker.
>
> https://github.com/stevesolun/Chameleon

These are publication drafts. No social post is sent by the repository or release workflow. State the tested model/provider routes precisely when announcing a release; implemented adapters are not the same as completed live tests for every vendor.
