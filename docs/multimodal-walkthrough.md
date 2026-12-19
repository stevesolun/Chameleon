# Six small experiments with Chameleon

[Download the inputs](chameleon-inputs.zip?raw=1) · [Inspect the measurements](multimodal-results.json) · [Open the dashboard guide](../README.md#try-all-six-inputs)

The question in each experiment is simple. If the correct answer stays fixed, does changing the input cause the model to miss it? The table shows correct answers divided by completed requests at each severity μ. At μ = 0 the model sees the original. Each nonzero level adds one variant per item, or two for text.

| Input | Local model | Original | μ = 0.5 | μ = 1 | Total correct | Score / 100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Text | Qwen2.5-0.5B-Instruct | 2/3 | 4/6 | 4/6 | 10/15 | 66.67 |
| Image | CLIP ViT-B/32 | 2/2 | 2/2 | 2/2 | 6/6 | 100 |
| Audio | CLAP HTSAT unfused | 2/2 | 2/2 | 2/2 | 6/6 | 100 |
| Video | X-CLIP base patch32 | 2/2 | 2/2 | 2/2 | 6/6 | 100 |
| Time series | Qwen2.5-0.5B-Instruct | 1/1 | 0/1 | 0/1 | 1/3 | 33.33 |
| Recorded sensors | Qwen2.5-0.5B-Instruct | 1/1 | 1/1 | 1/1 | 3/3 | 100 |

These are small functional checks from the [2.2.0 release run](https://github.com/stevesolun/Chameleon/actions/runs/50525343012). The tasks differ in difficulty. A perfect result on two tiles tells you very little about performance on photographs. The [scoring guide](scoring.md) explains why the score and the fraction correct can differ on larger runs.

The ZIP recreates the same tasks from the fixture scripts. The JSON records hashes from the release run. The WAV and measurement CSVs matched those hashes in our local check. The PNG and MP4 encoders produced different bytes, so compare those files by inspecting their contents.

## Compare the dashboard and CLI

We also ran a shorter [Chromium and CLI check](https://github.com/stevesolun/Chameleon/actions/runs/50526903760) on one question per input type. We created each project in the dashboard, reviewed the changed input, ran the model and downloaded the Markdown, PDF and results ZIP. The CLI verified the saved result in all six cases. We then asked the same model to answer the reviewed questions again from the CLI.

| Input | Dashboard score | CLI verification of saved score | New CLI evaluation |
| --- | ---: | ---: | ---: |
| Text | 25 | 25 | 25 |
| Image | 100 | 100 | 100 |
| Audio | 100 | 100 | 100 |
| Video | 100 | 100 | 100 |
| Time series | 100 | 100 | 50 |
| Recorded sensors | 100 | 100 | 100 |

These checks use μ = 0 and 1. Text has two rewrites and each other task has one transformed file. Qwen missed the original arithmetic question and answered one rewrite correctly. The two levels contribute equally, so the score is (0% + 50%) / 2 = 25 out of 100.

**Why the two time-series scores?** Reopening a saved run reads its recorded answers. A new evaluation calls the model again. In this check Qwen missed the original in the new run and got the transformed file right in both. The asset hashes matched. Use `chameleon verify` to check one result and `chameleon compare` to locate changed answers between runs. The [browser tests](../tests/browser/README.md#additional-modality-checks) also create an independent CLI project for each non-text input.

## Read a failure

In the three-level experiment with units and seed 7, the time series asks when the temperature is highest. The model received the full CSV as text. The table rounds the measurements to two decimal places for display.

| μ | At 0 s | At 1 s | At 2 s | Correct time | Qwen answered correctly |
| --- | ---: | ---: | ---: | ---: | --- |
| 0 | 8.00 | 28.00 | 12.00 | 1 s | Yes |
| 0.5 | 7.90 | 28.13 | 12.11 | 1 s | No |
| 1 | 7.81 | 28.25 | 12.23 | 1 s | No |

You can check the answer by reading down the middle temperature column. The peak stays in the same place. The two failures are worth investigating with more inputs before drawing conclusions about Qwen.

**Check response format too.** In a separate image run, SmolVLM-256M-Instruct mentioned the right color in all six descriptions but returned zero valid answer labels. Five responses hit the 32-token limit. Inspect the response excerpts and finish reasons in the [measurements](multimodal-results.json) before interpreting that 0/6 as a perception failure.

**Review matters for text.** Three of twelve model rewrites survived the review checks. The test replaced nine with curated paraphrases. Compare the [earlier text example](example-results.csv) to see where each variant came from. Your generator can produce different wording.

## Run the image example

Extract the ZIP into `inputs`. Work from its parent directory in a Python 3.11 or 3.12 virtual environment. In one terminal, install the package and start the image model. The first start downloads weights.

```bash
python -m pip install "chameleon-eval[ui,local-media]"
python -m chameleon.media.server --modality image
```

Once the server listens on port 8090, open a second terminal with the same environment.

```bash
chameleon validate --modality image --data inputs/image/questions.csv
chameleon init --name example-image --data inputs/image/questions.csv \
  --modality image --local-server media --axis media --transform brightness \
  --mu 0,0.5,1 --variants 1 --seed 7 --yes
chameleon connect -p example-image
chameleon distort -p example-image --yes
chameleon review -p example-image --export image-review.csv
```

Open the assets listed in the CSV. The `asset_path` values are relative to `Projects/example-image/`. You can also run `chameleon ui` and select **example-image → Distortion & review**. Each red tile should remain red and each blue tile should remain blue as it dims. Check every variant. If the answer still holds, replace the reviewer name and record the approval.

```bash
chameleon review -p example-image --approve --all --reviewer "Your name" \
  --reason "I checked both tiles at each level and their colors remain distinguishable."
chameleon evaluate -p example-image --mode direct --markdown --pdf
chameleon runs -p example-image
```

Copy the saved run ID into `chameleon verify -p example-image --run RUN_ID`. In the dashboard, open **Results** and select that ID. Compare the six rows of the results CSV to the score and the per-level counts in the report. Reopening or exporting the same run costs no model requests.

## Try the other inputs

For audio or video, stop the image server, select the new server modality and use a new project name. Keep the same μ levels, seed and variant count. Use the corresponding folder under `inputs`.

| Modality | Server command | Transform | Check before approval |
| --- | --- | --- | --- |
| `audio` | `python -m chameleon.media.server --modality audio` | `gain` | Listen for a steady 440 Hz tone versus static at lower volume. |
| `video` | `python -m chameleon.media.server --modality video` | `brightness` | Play both clips and check the moving square’s color. Install FFmpeg and FFprobe first. |

These three servers rank choices. X-CLIP samples eight video frames and ignores the soundtrack. For the remaining examples, use a local text server. Our [Linux x64 Qwen setup](release-verification.md#reproduce-the-real-model-journey) used Qwen2.5-0.5B-Instruct Q8_0 with llama.cpp. Replace the endpoint and served model name below if yours differ.

```bash
chameleon init --name peak --data inputs/time_series/questions.csv --modality time_series \
  --provider openai-compatible --base-url http://127.0.0.1:8080/v1 --model chameleon-ci \
  --axis media --transform jitter --mu 0,0.5,1 --variants 1 --seed 7 --yes
chameleon settings -p peak --transport '{"units":{"time":"seconds","temperature":"C"}}'
chameleon init --name light --data inputs/sensor/questions.csv --modality sensor \
  --provider openai-compatible --base-url http://127.0.0.1:8080/v1 --model chameleon-ci \
  --axis media --transform jitter --mu 0,0.5,1 --variants 1 --seed 7 --yes
chameleon settings -p light --transport '{"units":{"time":"seconds","left":"lux","right":"lux"}}'
chameleon init --name words --data inputs/text/questions.csv --modality text \
  --provider openai-compatible --base-url http://127.0.0.1:8080/v1 --model chameleon-ci \
  --mu 0,0.5,1 --variants 2 --yes
```

Repeat connection, generation, review, evaluation and verification for each new project. For **peak**, check the unique maximum. For **light**, check that the same sensor reads higher in every row. For **words**, read every rewrite against the original question and choices. Use the [text review steps](../README.md#run-a-text-benchmark-in-the-terminal) to correct any change in meaning before evaluation.

To rebuild the ZIP from a checkout with the test dependencies and FFmpeg, run `python -m scripts.example_inputs my-inputs.zip`. The archive includes the input data and answer keys only.
