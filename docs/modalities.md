# Modality inputs, transformations and model connections

Chameleon has executable modules for **text, image, audio, video, time-series and sensor** tasks with multiple-choice or literal reference answers. Each project uses one modality and one transformation schedule. The original question, question type, any ordered answer choices and correct answer remain fixed anchors for every variant. Reference answers use [normalized exact matching](scoring.md#reference-answer-matching), not semantic grading.

The model must support the project's input. A provider connection does not make a text-only model capable of processing audio or video. Unsupported transports fail before evaluation; a provider may also reject a model that lacks the selected capability.

## What μ controls

The configured grid is a common sweep from 0 to 1. Every project includes one exact baseline at μ = 0. The nonzero levels produce the configured number of variants for each question.

| Axis | Question μ | Media μ | Changes |
| --- | ---: | ---: | --- |
| `question` | μ | 0 | Question wording; the asset bytes remain identical |
| `media` | 0 | μ | Asset presentation; the question text remains identical |
| `joint` | μ | μ | Both the wording and the asset |

The built-in `joint` experiment is a diagonal sweep with both strengths equal. It is not a full Cartesian sweep of independently chosen question and media strengths. Reports retain both strengths and the axis so the design is visible.

For question wording, μ selects the rewrite instruction. For media, μ scales the selected transform up to its configured maximum. Each media variant uses a seeded effective strength between `0.75 × μ` and `μ`; that exact value is recorded in its provenance. For example, `blur` with `max_radius: 2` uses a radius between 1.5 and 2 at μ = 1. A value of 0.5 for image blur is not equivalent to 0.5 for audio noise. Compare models using the same assets, variants, parameters and review decisions.

## Input manifest

Text uses the standard question manifest in the [README](../README.md). A media manifest adds two required columns:

| Column | Meaning |
| --- | --- |
| `asset_path` | One existing local file for that question. Relative paths are resolved against the manifest's directory. The import copies the file into the project. |
| `invariants` | Nonblank plain text describing the evidence that must survive every transformation. This is shown during review. |

For an image you have annotated as showing two cats, a manifest row could be:

```csv
question_id,subject,question,answer_options,correct_answer,asset_path,invariants
cats_01,Counting,How many cats are visible?,"{""A"":""One"",""B"":""Two"",""C"":""Three""}",B,assets/cats.png,Both cats must remain separately visible; no animal may be added or removed.
```

Supply your actual annotated image at `assets/cats.png`. The file path alone is not evidence that its correct answer is two. Use the equivalent format for an audio clip, video, time-series CSV or sensor CSV.

The dashboard accepts the manifest and asset files. The CLI reads paths from the manifest. Both copy assets into `original_data/assets/`, record SHA-256 hashes and keep generated files separate. Asset hashes are checked before evaluation. A changed file requires a new valid variant and review, even when its filename is unchanged.

## Built-in transformations

| Modality | Accepted source | Transform | Parameters | Structural properties checked |
| --- | --- | --- | --- | --- |
| `text` | Question text | Generator paraphrase | Selected model and μ instruction | Fixed question ID, choices and answer key; unchanged baseline |
| `image` | PNG, JPEG or WebP | `blur` | `max_radius` (default 2) | Dimensions retained |
| `image` | PNG, JPEG or WebP | `brightness` | `max_change` (default 0.2) | Dimensions retained |
| `audio` | Uncompressed PCM WAV, 8/16/32-bit samples | `gain` | `max_gain_change` (default 0.2) | Channel count, sample rate and sample count retained |
| `audio` | Uncompressed PCM WAV, 8/16/32-bit samples | `noise` | `max_noise` (default 0.005) | Channel count, sample rate and sample count retained |
| `video` | MP4, MOV or WebM | `brightness` | `max_change` (default 0.15) | Complete frame sequence and audio retained; metadata validated |
| `video` | MP4, MOV or WebM | `blur` | `max_sigma` (default 1.5) | Complete frame sequence and audio retained; metadata validated |
| `time_series` | UTF-8 numeric CSV with a first time/index column | `jitter` | `max_relative_noise` (default 0.01), `time_column` (default `time`) | Time column, row order, schema and shape retained |
| `sensor` | UTF-8 numeric CSV with a first time/index column | `jitter` | `max_relative_noise` (default 0.01), `time_column` (default `time`) | Time column, row order, schema and shape retained |

The time/index column must be first. It is named `time` by default; set `parameters.time_column` when its name differs. All remaining columns must contain finite numeric values. The importer rejects a misplaced time/index column rather than silently reordering it.

A recorded seed makes local random transformations reproducible. An unchanged result is rejected as a nonzero media distortion. Question-only generation uses the same unchanged asset for all μ levels. Media-only generation does not need a language model; joint generation needs both the local transform and the selected paraphrase model.

Input safeguards allow at most 40 million pixels per image, 300 seconds per audio/video file, 50,000 video frames, approximately 4K video resolution, and 100,000 numeric table rows. The provider transport limits below are checked separately and can be more restrictive.

Image transforms require Pillow. Video transforms require `ffmpeg` and `ffprobe` on `PATH`; the Docker image includes them. The Python package's `media` extra installs the image dependency and is also included in `all` and `ui`. Native Python installations must install FFmpeg separately for video. Video transforms write H.264 MP4 and copy the original audio streams. Sources whose audio codec cannot be retained in MP4, or whose timing checks fail, are rejected with a conversion or timing diagnostic. Convert such a source before importing it as the benchmark original.

The sensor module evaluates recorded sensor tables. It does not connect to hardware, drive an actuator or simulate physical control.

## Review the task, not just the file

Structural preservation does not establish that the answer remains correct. Every changed item needs task-aware review before a normal benchmark run.

- **Images:** blur may merge two objects; brightness may hide a small object. A future flip transform would also need to preserve left/right answers when those matter.
- **Audio:** noise can hide a word or a speaker transition, and gain can make an event inaudible. Preserve the speech, identities, ordering or timings that the question depends on.
- **Video:** specify whether a count means unique animals or appearances. Retaining the full file does not prove that a model's internal video sampling observed every brief event.
- **Time series:** small jitter can change a threshold crossing, peak count or exact maximum. State the allowed tolerance and the relevant event or trend.
- **Sensors:** retain units, channel meanings, calibration assumptions and reference frames. Noise that is acceptable for one sensor task can invalidate another.

A named review decision records a reason and is bound to the variant content. Reject or repair an invalid variant; do not change the answer key to make it pass. Exploratory evaluation with `--allow-unreviewed` remains visibly provisional in the report.

## Local media models

From the checkout, install `python -m pip install -e '.[ui,local-media]'` in a native
Python 3.11 or 3.12 environment. Start `python -m chameleon.media.server --modality image`
on the same machine as the native dashboard or CLI. Use `audio` or `video` to load
a different model. The server downloads one pinned model on first start. Use
`--offline` to require the cached revision. The local endpoint is
`http://127.0.0.1:8090/v1`. To run servers side by side, assign each a different
`--port` and edit the project URL accordingly. An isolated Docker container has
its own loopback address. Use the native dashboard for the local preset.

| Input | Model ID | Input presented to the model |
| --- | --- | --- |
| Image | `openai/clip-vit-base-patch32` | EXIF-oriented RGB image with transparency composited onto white, then model-specific resizing and cropping |
| Audio | `laion/clap-htsat-unfused` | Up to 10 seconds of PCM WAV at up to 192 kHz. Channels are averaged and resampled to 48 kHz. The model pads short recordings. |
| Video | `microsoft/xclip-base-patch32` | Eight RGB frames closest to evenly spaced timestamps from first to last. Short clips may repeat frames. Frames are padded to preserve aspect ratio. Audio is ignored. |

The server receives the full asset, up to 8 MiB. For each choice, it pairs
the question, one space and the choice text, then selects the label with the
largest similarity score. Exact ties use the first choice in input order.
The server receives no answer key, review notes, file paths or invariant text.
It rejects inputs longer than the model context instead of trimming the question.
The scores describe relative similarity, not calibrated probabilities.
Token usage is unavailable for these classifiers.

The preset uses Chameleon's structured request format on the chat completions
endpoint. Other servers should use their own model IDs. Use a generative endpoint
to answer open questions. To vary the wording with a classifier as target,
select a separate generator that can produce text.

The three revisions are pinned in [local.py](../chameleon/media/local.py).
The client checks the returned revision and the report records the scoring rule.
Use `--audit PATH.jsonl` to retain local asset hashes, response IDs, frame indices
and per-choice similarity scores. Keep that file private with the project.
The [release instructions](release-verification.md#media-inference) show how to
reconcile the audit with a complete run.

## Numeric table models

For recorded time series and sensor data, place the CSV file beside the question
manifest and give its relative path in `asset_path`. Each numeric file needs a
time column followed by one or more numeric data columns. Start a text model
and adjust the model ID and address below to match the server.

```bash
chameleon init --name readings --modality time_series --data questions.csv \
  --provider openai-compatible --base-url http://127.0.0.1:8080/v1 --model chameleon-ci \
  --axis media --transform jitter --mu 0,0.5,1 --variants 1 --yes
chameleon connect -p readings
chameleon distort -p readings --yes
chameleon review -p readings --export readings-review.csv
```

For a sensor project, choose `--modality sensor`. Check the measured event or
ordering on each saved table before approval. Then evaluate with the same
[CLI or dashboard](../README.md#4-evaluate-and-read-the-report) as other inputs.

## Provider transport matrix

These entries describe implemented request transports. The exact model still needs to accept that input type, and provider size/context limits still apply.

| Provider | Image | PCM WAV audio | Full video | Time-series / sensor CSV |
| --- | --- | --- | --- | --- |
| OpenAI | Image input | Audio input | Not implemented in this adapter | Text representation |
| Anthropic / Claude | Image input | Not implemented | Not implemented | Text representation |
| Google / Gemini | Image input | Native file input | Native file input | Text representation |
| xAI / Grok | Image input | Not implemented | Not implemented | Text representation |
| OpenRouter | Image input | Responses audio input | Responses video input | Text representation |
| Mistral | Not implemented | Not implemented | Not implemented | Text representation |
| OpenAI-compatible server | Requires `image_url` support | Requires `input_audio` support | Requires `video_url` support | Text representation |
| Python callback | Your implementation | Your implementation | Your implementation | Your implementation |

For video, Chameleon sends the full file through the selected transport. The bundled X-CLIP server samples eight frames, including the first and last, and ignores the soundtrack. External providers control their own sampling. Check that the target can observe brief events before using exact counts.

Numeric tables are sent as an explicit text representation with the question and choices. This supports language models that can reason over serialized measurements; it is not a native numeric-tensor model integration. Tables and media that exceed the adapter's limits are rejected without truncation. The default limits are 8 MiB per asset and 100,000 characters for a serialized numeric table.

The transport implementations follow the provider documentation: [OpenAI audio inputs](https://developers.openai.com/api/docs/guides/audio-chat-completions), [LiteLLM Gemini](https://docs.litellm.ai/docs/providers/gemini), [OpenRouter audio](https://openrouter.ai/docs/guides/overview/multimodal/audio), [OpenRouter video](https://openrouter.ai/docs/guides/overview/multimodal/videos), and [vLLM multimodal examples](https://docs.vllm.ai/en/latest/examples/generate/multimodal/).

## Transport settings

The dashboard's **Settings · μ & models → Transport settings JSON** and the CLI's `settings --transport JSON` configure the same saved media transport settings.

| Field | Default | Meaning |
| --- | --- | --- |
| `max_asset_bytes` | `8388608` (8 MiB) | Maximum bytes for one local asset. A larger input fails before sending a request. |
| `max_table_chars` | `100000` | Maximum characters for a full numeric CSV. No rows are silently removed. |
| `units` | `{}` | Map of CSV header names to unit strings, included with the serialized data. |
| `video_fps` | Omitted | Optional requested sampling rate for native Gemini video, greater than 0 and no more than 30. Other video transports reject this setting. |

For example, attach units to a sensor project's columns after confirming they match the source data:

```bash
chameleon settings -p sensor-run --transport '{"units":{"temperature":"degC","pressure":"kPa"},"max_asset_bytes":8388608,"max_table_chars":100000}'
```

These are Chameleon guardrails, not universal provider limits. Raising them does not raise a provider's upload or model-context limits. `video_fps` is a request to the supported provider; it is not proof that every event in the source was observed. Confirm the capability of the chosen model and inspect the saved transport provenance when comparing runs.

## Compare results responsibly

The Chameleon Score uses the same question-balanced calculation for each module. A run's report records its modality, axis, transform, parameters and asset hashes. A 75/100 image-blur result and a 75/100 audio-noise result share a score scale, but they do not describe the same experimental difficulty. Compare matched experiments; do not silently pool unrelated modality runs.

The score is empirical evidence about robustness on the reviewed task set. It does not prove general understanding or identify the model's internal causal mechanism. Failure reports show the observed original/variant difference and response so that the user can investigate it.
