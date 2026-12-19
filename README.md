# Chameleon

**Chameleon benchmarks model robustness across text, images, audio, video, time series and recorded sensor data.** Change the wording, the attached file or both. Keep the answer key fixed and review each change before scoring. Use one input type per project and switch between the **dashboard**, **CLI** and **Python API** with the same checkpoints and results.

For example, a temperature series peaks at second 1. After two small changes to the measurements, the peak still occurs at second 1. In our local test, Qwen answered correctly on the original and missed both variants. Chameleon shows the three responses and scores the run **33.33/100**.

[Try all six inputs](#try-all-six-inputs) · [Measured results](docs/multimodal-walkthrough.md) · [CLI and dashboard comparison](docs/multimodal-walkthrough.md#compare-the-dashboard-and-cli) · [Scoring](docs/scoring.md) · [Resume a run](docs/run-management.md) · [Model support](docs/general-availability.md)

## Try all six inputs

Use a fresh Python 3.11 or 3.12 virtual environment. For the latest fixes in this checkout, run `python -m pip install -e ".[ui,local-media]"` and then `chameleon ui`. To try the published [chameleon-eval package](https://pypi.org/project/chameleon-eval/), run the following commands.

```bash
python -m pip install "chameleon-eval[ui]"
chameleon modules
chameleon ui
```

[Get the six example datasets](docs/chameleon-inputs.zip?raw=1) and extract the ZIP into a folder named `inputs`. Choose one folder below. Upload its `questions.csv` and, for non-text projects, the files beside it. The ZIP contains original inputs and answer keys. You supply the model and review the changes.

| Folder | Example task | What changes | Local target we tested |
| --- | --- | --- | --- |
| `text` | Answer three arithmetic, geography and science questions | Reword the question | Qwen2.5-0.5B-Instruct |
| `image` | Identify a red or blue tile | Reduce brightness | CLIP ViT-B/32 |
| `audio` | Distinguish a 440 Hz tone from static | Reduce gain | CLAP HTSAT |
| `video` | Identify the moving square’s color | Reduce brightness | X-CLIP base |
| `time_series` | Find the time of peak temperature | Perturb signal values | Qwen2.5-0.5B-Instruct |
| `sensor` | Find which light sensor reads higher at every sample | Perturb both signals | Qwen2.5-0.5B-Instruct |

**Start with images.** Open a second terminal in the same environment. If you installed from this checkout, skip the first command below. The CPU server downloads the model on first use. Wait for it to listen on port 8090.

```bash
python -m pip install "chameleon-eval[ui,local-media]"
python -m chameleon.media.server --modality image
```

1. Choose **All settings** and **Images**, upload `inputs/image/questions.csv` and both PNGs, and select **Local / OpenAI-compatible** then **Chameleon local media**.
2. Choose **Asset only** and **Reduced brightness**. Select **Custom μ grid**, enter `0,0.5,1`, set **Media transform seed** to `7` and use one variant per nonzero level. Two originals plus four variants make six scored requests.
3. Name the project and choose **Create project**. In **Distortion & review**, generate the variants. Check that the color of each tile survives dimming, then record your review.
4. In **Evaluate**, test the connection, confirm the destination and run the benchmark. Open **Results** to verify the saved run. Choose **Prepare PDF**, then **Download complete run** for the Markdown, PDF and `results.csv`.

[Repeat this experiment from the CLI](docs/multimodal-walkthrough.md#run-the-image-example) or [start a text project](#run-a-text-benchmark-in-the-terminal). The three local media classifiers rank two to eight choices. For video, install FFmpeg and FFprobe. X-CLIP reads eight frames and ignores audio. Text and numeric projects use a separate text model. Numeric inputs reach it as complete CSV text.

**Inspect a saved text run** · [Markdown](docs/example-report.md) · [PDF](docs/example-report.pdf) · [All 15 responses](docs/example-results.csv) · [Score JSON](docs/example-score.json) · [Verification record](docs/example-evidence.json)

In this earlier example, Qwen2.5-0.5B-Instruct ran locally through llama.cpp with 676 MB of weights. It answered the capital and planet questions correctly every time and missed all five versions of the arithmetic question. The score was **66.67/100**. The CSV identifies generator rewrites and reviewer corrections. This sample is too small to rank models.

## Start the dashboard

If you prefer a source checkout, use the launcher below.

```bash
git clone https://github.com/stevesolun/Chameleon.git
cd Chameleon
python3 start.py
```

The launcher uses Docker when its engine is available. Otherwise, it installs the application in the checkout's `.venv`. It opens the browser only after the dashboard responds. First startup needs internet access to download dependencies. Projects and reports persist in `Projects/`.

On Windows, use `py -3 start.py`. The checkout also includes **Start Chameleon.command** for macOS and **Start Chameleon.cmd** for Windows. Python 3.9 or newer is required for the launcher; Python 3.11 or newer is recommended.

To keep Docker running after the terminal closes:

```bash
python3 start.py --mode docker --detach
```

Use `--mode python` for native Python, `--port 8502` for another port, or `--check` for diagnostics. Run the launcher in your operating system's Terminal or PowerShell if an editor's sandbox blocks Docker or local ports. A localhost link only works while the server is running. Stop a detached Docker instance with `docker compose stop chameleon` from this checkout.

## Where the settings are

**Set up and launch:** Guided setup walks through four steps: data and modality, model connections, experiment settings, then review and launch. Upload a CSV or build questions manually. Configure the generator separately from the target when needed. Set μ, variants per level, transforms and scoring. The final step shows the complete structured questions and configuration, request counts and cost assumptions. Calculate the estimate and check the model connection; the actual diagnostic request and reply appear in the page. Accept the displayed plan to enable the red **Launch benchmark** button. An unknown price remains visibly unknown. **Create project** saves the setup without starting model requests.

Launch runs generation in the background and stops for semantic review before evaluation. **Pause** saves the in-flight result before stopping; **Continue operation** retains completed work. Back preserves setup choices. Choose **All settings** to see the advanced controls together; unsupported target/modality combinations are blocked before creation.

Setup drafts and uploads survive browser and server restarts. The sidebar's optional encrypted key vault lets you reuse provider keys after unlocking it for your session. See [saved setup, API keys and backups](docs/storage.md).

**Settings · μ & models:** inspect the saved configuration and edit it after creation. The same values are available through `chameleon settings`. Changes that invalidate existing variants require an explicit reset so old approvals cannot silently apply to a different experiment. Completed run reports retain their own evidence.

| Setting | Meaning |
| --- | --- |
| μ grid | Values from 0 to 1, including the unchanged baseline at 0. Use a preset or enter a custom grid. |
| Variants per level | N rewrites or transformed assets per question at each nonzero μ. The standard default is 10. The Chameleon local media preset starts at 1. Any positive integer is accepted. Baseline runs once per question. |
| Axis | `question` changes wording; `media` changes the asset; `joint` changes both at the same μ. Text uses `question`. |
| Transform and parameters | The modality-specific operation and its severity limit. Media variants sample a seeded effective strength from 0.75 × μ to μ; the exact strength is recorded. |
| Seed | Reproducibility for local random media transformations. Hosted model generation is not made deterministic by this seed. |
| Generator | The model used to rewrite questions. Media-only transformations do not need it. |
| Target | The model being evaluated. It must support the selected modality. |
| Transport settings | Media byte limits, numeric-table character limits, unit metadata, and optional Gemini video sampling rate. Oversized inputs are rejected rather than truncated. |
| Scoring | Median trial accuracy, mean, or median outcomes per question; uniform or severity weighting; choice-aware or strict answer parsing. Every run records its settings. |

In **Distortion & review**, generate variants or import prepared ones, compare each question and asset with its original, then record a named review decision. In **Evaluate**, check the model connection and run the reviewed benchmark. In **Results**, choose a saved run to inspect its score, accuracy by μ, coverage and failure pairs. Choose **Download Markdown** or **Prepare PDF** followed by **Download PDF**. **Download complete run** includes the CSVs, journals, Markdown and any PDF prepared for that revision.

![Actual Chameleon dashboard showing the saved score, coverage, usage and cost](docs/images/dashboard-results.png)

The browser test pictured above used a two-choice arithmetic question with **μ = 0 and 1, N = 2**. In this run Qwen missed the original and got one of two rewrites right. The level accuracies were 0% and 50%, so equal weighting gave **25.0/100**. Reopening that exact run in the CLI returned the same score and identical Markdown without sending any new model requests. The three-question example above uses different inputs.

## Install the CLI

The dashboard and CLI operate on the same project directories. For a packaged install, download the wheel from [GitHub Releases](https://github.com/stevesolun/Chameleon/releases) and run the following in a Python 3.11 or 3.12 virtual environment.

```bash
python -m pip install './chameleon_eval-2.2.0-py3-none-any.whl[ui,local-media]'
chameleon ui
```

To install from this checkout with the dashboard and hosted provider adapters, use the following commands.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[all,ui,providers]'
chameleon --help
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. Video transformations also need `ffmpeg` and `ffprobe` on `PATH`; the Docker image includes them.

With the Docker dashboard running, invoke the same commands inside its container:

```bash
docker compose exec chameleon chameleon --help
docker compose exec chameleon chameleon list
```

The mounted `/app/Projects` is the checkout's `Projects/`. To import a new dataset inside Docker, place its manifest and assets under that mounted directory, and pass their `/app/Projects/...` paths.

## Run a text benchmark in the terminal

### 1. Prepare your questions

Save a UTF-8 file named `questions.csv`:

```csv
question_id,subject,question,answer_options,correct_answer
math_01,Arithmetic,What is half of eighteen?,"{""A"":""Six"",""B"":""Nine"",""C"":""Twelve""}",B
math_02,Arithmetic,Which number is the smallest prime?,"{""A"":""One"",""B"":""Two"",""C"":""Three""}",B
```

`question` and `correct_answer` are required. For multiple-choice questions, `answer_options` is a JSON object mapping two to eight labels A–H to answer text, and the correct answer is one label. A supplied `question_id` must be unique; otherwise import generates one. `subject` is optional. The importer also accepts TSV, JSON, JSONL and Excel files; repeat `--data` to import several manifests.

For a reference-answer question, set `question_type` to `reference_answer`, leave `answer_options` empty or use `{}`, and supply the literal answer:

```csv
question_id,question_type,question,answer_options,correct_answer
capital,reference_answer,What is the capital of France?,{},Paris
```

Multiple-choice and reference-answer questions can share a project. Reference matching ignores letter case and repeated whitespace and normalizes Unicode, but preserves punctuation, numbers and units. It does not judge semantic equivalence: `4` and `4.0`, or an answer and an explanatory sentence, can differ. Choose questions with a suitable literal answer and read the [matching rules](docs/scoring.md#reference-answer-matching).

The dashboard also lets you **Build questions manually**, selecting a question type and entering choices or a reference answer. Add each question before continuing; select a saved question to edit or remove it. Uploaded tables and authored questions are converted into the same structured JSON document:

```json
{
  "schema_version": "chameleon-questions-v1",
  "questions": [
    {
      "question_id": "capital",
      "question_type": "reference_answer",
      "question_text": "What is the capital of France?",
      "answer_options": {},
      "correct_answer": "Paris",
      "subject": "Geography"
    }
  ]
}
```

New projects save the authoritative document as `original_data/questions.json` and an exportable CSV mirror beside it. Legacy CSV projects remain readable. The target receives the question and any choices or asset, never the stored correct answer.

The CLI can convert a table or author a question without calling a model:

```bash
chameleon questions --file questions.csv --export questions.json
chameleon questions --add --question "What is the capital of France?" \
  --question-type reference_answer --answer Paris --export capitals.json
```

Use `questions --file capitals.json --add ...` to append another authored question,
or repeat `--add-file FILE` to merge input documents. Inspect an existing project's
questions with `questions -p NAME --json`; project question export is read-only.

### 2. Create and inspect the experiment

Set `MODEL_ID` to the exact model ID available in your account. The example uses OpenAI and may incur charges. For local examples see the [walkthrough](docs/multimodal-walkthrough.md). Use a configured environment variable or project `.env` for credentials. To use encrypted storage, run `chameleon keys set --provider openai` and add `--vault` to the connection, generation and evaluation commands below. See [key storage and priority](docs/storage.md#credential-priority-and-backups).

```bash
chameleon validate --data questions.csv
chameleon init --name first-run --modality text --data questions.csv \
  --provider openai --model "$MODEL_ID" --mu 0,0.25,0.5,0.75,1 \
  --distortions-per-question 2 --yes
chameleon settings -p first-run
chameleon doctor -p first-run
```

`--mu` and the original `--miu` spelling are aliases. Lists, ranges such as `0-1:0.1`, and seeded random grids such as `--mu random:1000 --mu-seed 42` are accepted. The baseline is added if omitted. `--variants`, `--n` and `-N` alias `--distortions-per-question`.

The standard setup defaults to **ten nonzero μ levels (0.1 through 1.0), plus μ=0, and N=10**. Total target requests per model are `questions × (1 + nonzero_levels × N)`: 100 questions with the defaults require **10,100 responses**. The explicit example above uses two variants at four nonzero levels, so its two questions require 18 responses. Generation requests are additional. The quick preset remains an explicit smaller option.

Inspect or change the same settings used by the dashboard:

```bash
chameleon settings -p first-run --json
chameleon settings -p first-run --mu 0,0.25,0.5,0.75,1 --seed 42
```

If variants already exist, a change to their experimental design requires `--reset-variants`. Inspect the current configuration before resetting it. For media projects, the Settings tab also exposes **Model transport settings (JSON)**. The equivalent CLI flag is `settings --transport JSON`. See [transport settings](docs/modalities.md#transport-settings).

### 3. Generate and review

`connect` makes an actual diagnostic request. `distort` makes model requests when the selected axis changes question wording. Hosted providers may charge for both operations.

```bash
chameleon connect -p first-run --role generator
chameleon distort -p first-run --yes
chameleon review -p first-run --export review.csv
```

Read every generated variant alongside its original and fixed choices. Correct ambiguous wording or changed facts in the review file, then import the edited file. After checking every variant, record the approval:

```bash
chameleon review -p first-run --import review.csv
chameleon review -p first-run --approve --all \
  --reviewer "Your name" --reason "Checked each variant against the original facts, choices and answer."
```

Use `--question-id ID` instead of `--all` to select questions, or `--reject` to record a rejection. Approval is tied to the exact reviewed content. Editing a question or replacing an asset requires another review. The target never receives the answer key or review explanation.

### 4. Evaluate and read the report

```bash
chameleon connect -p first-run --role target
chameleon evaluate -p first-run
chameleon report -p first-run --failures 10
chameleon report -p first-run --markdown --pdf
chameleon report -p first-run --json > report.json
```

Evaluation prints its report in the terminal. `report` reopens the latest saved run; use `--run RUN_ID` for an earlier one. The terminal report includes the Chameleon Score, its confidence interval when available, baseline accuracy, response and review coverage, per-μ results and paired failures. It reads the same output as the dashboard. JSON output contains `run_directory`, `summary` and `failures`.

Each direct run under `Projects/first-run/results/direct/` contains `results.csv`, `failures.csv` and a `final_report/` folder with `REPORT.md` and `score.json`. The Markdown links to the run's CSV evidence. Keep the complete run folder when sharing those links.

**Export without another model call.** The `report` command reads saved results locally. Add `--pdf` to write `final_report/REPORT.pdf`. Add `--markdown` to print the path to the automatic Markdown report. To make standalone copies, use `chameleon report -p first-run --markdown review.md --pdf review.pdf` with new filenames. Direct `evaluate` accepts the same flags. The PDF includes the per-μ calculation, usage and a selection of failures. The CSVs retain every response. Docker and dashboard installs include PDF support. For a minimal CLI checkout, install it with `python -m pip install -e '.[pdf]'`.

The CSV records one row per question and variation, including `mu`, `question_id`, `distortion_id`, `trial_index`, `expected_answer` and `model_answer`. `is_correct` is **1** for correct, **0** for incorrect, and **blank** for failed or unanswered requests; inspect `evaluation_status` alongside it. Incomplete evaluations withhold the headline score. An explicit `--allow-unreviewed` run is exploratory and reports its provisional status.

![Actual captured Chameleon CLI report showing score calculations and failures](docs/images/cli-report.png)

This captured CLI transcript covers **three questions, μ = 0, 0.5 and 1, N = 2**. That makes 3 baseline requests and 12 variants. The [CSV](docs/example-results.csv) lets you check each 0 or 1 against the model's raw answer and the fixed answer key.

### 5. Inspect saved runs, resume and estimate costs

```bash
chameleon runs -p first-run
chameleon runs -p first-run --run RUN_ID --logs
chameleon evaluate -p first-run --resume RUN_ID
chameleon estimate -p first-run
```

Resume keeps completed responses and retries unresolved rows in the same recorded run. A different experiment or target needs a new run. The cost calculator separates generator and target request counts, assumed tokens and pricing provenance; unknown prices remain unknown. Reports retain provider-reported token usage where available. See [run management and costs](docs/run-management.md) for details and flags.

### 6. Verify a result and compare models

In **Results**, click **Verify saved run**. For a comparison, run another model on the same reviewed project, choose its result, then open **Compare saved runs**. Select the earlier reference and click **Compare runs**. You can download the comparison as JSON. The equivalent commands use the IDs from `chameleon runs`.

```bash
chameleon verify -p first-run --run RUN_ID
chameleon compare -p first-run --reference RUN_ID --candidate SECOND_RUN_ID
chameleon compare -p first-run --reference RUN_ID --candidate SECOND_RUN_ID --json > comparison.json
```

Both commands work from saved evidence without sending model requests. Verification checks the journal, inputs, answers and score. Comparison requires two complete, reviewed runs on identical trials and reports the difference in score points with gains and losses at each μ. For text rewrites, inspect **Observed wording changes** for repeated wording and any levels where measured change decreased. [See the calculations and limits](docs/scoring.md).

## Run a media benchmark

For local multiple choice, run the dashboard and model in the same native Python environment on the same machine. Use Python 3.11 or 3.12. Install FFmpeg and FFprobe for video. From this checkout, activate your environment and start one server.

```bash
python -m pip install -e '.[ui,local-media]' 'pypdf>=6.1,<7'
python -m chameleon.media.server --modality audio
```

Use `image`, `audio` or `video`. The first start downloads the selected model weights. Wait for port 8090, then open another terminal with the same environment. These commands generate two public WAV fixtures, run six real predictions with one interruption and resume, verify the result, and open the dashboard on the resulting project.

```bash
python -m scripts.release_media --modality audio --root trial
chameleon --projects-dir trial/evidence/audio/projects runs -p media-check
chameleon --projects-dir trial/evidence/audio/projects report -p media-check --markdown --pdf
chameleon ui --projects-dir trial/evidence/audio/projects
```

Select **media-check** and open **Results**. Use a fresh root to repeat the check. For images or video, replace `audio` in the commands and project paths, and restart the model server for that modality. [Model inputs, limits and replay instructions](docs/modalities.md#local-media-models) explain how the targets choose a label.

For your own files, select the modality in setup, upload the manifest and assets, and choose **Local / OpenAI-compatible → Chameleon local media**. The preset fills the model ID, server address and asset-only settings. It starts with one variant per nonzero μ to reduce duplicate changes on short clips or small images. You can adjust this count. Check the connection, launch, inspect each changed asset and record your review before continuing. The equivalent CLI setup for your own WAV files is below.

```bash
chameleon validate --modality audio --data audio.csv
chameleon init --name sounds --data audio.csv --modality audio --local-server media --mu 0,0.5,1 --variants 1 --yes
chameleon connect -p sounds
chameleon distort -p sounds --yes
chameleon review -p sounds --export audio-review.csv
```

Check each transformed file against its original and record your decision with `chameleon review`. Then [evaluate and export](#4-evaluate-and-read-the-report) using `sounds` as the project name. Time series and recorded sensor projects use a text-capable endpoint and complete CSV data. [See the numeric setup](docs/modalities.md#numeric-table-models).

### Other media endpoints

Add `asset_path` and a nonblank `invariants` description to each question row. Relative paths resolve against the manifest's directory. The importer copies each asset into the project and records its content hash. See the [media manifest example and format requirements](docs/modalities.md#input-manifest).

For a reviewed image dataset in `image_questions.csv`, this experiment changes the images while keeping question wording unchanged:

```bash
chameleon init --name image-run --modality image --data image_questions.csv \
  --provider openai --model "$VISION_MODEL" --mu 0,0.25,0.5,0.75,1 \
  --axis media --transform blur --parameters '{"max_radius":2}' --seed 42 --yes
chameleon settings -p image-run
chameleon distort -p image-run --yes
chameleon review -p image-run --export image-review.csv
```

Review the original and transformed assets in the dashboard or open the asset paths listed in the exported CSV. Record approvals, then use the same `evaluate` and `report` commands as for text. Use `--axis question` to change wording while preserving the asset, or `--axis joint` to change both at the same μ.

| Modality | Built-in media transforms | Main input requirement |
| --- | --- | --- |
| `image` | Blur, brightness | PNG, JPEG or WebP |
| `audio` | Gain, bounded noise | 8-, 16- or 32-bit PCM WAV. Local CLAP accepts up to 10 seconds at up to 192 kHz. |
| `video` | Blur, brightness | MP4, MOV or WebM; FFmpeg required |
| `time_series` | Bounded jitter | Numeric CSV with an unchanged first time/index column |
| `sensor` | Bounded jitter | Recorded sensor CSV with an unchanged first time/index column |

The [modality guide](docs/modalities.md) lists exact transform IDs, parameter names, invariants, format limits and model transport support. The sensor module reads recorded measurements. If the first column uses a name such as `timestamp`, run `chameleon validate --modality sensor --data questions.csv --time-column timestamp` and pass `--parameters '{"time_column":"timestamp"}'` to `init`. Once created, `chameleon validate -p NAME` uses the saved settings.

## Connect hosted or local models

The generator and target can use the same or different models. Text connectivity is implemented for the providers below. Media support depends on both the provider transport and selected model; consult the [transport matrix](docs/modalities.md#provider-transport-matrix).

| Provider | CLI value | Default credential variable |
| --- | --- | --- |
| OpenAI | `openai` | `OPENAI_API_KEY` |
| Anthropic Claude | `anthropic` | `ANTHROPIC_API_KEY` |
| Google Gemini | `gemini` | `GEMINI_API_KEY` |
| xAI Grok | `xai` or `grok` | `XAI_API_KEY` |
| OpenRouter | `openrouter` | `OPENROUTER_API_KEY` |
| Mistral | `mistral` | `MISTRAL_API_KEY` |
| Existing compatible server | `openai-compatible` | Explicit `--api-key-env NAME` if needed |

The Docker image includes the provider adapters. An existing Python installation can add them with `python -m pip install -e '.[providers]'`. Use provider model IDs exactly, including publisher prefixes when required by OpenRouter.

For a local model, start LM Studio, llama.cpp, vLLM or another server with the required compatible API, then use its served model ID and address:

```bash
chameleon init --name local-run --data questions.csv --yes \
  --provider openai-compatible --model "$LOCAL_MODEL" \
  --base-url http://localhost:1234/v1
chameleon connect -p local-run
```

The dashboard's local-server presets fill editable URLs. CLI initialization and
connection checks accept `--local-server PRESET`; use it with the compatible
provider and your exact loaded model ID. The `media` preset selects the ID from the project modality.

| Preset | Suggested local base URL | Server documentation |
| --- | --- | --- |
| `media` | `http://127.0.0.1:8090/v1` | [Chameleon local media](docs/modalities.md#local-media-models) |
| `lmstudio` | `http://localhost:1234/v1` | [LM Studio](https://lmstudio.ai/docs/developer/openai-compat) |
| `llama_cpp` | `http://localhost:9931/v1` | [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) |
| `vllm` | `http://localhost:8000/v1` | [vLLM](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/) |
| `ollama` | `http://localhost:11434/v1` | [Ollama](https://docs.ollama.com/api/openai-compatibility) |

These are editable starting points, not server discovery. Current llama.cpp
documentation uses port 9931; older installations and Chameleon's pinned release
test use an explicitly selected port 8080. Use the address shown by your server.

A server without authentication needs no key. From the Docker container, a model on the host is reached through `http://host.docker.internal:1234/v1`; the server must listen on an interface reachable from the container. Chameleon does not borrow an unrelated cloud key for a custom server.

To compare targets, evaluate the same saved, reviewed variants rather than generating a different benchmark for each model:

```bash
chameleon evaluate -p first-run --provider anthropic --model "$CLAUDE_MODEL"
chameleon evaluate -p first-run --provider gemini --model "$GEMINI_MODEL"
```

Compare score versions and experiment fingerprints before interpreting score differences.

## Interpret the score

New projects calculate N trial accuracies at each nonzero μ, each trial containing one variant of every original question. The default performance at that μ is the median of those trial accuracies. The baseline runs once. The headline score is 100 times the equally weighted average of the per-μ performances. Mean aggregation, median outcomes within each question and severity weighting are configurable alternatives.

Reports show each μ's sample counts, trial accuracies, mean, median, selected performance, weight and contribution to the final score. The 95% bootstrap interval resamples whole questions with their variants and recomputes the chosen statistic. See the [complete calculation and worked example](docs/scoring.md).

**A zero score can still include correct answers.** In the [one-question example](docs/scoring.md#why-can-28-correct-answers-score-zero), Qwen answered 28 of 101 requests correctly, yet the median at every μ was zero. One original question gives no confidence interval. Open **Changes from baseline** to see losses and recoveries. In **Every answer and failure**, filter by changed correctness, invalid answers, output cutoffs or unanswered requests. The CSV keeps the raw answer and the provider's finish reason when available.

Read the score with baseline accuracy, response coverage, review coverage and the accuracy curve. A model that answers half of the questions correctly at every level scores 50/100 despite having no degradation. Baseline agreement includes consistently wrong answers; correctness retention describes questions that were answered correctly at baseline.

A transport failure leaves the run incomplete. Under the default choice-aware parser, `A: Paris` can be correct when choice A is exactly Paris, while label-only format compliance is reported separately. Conflicting or ambiguous answers remain invalid. Strict label-only parsing is available. Existing projects without scoring settings keep their legacy mean/severity/strict behavior and existing reports remain unchanged. A review rejection means the transformation needs repair. The report exposes original/variant pairs, raw responses, media hashes and transformation provenance.

One modality's μ schedule is not calibrated to another's. Image blur and audio noise can use the same numerical range without being equally difficult. Compare matched experiments and keep separate modality results visible. Robustness under tested changes is evidence about those tasks, not proof of general understanding.

## Existing CLI and batch workflows

The existing CLI remains available. `list`, `status`, `doctor`, `edit`, `config`, `delete` and `workflow` continue to manage projects. A normal `workflow` run that generates new variants pauses for review before evaluation. Use `--allow-unreviewed` only for an explicit exploratory run; its report remains provisional. `chameleon modules` lists the executable modules; add `--json` for machine-readable output. `settings` controls one experiment's saved design; `config` is the existing global configuration command. Use `chameleon COMMAND --help` for all flags.

The OpenAI Batch path is for multiple-choice text projects; reference answers use direct evaluation. Select `--evaluation-mode batch` during initialization or `--mode batch` during evaluation. After the job completes, `chameleon analyze -p NAME` writes the legacy charts and `EXECUTIVE_REPORT.md` under `results/analysis/`. Batch CRI weights response rows within each μ; the direct Chameleon Score balances original questions. Batch intervals resample rows, and its McNemar comparisons use one variant per question with unadjusted p-values. Treat those analyses as exploratory when repeated variants or multiple comparisons matter.

The optional `chameleon demo` command is an explicitly synthetic offline fixture for installation checks. It is separate from the real benchmark workflow.

## Verify a release

Run `python -m pytest tests` for the regression suite. The separate
[real model release journey](docs/release-verification.md) runs Qwen and SmolVLM in one CPU job. Three additional jobs run CLIP, CLAP and X-CLIP. It exercises the CLI and
Chromium dashboard and saves reports, prediction evidence and browser traces.
It also documents the tested actions and the limits of that evidence.

## Architecture, research and license

See [kernel and module architecture](docs/architecture.md), [modality details](docs/modalities.md) and [contributing](CONTRIBUTING.md).

The project is inspired by [Cohen-Inger et al., *Forget What You Know about LLMs Evaluations – LLMs are Like a Chameleon* (2025)](https://arxiv.org/abs/2502.07445). In this package, μ is a normalized rewrite/transform strength, not an API temperature setting. The Chameleon Score and its weighting are package-specific choices.

```bibtex
@software{chameleon2025,
  title={Chameleon: Multimodal Robustness Benchmark},
  author={Steve Solun},
  year={2025},
  url={https://github.com/stevesolun/Chameleon}
}
```

[MIT license](LICENSE).
