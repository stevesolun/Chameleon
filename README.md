# Chameleon

Chameleon measures how a language model’s multiple-choice accuracy changes when a question is rephrased. Starting with a question, its choices and a known answer, Chameleon changes only the question wording. It scores the original and the rewrites against the same key and pairs their responses by question ID. The **Chameleon Score (0–100)** summarizes accuracy across the requested distortion levels. The per-level curve and the individual answers show where performance changes.

The experiment is inspired by the Chameleon Benchmark Overfit Detector (C-BOD). In the paper, μ controls the rephrasing model’s sampling temperature. In this package, μ selects a rewrite instruction on a normalized 0–1 scale, and the generator sets temperature separately as a function of μ. The weighting and Chameleon Score are specific to this package. [C-BOD methodology, §3.1](https://arxiv.org/html/2502.07445v2#S3.SS1)

## Start the benchmark dashboard

A localhost link works only while Chameleon is running on your computer. Clone the repository, then use the launcher from a normal terminal:

```bash
git clone https://github.com/stevesolun/Chameleon.git
cd Chameleon
python3 start.py
```

On Windows, use `py -3 start.py`. You can also double-click **Start Chameleon.command** on macOS or **Start Chameleon.cmd** on Windows. Python 3.9 or newer is required for the launcher; Python 3.11 or newer is recommended.

The launcher checks whether Docker and Compose can run. If they are ready, it builds and starts the container. Otherwise, it creates or reuses this checkout’s `.venv` and installs the dashboard and model adapters there. First startup needs internet access to download dependencies. It opens the browser only after the dashboard responds to a health check. Keep the terminal open while working; Ctrl+C stops the server. Projects and reports persist in `Projects/`.

In the dashboard, **upload your questions, connect a model, generate and review the rewrites, then run the benchmark**. Hosted models require your provider’s API key; local models require a running compatible server. The application does not download or start a local model itself.

If startup fails, the terminal shows the reason. Run diagnostics without installing or launching anything:

```bash
python3 start.py --check
```

Use `--mode docker` to require Docker, `--mode python` to use the local environment, or `--port 8502` when port 8501 is occupied. If an editor or agent sandbox blocks local sockets, run the launcher from your operating system’s regular Terminal or PowerShell.

To keep the Docker dashboard running after closing the terminal, use `python3 start.py --mode docker --detach`. The launcher still waits for the health check before opening the browser. Stop it later with `docker compose stop chameleon` from the checkout.

**Direct Docker startup** also works:

```bash
docker compose up --build
```

Wait for the dashboard’s startup message, then open [localhost:8501](http://localhost:8501). Docker must remain running. You can stop it with Ctrl+C and resume with `docker compose up`.

**Python installation without the launcher:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[all,ui,providers]'
chameleon ui
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. The optional `chameleon demo` command produces a synthetic example report without model requests. It is separate from the real benchmark workflow above.

## Run a benchmark from the command line

### 1. Prepare the CSV

Save a UTF-8 CSV with one row per original question. Here is a complete two-question example you can save as `questions.csv`.

```csv
question_id,subject,question,answer_options,correct_answer
math_01,Arithmetic,What is half of eighteen?,"{""A"":""Six"",""B"":""Nine"",""C"":""Twelve""}",B
math_02,Arithmetic,Which number is the smallest prime?,"{""A"":""One"",""B"":""Two"",""C"":""Three""}",B
```

| Column | What to enter |
| --- | --- |
| `question` | The question text. |
| `answer_options` | A JSON object mapping two to eight option letters A–H to answer text. Double the inner quotation marks in CSV as shown above. |
| `correct_answer` | Use one option letter for a single-answer benchmark. The OpenAI Batch path also supports comma-separated answer keys such as `"A, C"` and scores them as unordered sets. |
| `question_id` | Optional. Supply a unique ID across all source files to track a question across runs. Import generates an ID when omitted. |
| `subject` | Optional. A category such as Arithmetic for per-subject summaries. |

### 2. Validate and create a project

The example uses direct evaluation with `gpt-4o-mini`. For another target, use the model ID supplied by your provider or local server and follow the endpoint instructions below. These setup commands run locally.

```bash
chameleon validate --data questions.csv
chameleon init --name first-run --model gpt-4o-mini --data questions.csv --preset quick --yes
chameleon validate -p first-run
```

Repeat `--data` to import several files. The importer also accepts TSV, JSON, JSONL and Excel workbooks. The quick preset evaluates each original once, then one rewrite at each of μ = 0.3, 0.6 and 1.0. The two sample questions therefore produce eight target evaluations. For a complete sweep, use `--preset full`, which requests ten rewrites at each of ten nonzero levels (μ = 0.1 through 1.0), or 101 evaluations per question including baseline. To choose settings interactively, run `chameleon init`. Use `chameleon init --help` to see preset and override options.

### 3. Check credentials and run each stage

This example uses OpenAI for both roles, so it needs only `OPENAI_API_KEY` in your environment or `Projects/first-run/.env`. The generator receives original stems. The target receives each presented stem and its answer choices. Hosted providers can charge for both stages.

```bash
chameleon doctor -p first-run
chameleon distort -p first-run --provider openai --model gpt-4o-mini
```

`doctor` reports the configured generator and target separately, including credential presence. Before the first override it shows the default Mistral generator. Running `chameleon distort -p first-run` with the default configuration uses that generator and requires `MISTRAL_API_KEY`. The explicit OpenAI command above uses the OpenAI credential. Account access and quotas are checked when a live stage contacts the provider. Before submitting evaluation, compare some entries in `Projects/first-run/distorted_data/distortions_complete.csv` with their originals. Check whether any quantities, qualifiers, or negations changed and whether the same choices still answer the question.

```bash
chameleon evaluate -p first-run
```

Open the printed **`REPORT.md`** in the run directory under `Projects/first-run/results/direct/`. Alongside it, `results.csv` contains the scored rows, `score.json` the exact score and uncertainty, and `failures.csv` the original and rewritten prompts for each failure.

For the OpenAI Batch workflow, initialize the project with `--evaluation-mode batch` or select `--mode batch` at evaluation. Once that job finishes, `chameleon analyze -p first-run` reads `results/results.csv` locally and writes the charts, tables and executive report under `results/analysis/`. For project status, run `chameleon status -p first-run`. Projects are relative to the working directory by default. Pass the same `--projects-dir` to each command to use another location.

## Choose a target model

The generator and target can use the same model or different models. The provider names below work for both `distort` and direct `evaluate`. For native Claude, Gemini, Grok and OpenRouter access from a Python installation, install the provider adapters with `python -m pip install -e '.[providers]'`. The Docker image includes these adapters. Use the exact model ID available in your account or on your server.

| Target | CLI `--provider` | Default key variable | Model ID |
| --- | --- | --- | --- |
| OpenAI | `openai` | `OPENAI_API_KEY` | An OpenAI model ID |
| Anthropic Claude | `anthropic` | `ANTHROPIC_API_KEY` | An Anthropic Claude model ID |
| Google Gemini | `gemini` | `GEMINI_API_KEY` | A Gemini API model ID |
| xAI Grok | `xai` (alias `grok`) | `XAI_API_KEY` | An xAI Grok model ID |
| OpenRouter | `openrouter` | `OPENROUTER_API_KEY` | The model slug from OpenRouter, including its publisher |
| Local or hosted OpenAI-compatible chat server | `openai-compatible` | Use `--api-key-env NAME` if the endpoint requires a key | The model ID exposed by that server |

To compare targets, evaluate the **same saved variants** for each run. Here `CLAUDE_MODEL` and `GEMINI_MODEL` are shell variables you set to provider model IDs. Chameleon saves a separate report for each direct run. Compare its dataset fingerprint, score version, μ grid and review coverage with the other run before interpreting score differences.

```bash
chameleon evaluate -p first-run --provider anthropic --model "$CLAUDE_MODEL"
chameleon evaluate -p first-run --provider gemini --model "$GEMINI_MODEL"
```

For a fully local run, start a server exposing OpenAI-compatible chat completions, set `LOCAL_MODEL` to its served model ID and create a fresh project. The following example uses port 1234. Generate the rewrites, review them in the dashboard, then evaluate the target. A server without authentication needs no API key.

```bash
chameleon init --name local-run --data questions.csv --yes --model "$LOCAL_MODEL" \
  --provider openai-compatible --base-url http://localhost:1234/v1
chameleon distort -p local-run --provider openai-compatible --model "$LOCAL_MODEL" \
  --base-url http://localhost:1234/v1
# After reviewing the rewrites
chameleon evaluate -p local-run
```

To save a provider choice, supply `--provider` and `--model` during scripted `init`. A compatible endpoint also needs `--base-url`. `--api-key-env` takes the **name** of an environment variable. Use the same flags with `distort` to select the generator. Project configuration stores provider settings and credential variable names. You can also import externally prepared rewrites in the review interface. From the Docker dashboard, a model on the host at port 1234 is reached via `http://host.docker.internal:1234/v1`. The host server must listen on an interface reachable from the container.

### Use a Python model adapter

If your target uses another protocol, supply a Python function that accepts a question and a dictionary of choices and returns one option letter. The function receives the rewritten stem and choices only. This runnable example scores a first-choice baseline against the offline demo questions. Replace `first_choice` with your inference function to evaluate your model.

```python
from chameleon.kernel import BenchmarkKernel

def first_choice(question, choices):
    return next(iter(choices))

kernel = BenchmarkKernel(projects_dir="Projects")
project = kernel.load_project("demo")
outputs = kernel.evaluate(
    project,
    model="first-choice",
    provider="python",
    answer_fn=first_choice,
    require_review=False,  # The bundled example has no recorded human review.
)
print(outputs["report"])
```

## Review questions in the browser

```bash
python -m pip install -e '.[all,ui,providers]'
chameleon ui --projects-dir Projects --port 8501
```

Open the local URL printed by the command. Upload your questions and select a grid, then choose a generator or import rewrites. The generator and target selectors each accept hosted providers or a local compatible endpoint. Keys entered in the dashboard apply to the browser session. In the review table, compare each rewrite with the original, verify the fixed choices and key, and edit or approve the text. Select your target endpoint to evaluate the reviewed questions. The results view includes the score, accuracy by μ, coverage and downloadable reports.

To supply prepared rewrites, use the demo’s `distorted_data/distortions_complete.csv` as a column template. Supply `question_id`, `question_text` (the original), `distorted_question` (the presented version), `options_json`, `answer` and `miu`. Include one exact original at μ = 0 per question and cover the project’s configured levels for every ID. Import the CSV in the review tab, then approve the rewrites there.

## Read the results

For **direct evaluations**, open `REPORT.md` and `score.json` in the run’s output directory. The report pairs each original with its variants. Per level, it averages correctness across each question’s variants before averaging questions. The headline score weights these level accuracies by `exp(2μ)`. Baseline agreement measures how often the same answer recurs, including when the original answer was wrong. The separate retention metric measures how often the model stays correct on questions it originally answered correctly. The 95% interval resamples whole questions with all their variants together. It describes uncertainty across the sampled questions, conditional on the chosen prompts, evaluator and reviewed variants. A small or unrepresentative dataset limits what that interval can establish.

Check response coverage and review status alongside the headline. A transport failure leaves the run incomplete. A response in an invalid format counts as incorrect. Inspect `failures.csv` against the corresponding row in `results.csv`; a changed negation or shifted quantity can explain an apparent model error. With unreviewed paraphrases, the score is provisional. Structural validation checks IDs, levels, fixed choices and answer keys. Human review checks whether each rewrite still expresses the intended question.

For **OpenAI Batch results and the bundled demo**, use the files listed below in `results/analysis/`.

Start with **accuracy at μ = 0** and the **accuracy curve**. Here μ (stored as `miu`) selects the rewrite instruction. At 0 the question is unchanged. At 0.1–0.3 the generator asks for small vocabulary changes. At 0.7–0.9 it permits extensive restructuring. At 1.0 it requests the strongest readable rewrite and permits a minor, unambiguous typo in an ordinary word. All levels aim to preserve the same correct answer. Actual rewrites can differ in difficulty or meaning even at the same μ. Review the texts before attributing a change to model behavior.

| Question | File in `results/analysis/` | How to read it |
| --- | --- | --- |
| Does accuracy change? | `01_accuracy_by_miu.csv` and `.png` | Compare the fraction of correct responses at each level with baseline. A move from 80% to 70% is a 10 percentage point decrease. |
| Which subjects change most? | `02_accuracy_by_subject_miu.csv`, `02_subject_miu_heatmap.png`, `09_delta_accuracy_heatmap.csv` | Inspect each subject’s baseline, sample size and change. The delta CSV stores differences in accuracy fractions. |
| How does a model score across levels? | `03_chameleon_robustness_index.csv`, `05_model_comparison.csv` | Compare the Chameleon Robustness Index (CRI) on matched items, variants and μ levels. Read it alongside baseline accuracy. |
| How steep is the trend? | `04_elasticity.csv` and `.png` | A fitted slope of −0.05 means −0.5 percentage points in accuracy per 0.1 increase in μ. A flat slope can occur at any accuracy level. |
| Which errors deserve review? | `06_error_taxonomy.json`, `07_confusion_clusters.json`, `10_question_difficulty_tiers.json` | Inspect response formats, groups of similar failed questions and examples with pronounced accuracy changes. |
| How uncertain are the estimates? | `08_bootstrap_intervals.csv`, `11_mcnemar_distortion.csv`, `12_mcnemar_subject.csv` | Read the number of paired questions and the direction of the accuracy change alongside each p-value. McNemar tables appear when enough pairs are available. |
| Where is the overview? | `EXECUTIVE_REPORT.md`, `13_key_insights.png` | Read the report alongside the scored rows to investigate individual cases. |

**Score.** In the batch and demo reports, the Chameleon Score equals `100 × CRI`. CRI is a weighted mean of the per-level accuracies. For the observed levels in a group, the weight at μ is `exp(2μ) / sum(exp(2μ))`. With both endpoints present, μ = 1.0 receives about 7.39 times the weight of baseline. CRI measures absolute accuracy under that weighting. A model with 50% accuracy at every level scores 50/100 and shows zero change from baseline. Batch CRI weights response rows equally within μ. Direct scoring weights original questions equally within μ. Compare score versions and the dataset fingerprint when comparing runs, especially when question counts or variants differ. A low score can therefore reflect weak baseline performance, sensitivity to rewriting, or both.

**Question tiers** compare each question’s mean correctness at the lowest and highest observed μ. The “Chameleon Breaker” label flags baseline accuracy ≥70% and high-μ accuracy <30%. With one response at each level, even a single correct-to-incorrect switch meets the rule. Inspect the rewrite and response before drawing conclusions about how the model reasoned.

**Statistical scope of the batch analysis.** The `chameleon analyze` report bootstraps response rows within each model and μ level. Multiple paraphrases of one original can be correlated, which can make these intervals too narrow. This report’s McNemar tests pair each original with the first available variant at each comparison level and report unadjusted p-values. The global test needs at least 10 paired questions and the per-subject test needs at least 5. Use the paired results for exploratory comparisons and account for repeated variants and multiple testing in formal studies.

## Run CLI commands in Docker

The `chameleon` Compose service publishes the dashboard on the loopback interface and mounts `./Projects` as `/app/Projects`. To use another host port, set `CHAMELEON_PORT=8502` in the checkout’s Compose `.env` file and open `http://localhost:8502`. From the checkout, you can also run CLI commands against those projects.

```bash
docker compose run --rm chameleon chameleon demo --project docker-demo
docker compose run --rm chameleon chameleon status -p docker-demo
```

For hosted runs, supply the provider’s key through the shell or Compose environment. Use a compatible endpoint to connect a model already running on your host or a remote machine.

## How modules fit together

The kernel selects the benchmark module for each project's modality. The text module runs today. It validates the questions, creates and reviews variants, then sends each question and its fixed choices through the selected target adapter. See the [kernel and text module guide](docs/architecture.md) for the Python extension points.

The [modality design](docs/modalities.md) describes the proposed image, audio, video, time-series and sensor modules, including separate strengths for changes to the question and changes to the media. Each module needs a way to verify that the evidence for the original answer survives the transformation.

## Citation and license

```bibtex
@software{chameleon2025,
  title={Chameleon: LLM Robustness Testing Framework},
  author={Steve Solun},
  year={2025},
  url={https://github.com/stevesolun/Chameleon}
}
```

For the research motivation, see [Cohen-Inger et al., *Forget What You Know about LLMs Evaluations – LLMs are Like a Chameleon* (2025)](https://arxiv.org/abs/2502.07445).

See the [contributor guide](CONTRIBUTING.md) and [MIT license](LICENSE).
