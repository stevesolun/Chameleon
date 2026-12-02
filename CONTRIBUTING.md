# Contributing to Chameleon

## Set up a local checkout

Fork the repository, clone your fork and run these commands from its root. Python 3.11 works for the example. On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1` to activate the environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[all,dev,providers,ui]'
python -m pytest
chameleon --help
```

To exercise the installed command and the real analysis pipeline with synthetic data, run the offline demo in a temporary project directory. Open the report path printed by the command.

```bash
chameleon --projects-dir ./scratch-projects demo
```

## Find the relevant code

| Area | Location |
| --- | --- |
| Module registry and text module | [Kernel and text module guide](docs/architecture.md) |
| Command parsing and project setup | `chameleon/cli/` |
| Schemas, validation and project files | `chameleon/core/` |
| Paraphrasing prompts, generation and checks | `chameleon/distortion/` |
| Batch evaluation and scoring | `chameleon/evaluation/batch_processor.py` |
| Target provider adapters and Python callable integration | `chameleon/models/providers.py` |
| Direct request evaluation and grading | `chameleon/evaluation/direct.py` |
| Question-balanced score, confidence intervals and reports | `chameleon/benchmark.py` |
| Local review and evaluation interface | `chameleon/ui.py` |
| Modality extension design | [Modality modules](docs/modalities.md) |
| Batch analysis pipeline and executive report | `chameleon/analysis/analysis.py` |
| Regression tests | `tests/` |

## Submit a change

1. Describe the question or bug your change addresses. For a bug report, include the command, expected and observed behavior, Python version and a small synthetic input that reproduces the issue.
2. Implement the change and exercise its normal entry point. For a scoring or pairing change, show a small case whose outcome can be checked by hand.
3. Run `python -m pytest`. Update the README examples if the CLI, data format or interpretation changed.
4. In the pull request, summarize the user-visible change and list the checks you ran. Keep API keys, provider outputs containing private data and generated project directories out of the patch.

Keep discussion respectful and focused on the technical question. Describe what a metric measures, including its units, how observations are paired, and what users can infer from the result.
