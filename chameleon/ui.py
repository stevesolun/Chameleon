"""Local browser workspace backed by the same benchmark kernel as the CLI."""

import argparse
import io
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from importlib.util import find_spec
from pathlib import Path, PurePosixPath


def launch(projects_dir="Projects", port=8501):
    """Launch an optional UI bound to this machine, not the public network."""
    if find_spec("streamlit") is None:
        print('Install the browser UI: python -m pip install "chameleon-eval[ui,analysis]"')
        print('From a source checkout: python -m pip install -e ".[ui,analysis]"')
        return 1
    return subprocess.call([
        sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()),
        "--server.address", "127.0.0.1", "--server.port", str(port),
        "--browser.gatherUsageStats", "false", "--", "--projects-dir",
        str(Path(projects_dir).expanduser().resolve()),
    ])


def create_benchmark_project(data, name, model, projects_dir, levels, variants, provider="openai", base_url=None,
                             modality="text", experiment=None, mu_generation=None, scoring=None):
    """Compatibility helper; lifecycle behavior lives in the shared kernel."""
    from chameleon.kernel import BenchmarkKernel
    kernel = BenchmarkKernel(projects_dir)
    kernel.create_project(
        data, name, model, levels, variants, provider=provider, base_url=base_url,
        modality=modality, experiment=experiment,
        mu_generation=mu_generation, scoring=scoring,
    )
    return kernel.load_project(name)


def check_model_connection(model, provider, base_url=None, api_key=None, *, modality="text", sample=None, transport=None):
    """Send one explicit diagnostic request through the real selected adapter."""
    if modality == "text":
        from chameleon.models.providers import create_target_adapter
        with create_target_adapter(model, provider=provider, base_url=base_url, api_key=api_key) as adapter:
            response = adapter.complete([{"role": "user", "content": "Reply with the word OK."}])
    else:
        from chameleon.models.multimodal import create_multimodal_adapter
        if sample is None:
            raise ValueError("Add a question with an asset to test this modality.")
        with create_multimodal_adapter(model, provider=provider, modality=modality,
                                      base_url=base_url, api_key=api_key, settings=transport) as adapter:
            response = adapter(sample["question"], sample["choices"], sample["assets"])
    if not response.strip():
        raise ValueError("The model returned no text. Check that this model supports text chat completions.")
    return True


def validate_reviewed_variants(project, data, question_ids=None):
    """Use the selected module's shared source/answer/grid invariants."""
    from chameleon.kernel import BenchmarkKernel
    return BenchmarkKernel(project.project_dir.parent).validate_variants(project, data, question_ids)


def report_archive(directory):
    """Make a download of one run's public result files, never project credentials."""
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name in ("REPORT.md", "score.json", "results.csv", "run_metadata.json", "failures.csv"):
            path = Path(directory) / name
            if path.is_file():
                bundle.writestr(name, path.read_bytes())
    return archive.getvalue()


def parse_mu_grid(value):
    """Use the shared grid parser, including its automatic μ=0 baseline."""
    from chameleon.core.design import parse_mu_levels
    return parse_mu_levels(value)


def format_mu(value):
    """Shortest round-trippable float label without collapsing close μ values."""
    number = float(value)
    return str(int(number)) if number.is_integer() else repr(number)


def _mu_controls(st, prefix, settings=None):
    from chameleon.core.design import DEFAULT_MU_SPEC, mu_generation_config, parse_mu_levels

    if settings is None:
        mode = st.radio("Distortion grid", ["Default: 10 nonzero μ levels", "Range μ grid", "Random μ grid", "Custom μ grid"],
                        key=f"{prefix}_mu_preset")
        saved = {}
    else:
        saved = settings.get("mu_generation", {})
        modes = ["Custom μ grid", "Range μ grid", "Random μ grid"]
        mode = st.radio("μ grid source", modes, index={"range": 1, "random": 2}.get(saved.get("method"), 0),
                        key=f"{prefix}_mu_mode")
    seed = int(saved.get("seed", 42))
    if mode.startswith("Default"):
        spec = DEFAULT_MU_SPEC
    elif mode == "Range μ grid":
        spec = st.text_input("μ range (start-end:step)", saved.get("spec", DEFAULT_MU_SPEC), key=f"{prefix}_mu_range")
    elif mode == "Random μ grid":
        count = st.number_input("Number of random nonzero μ levels", min_value=1,
                                value=int(saved.get("count", 10)), step=1, key=f"{prefix}_mu_random_count")
        seed_text = st.text_input("μ sampling seed", str(seed), key=f"{prefix}_mu_random_seed",
                                  help="Any integer, including negative values. Use the same seed to reproduce the sampled grid.")
        try:
            seed = int(seed_text)
        except ValueError as exc:
            raise ValueError("The μ sampling seed must be an integer.") from exc
        spec = f"random:{int(count)}"
        st.caption("The seed reproduces this grid. The exact sampled μ values are saved with the project and reused for each model.")
    else:
        default = ", ".join(format_mu(value) for value in settings["levels"]) if settings is not None else "0.1, 0.25, 0.5, 0.75, 1"
        spec = st.text_input("μ grid" if settings is not None else "μ values", default,
                            key=f"{prefix}_mu" if settings is not None else f"{prefix}_mu_values",
                            help="Enter nonzero values in (0, 1], or a range such as 0-1:0.1. The unchanged μ=0 baseline is always included.")
    if settings is not None and mode == "Random μ grid" and saved.get("method") == "random" and int(count) == saved.get("count") and int(seed) == saved.get("seed"):
        levels = list(settings["levels"])
    else:
        levels = parse_mu_levels(spec, seed=int(seed))
    st.caption(f"{len(levels) - 1:,} nonzero μ levels + one unchanged μ=0 baseline.")
    with st.expander("Full μ grid" if settings is None else "Full configured μ grid"):
        st.code(", ".join(format_mu(value) for value in levels), language=None)
    return levels, mu_generation_config(spec, seed=int(seed))


def _request_plan(st, question_count, levels, variants):
    from chameleon.core.design import benchmark_plan
    plan = benchmark_plan(question_count, levels, int(variants))
    st.caption(
        f"Target requests per model: {plan['question_count']:,} × (1 + {plan['nonzero_mu_count']:,} × {plan['variants_per_mu']:,}) "
        f"= {plan['target_requests']:,}. {plan['baseline_requests']:,} baselines + {plan['distorted_requests']:,} distorted questions."
    )
    return plan


def _scoring_controls(st, prefix, current=None, *, new_project=False):
    from chameleon.core.design import normalize_scoring
    scoring = normalize_scoring(current, new_project=new_project)
    methods = {
        "trial_median": "Median of N trial accuracies",
        "mean": "Mean accuracy",
        "question_median": "Mean of per-question medians",
    }
    aggregation = st.selectbox("Accuracy aggregation", list(methods), index=list(methods).index(scoring["aggregation"]),
                               format_func=methods.get, key=f"{prefix}_aggregation")
    st.caption("A trial contains one variant of every question at one μ. The default takes the median of the N trial accuracies. μ=0 uses one unchanged baseline per question.")
    weights = {"uniform": "Equal weight for every μ", "severity": "Severity weighting: exp(2μ)"}
    weighting = st.selectbox("Weight across μ levels", list(weights), index=list(weights).index(scoring["weighting"]),
                             format_func=weights.get, key=f"{prefix}_weighting")
    policies = {"choice": "Accept an exact label or matching choice text", "strict": "Require the choice label"}
    answer_policy = st.selectbox("Answer matching", list(policies), index=list(policies).index(scoring["answer_policy"]),
                                 format_func=policies.get, key=f"{prefix}_answer_policy")
    st.caption("Answer correctness and response-format adherence are reported separately. The report shows each μ's accuracy, weight, and contribution to the score.")
    return {"aggregation": aggregation, "weighting": weighting, "answer_policy": answer_policy}


def parse_transform_parameters(value):
    try:
        parameters = json.loads(value)
    except (ValueError, TypeError) as exc:
        raise ValueError("Transform parameters must be valid JSON.") from exc
    if not isinstance(parameters, dict):
        raise ValueError("Transform parameters must be a JSON object.")
    return parameters


def stage_uploaded_assets(data, uploads, directory, *, max_bytes=512 * 1024 * 1024, max_files=5000):
    """Resolve media manifest references only to explicitly uploaded files.

    ZIP members are copied individually after path, size and symlink checks.
    An upload cannot name arbitrary host files or escape its staging directory.
    """
    if "asset_path" not in data:
        raise ValueError("Media questions need an asset_path column matching the uploaded file names.")
    root = Path(directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    files = {}
    total = 0

    def write(name, payload):
        nonlocal total
        if not isinstance(name, str) or not name or "\\" in name or ":" in name:
            raise ValueError("Use relative asset names with forward slashes.")
        relative = PurePosixPath(name)
        if relative.is_absolute() or str(relative) == "." or any(part in ("..", "") for part in relative.parts):
            raise ValueError("Uploaded asset paths cannot be absolute or contain '..'.")
        normalized = str(relative)
        if normalized in files:
            raise ValueError(f"Duplicate uploaded asset: {normalized}")
        if len(files) >= max_files or total + len(payload) > max_bytes:
            raise ValueError("Uploaded assets exceed the file count or uncompressed size limit.")
        destination = root.joinpath(*relative.parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
        files[normalized] = str(destination)
        total += len(payload)

    for upload in uploads or []:
        payload = upload.getvalue() if hasattr(upload, "getvalue") else upload.read()
        if str(upload.name).lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
                for entry in bundle.infolist():
                    if entry.is_dir():
                        continue
                    if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                        raise ValueError("Asset archives cannot contain symbolic links.")
                    if entry.file_size + total > max_bytes:
                        raise ValueError("Asset archive exceeds the uncompressed size limit.")
                    write(entry.filename, bundle.read(entry))
        else:
            write(str(upload.name), payload)
    staged = data.copy()
    missing = sorted(set(staged.asset_path.astype(str)) - set(files))
    if missing:
        raise ValueError("Upload the referenced assets: " + ", ".join(missing[:8]))
    staged["asset_path"] = staged.asset_path.map(files)
    return staged


def resolve_project_asset(project, value):
    """Preview only assets within the selected project."""
    root = project.project_dir.resolve()
    path = Path(str(value))
    path = (path if path.is_absolute() else root / path).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError("The asset must be inside the selected project.") from exc
    if not path.is_file():
        raise ValueError("The project asset is missing: " + path.name)
    return path


def _preview_asset(st, project, value, modality, caption):
    import pandas as pd
    st.markdown(f"**{caption}**")
    path = resolve_project_asset(project, value)
    if modality == "image":
        st.image(path.read_bytes(), caption=path.name)
    elif modality == "audio":
        st.audio(path.read_bytes(), format="audio/wav")
    elif modality == "video":
        st.video(path.read_bytes())
    else:
        st.dataframe(pd.read_csv(path).head(200), hide_index=True, use_container_width=True)
        st.caption("Preview: first 200 rows. The evaluator reads the full asset within its size limit.")


def _experiment_controls(st, modality, prefix, current=None):
    current = current or {}
    if modality == "text":
        return {"axis": "question", "transform": "paraphrase", "seed": int(current.get("seed", 42)), "parameters": {}}
    from chameleon.media.transforms import available_transforms, default_transform
    transforms = available_transforms(modality)
    axes = ["question", "media", "joint"]
    axis = st.selectbox("What changes?", axes, index=axes.index(current.get("axis", "question")),
        format_func=lambda a: {"question": "Question wording only", "media": "Asset only", "joint": "Question and asset together"}[a],
        key=f"{prefix}_axis")
    names = list(transforms)
    saved = current.get("transform") or default_transform(modality)
    transform = st.selectbox("Asset distortion", names, index=names.index(saved) if saved in names else 0,
        format_func=lambda t: transforms[t]["label"], key=f"{prefix}_transform", disabled=axis == "question")
    st.caption("μ=0 keeps the exact original. Joint sweeps use μ for both question and asset. μ=1 applies the configured maximum; semantic preservation still requires review.")
    defaults = {name: spec["default"] for name, spec in transforms[transform].get("parameters", {}).items()}
    parameters = current.get("parameters") if transform == saved and current.get("parameters") else defaults
    raw = st.text_area("Asset distortion parameters (JSON)", json.dumps(parameters, indent=2),
        key=f"{prefix}_parameters_{transform}", disabled=axis == "question")
    with st.expander("Parameter meanings and limits"):
        st.json(transforms[transform].get("parameters", {}))
    seed = st.number_input("Media transform seed", min_value=0, max_value=4294967295,
        value=int(current.get("seed", 42)), step=1, key=f"{prefix}_seed")
    return {"axis": axis, "transform": transform, "seed": int(seed), "parameters": parse_transform_parameters(raw)}


def _connection_settings(st, name, providers, settings, prefix):
    from chameleon.models.providers import PROVIDER_SPECS
    saved = settings.get("provider", "openai")
    if saved not in providers:
        saved = providers[0]
    provider = st.selectbox(f"{name} provider", providers, index=providers.index(saved), key=f"{prefix}_provider",
        format_func=lambda p: "Mistral" if p == "mistral" else PROVIDER_SPECS[p]["label"])
    model = st.text_input(f"{name} model ID", settings.get("model", "") if provider == saved else "", key=f"{prefix}_model_{provider}")
    url = st.text_input(f"{name} base URL", settings.get("base_url") or "http://localhost:1234/v1", key=f"{prefix}_url") if provider == "openai-compatible" else None
    default_env = "MISTRAL_API_KEY" if provider == "mistral" else PROVIDER_SPECS[provider]["api_key_env"]
    saved_env = settings.get("api_key_env") if provider == saved and url == settings.get("base_url") else None
    env = st.text_input(f"{name} API key environment variable", saved_env or default_env or "", key=f"{prefix}_env_{provider}_{url}", help="Variable name only. Never paste the secret API key into project settings.")
    return {"provider": provider, "model": model, "base_url": url, "api_key_env": env or None}


def main():
    import pandas as pd
    import streamlit as st

    from chameleon.core.project import list_projects
    from chameleon.core.experiment import validate_review_bindings
    from chameleon.kernel import BenchmarkKernel
    from chameleon.models.providers import PROVIDER_SPECS
    from dotenv import dotenv_values

    parser = argparse.ArgumentParser()
    parser.add_argument("--projects-dir", default="Projects")
    args, _ = parser.parse_known_args()
    projects_dir = Path(args.projects_dir).expanduser().resolve()
    kernel = BenchmarkKernel(projects_dir)
    ui_providers = [p for p in PROVIDER_SPECS if p != "python"]
    st.set_page_config(page_title="Chameleon | Robustness benchmark", page_icon="🦎", layout="wide")
    st.title("🦎 Chameleon")
    st.markdown("**Same task. Controlled changes. How well does your model hold up?**")
    st.caption("One correct answer • Fixed answer choices • Question and asset distortions • μ = 0 to 1")
    refresh = st.session_state.pop("refresh_connections", None)
    if refresh:
        prefixes = (f"generator_provider_{refresh}", f"generator_model_{refresh}_", f"generator_url_{refresh}",
                    f"provider_{refresh}", f"target_model_{refresh}_", f"target_url_{refresh}")
        for key in list(st.session_state):
            if key.startswith(prefixes):
                del st.session_state[key]
    with st.sidebar:
        st.header("Your workspace")
        st.caption(str(projects_dir))
        st.caption("Active modules: " + ", ".join(m["title"] for m in kernel.list_modules()))
        projects = [p["name"] for p in list_projects(projects_dir) if not p.get("error")]
        if "pending_project" in st.session_state:
            st.session_state["active_project"] = st.session_state.pop("pending_project")
        selection = st.selectbox("Project", ["Create a new project", *projects], key="active_project")
        st.divider()
        st.markdown("1. Add your questions\n2. Generate and review variants\n3. Connect a model\n4. Explore failures")
    project = kernel.load_project(selection) if selection in projects else None
    settings = kernel.get_settings(project) if project is not None else None
    question_count = None
    if settings is not None:
        st.info(f"**{settings['modality']}** · {len(settings['levels']) - 1:,} nonzero μ levels + baseline · "
                f"N = {settings['variants']:,} variant(s) per question per nonzero μ · {settings['axis']} changes · "
                f"Target: {settings['target']['provider']} / {settings['target']['model']}")
        st.caption("The Settings tab shows and edits the same saved experiment used by the CLI.")
        with st.expander("Saved μ values"):
            st.code(", ".join(format_mu(value) for value in settings["levels"]), language=None)
        try:
            from chameleon.core.datasets import load_original_files
            question_count = len(load_original_files(sorted(project.original_data_dir.glob("*.csv"))))
            _request_plan(st, question_count, settings["levels"], settings["variants"])
        except (ValueError, OSError) as exc:
            st.warning(f"The request plan cannot be calculated from this project's source questions: {exc}")
    create_tab, settings_tab, review_tab, run_tab, report_tab = st.tabs([
        "1 · Questions", "Settings · μ & models", "2 · Distortion & review", "3 · Evaluate", "4 · Results"
    ])

    with create_tab:
        st.subheader("Create your benchmark")
        st.write("Add questions and assets, choose the distortion settings, and connect your model. The choices and correct answer stay fixed.")
        if project is not None:
            st.success(f"{project.config.project_name} is selected. Continue in Distortion & review to generate variants, or create another project below.")
        modules = {module["id"]: module for module in kernel.list_modules()}
        modality_names = ["text", *[name for name in modules if name != "text"]]
        modality = st.selectbox("Modality", modality_names, format_func=lambda name: modules[name]["title"], key="new_modality")
        st.caption(modules[modality]["description"])
        levels = None
        mu_generation = None
        experiment = None
        try:
            levels, mu_generation = _mu_controls(st, "new")
            experiment = _experiment_controls(st, modality, "new")
        except (ValueError, KeyError) as exc:
            st.error(str(exc))
        from chameleon.core.design import DEFAULT_VARIANTS
        variants = st.number_input("Variants per question per nonzero μ (N)", min_value=1, value=DEFAULT_VARIANTS, step=1, key="new_variants")
        st.caption("μ=0 is the unchanged baseline. Higher μ asks for a stronger change under the selected transform.")
        with st.expander("Scoring settings", expanded=True):
            new_scoring = _scoring_controls(st, "new_scoring", new_project=True)
        template = 'question_id,subject,question,answer_options,correct_answer\nmath_1,Math,What is 2 plus 2?,"{""A"":""3"",""B"":""4""}",B\n'
        if modality != "text":
            suffix = {"image": "png", "audio": "wav", "video": "mp4", "time_series": "csv", "sensor": "csv"}[modality]
            template = ('question_id,subject,question,answer_options,correct_answer,asset_path,invariants\n'
                        f'item_1,My domain,Replace with your question,"{{""A"":""First answer"",""B"":""Second answer""}}",A,asset.{suffix},Describe what the distortion must preserve\n')
        st.download_button("Download CSV template", template, "questions.csv", "text/csv")
        input_method = st.radio("Add questions", ["Upload CSV", "Paste CSV"], horizontal=True)
        if input_method == "Upload CSV":
            uploaded = st.file_uploader("Questions CSV", type=["csv"])
        else:
            pasted = st.text_area("Paste your questions CSV", height=180, key="questions_csv",
                help="Use the same columns as the downloadable template. Your data stays local until you run generation or evaluation.")
            uploaded = io.StringIO(pasted) if pasted.strip() else None
        assets = st.file_uploader("Assets referenced by asset_path (files or ZIP)", accept_multiple_files=True,
            key=f"new_assets_{modality}", help="Paths in the CSV must match uploaded file names or relative paths inside the ZIP.") if modality != "text" else []
        if uploaded is not None:
            try:
                uploaded.seek(0)
                frame = pd.read_csv(uploaded, dtype=str, keep_default_na=False)
                if modality == "text":
                    frame = kernel.validate_input(frame, modality=modality)
                st.dataframe(frame, hide_index=True, use_container_width=True)
                with st.container():
                    name = st.text_input("Project name", "my_benchmark", key="new_project_name")
                    create_provider = st.selectbox("Target provider", ui_providers, format_func=lambda p: PROVIDER_SPECS[p]["label"], key="create_provider")
                    create_url = st.text_input("Target API base URL", "http://localhost:1234/v1") if create_provider == "openai-compatible" else None
                    model = st.text_input("Target model name", key=f"create_model_{create_provider}", help="Use the exact model ID served by your provider or local server. This connection is also the initial generator; you can change it later.")
                    if levels is not None:
                        _request_plan(st, len(frame), levels, variants)
                        st.caption("Wording generation is a separate provider operation and may retry a slot; asset-only transforms run locally.")
                    submitted = st.button("Create project", type="primary", key="create_submit", disabled=levels is None or experiment is None)
                if submitted:
                    with tempfile.TemporaryDirectory(prefix="chameleon-upload-") as directory:
                        staged = stage_uploaded_assets(frame, assets, directory) if modality != "text" else frame
                        created = create_benchmark_project(staged, name, model, projects_dir, levels, variants,
                            create_provider, create_url, modality=modality, experiment=experiment,
                            mu_generation=mu_generation, scoring=new_scoring)
                    st.session_state["pending_project"] = created.config.project_name
                    st.rerun()
            except (ValueError, OSError, zipfile.BadZipFile) as exc:
                st.error(str(exc))

    with settings_tab:
        if project is None:
            st.info("Create or select a project to inspect its saved settings. Set μ and modality above when creating it.")
        else:
            st.subheader("Actual experiment settings")
            st.caption("These values are saved to the project and shared with the CLI. API key values are never stored here.")
            with st.expander("Saved settings as JSON"):
                st.json(settings)
            settings_key = f"settings_{selection}"
            settings_variants = st.number_input("Variants per nonzero μ (N)", min_value=1,
                value=int(settings["variants"]), step=1, key=f"{settings_key}_variants")
            try:
                settings_levels, settings_mu_generation = _mu_controls(st, settings_key, settings)
                if question_count is not None:
                    _request_plan(st, question_count, settings_levels, settings_variants)
                settings_experiment = _experiment_controls(st, settings["modality"], settings_key, settings)
                with st.expander("Saved scoring settings", expanded=True):
                    settings_scoring = _scoring_controls(st, f"{settings_key}_scoring", settings.get("scoring"))
                with st.expander("Generator connection", expanded=True):
                    generator_choices = (["mistral"] if settings["modality"] == "text" else []) + ui_providers
                    generator_settings = _connection_settings(st, "Generator", generator_choices, settings["generator"], f"{settings_key}_generator")
                with st.expander("Target connection", expanded=True):
                    target_settings = _connection_settings(st, "Target", ui_providers, settings["target"], f"{settings_key}_target")
                transport_settings = None
                if settings["modality"] != "text":
                    transport_raw = st.text_area("Model transport settings (JSON)", json.dumps(settings.get("transport", {}), indent=2),
                        key=f"{settings_key}_transport", help="Asset byte limit, numeric table character limit, optional Gemini video FPS, and channel units. Limits are checked before sending; provider limits still apply.")
                    transport_settings = parse_transform_parameters(transport_raw)
                has_variants = (project.distorted_data_dir / "distortions_complete.csv").exists()
                reset = st.checkbox("Archive existing variants and their reviews if the experiment design changes", key=f"{settings_key}_reset") if has_variants else False
                if has_variants:
                    st.caption("Changing μ, variant count, axis, transform, parameters or seed requires new variants. Saved result runs remain available.")
                if st.button("Save experiment settings", type="primary", key="save_settings"):
                    kernel.configure(project, levels=settings_levels, variants=int(settings_variants),
                        **settings_experiment, generator=generator_settings, target=target_settings,
                        transport=transport_settings, reset_variants=reset,
                        mu_generation=settings_mu_generation, scoring=settings_scoring)
                    st.session_state["settings_saved"] = True
                    st.session_state["refresh_connections"] = selection
                    st.rerun()
                if st.session_state.pop("settings_saved", False):
                    st.success("Settings saved. The UI and CLI now use these values.")
            except (ValueError, KeyError, OSError) as exc:
                st.error(str(exc))

    with review_tab:
        if project is None:
            st.info("Create or select a project first.")
        else:
            st.subheader("Preserve the question's meaning")
            st.write("Inspect each variant against the original and choices. Fix ambiguous rewrites, changed facts, lost negations, or hints to the correct answer before approving.")
            variants_path = project.distorted_data_dir / "distortions_complete.csv"
            user_config = project.get_user_config()
            with st.expander("Generate variants", expanded=not variants_path.exists()):
                engine = user_config.get("distortion", {}).get("engine", {})
                asset_only = settings["modality"] != "text" and settings["axis"] == "media"
                if asset_only:
                    st.info("Asset-only distortion runs locally. The question stays unchanged and no generator API call is made.")
                    generator_provider = settings["generator"]["provider"]
                    generator = settings["generator"]["model"]
                    generator_url = settings["generator"].get("base_url")
                    generation_key, generator_env, generation_ok = None, None, True
                else:
                    generator_providers = (["mistral"] if settings["modality"] == "text" else []) + ui_providers
                    saved_generator = engine.get("vendor", "openai")
                    if saved_generator not in generator_providers:
                        saved_generator = "openai"
                    generator_provider = st.selectbox("Generator provider", generator_providers,
                        index=generator_providers.index(saved_generator),
                        format_func=lambda p: "Mistral (batch generator)" if p == "mistral" else PROVIDER_SPECS[p]["label"],
                        key=f"generator_provider_{selection}")
                    initial_model = engine.get("model_name", "") if generator_provider == saved_generator else ""
                    generator = st.text_input("Distortion model", initial_model, key=f"generator_model_{selection}_{generator_provider}")
                    generator_url = st.text_input("Generator API base URL", engine.get("api_base_url") or "http://localhost:1234/v1", key=f"generator_url_{selection}") if generator_provider == "openai-compatible" else None
                    generator_env = "MISTRAL_API_KEY" if generator_provider == "mistral" else PROVIDER_SPECS[generator_provider]["api_key_env"]
                    if generator_provider == saved_generator and generator_url == engine.get("api_base_url"):
                        generator_env = engine.get("api_key_env_var") or generator_env
                    generation_key = st.text_input("Generator API key", type="password", key=f"generator_key_{selection}_{generator_provider}_{generator_url}", help=f"Use {generator_env} or enter a key here." if generator_env else "Leave blank for an unauthenticated local server.")
                    generation_ok = st.checkbox("Send original question text to this generator. Provider charges may apply; review new wording before evaluation.", key=f"generation_consent_{selection}_{generator_provider}_{generator_url}_{generator}")
                if st.button("Generate missing variants", disabled=not generation_ok):
                    try:
                        env_values = dotenv_values(project.project_dir / ".env")
                        key = generation_key or ((os.getenv(generator_env) or env_values.get(generator_env)) if generator_env else None)
                        with st.spinner("Generating variants. Large runs may take several minutes..."):
                            result = kernel.generate_variants(project, model=generator, api_key=key,
                                provider=generator_provider, base_url=generator_url)
                        if result.get("incomplete") or result.get("status") != "complete":
                            st.warning("Some variants are missing. Fill them in below or retry generation.")
                        else:
                            st.success("Variants generated. Review them before evaluation.")
                    except (ValueError, ImportError, NotImplementedError) as exc:
                        st.error(str(exc))
                    except Exception:
                        st.error("Generation did not complete. Check the provider, model, and key, then retry. Existing files are retained.")
            imported = st.file_uploader("Or import a complete variants CSV", type=["csv"], key="variants_upload")
            if imported is not None and st.button("Import variants"):
                try:
                    imported.seek(0)
                    candidate = pd.read_csv(imported, keep_default_na=False, dtype={"question_id": str})
                    kernel.save_variants(project, candidate)
                    st.success("Imported. New or changed variants require review; imported approval labels are not trusted.")
                except (ValueError, OSError) as exc:
                    st.error(str(exc))
            if variants_path.exists():
                try:
                    data = validate_review_bindings(kernel.load_variants(project))
                    if data.empty:
                        raise ValueError("The variants CSV has no data rows.")
                    selected_q = st.selectbox("Review question", data.question_id.drop_duplicates().tolist())
                    mask = data.question_id == selected_q
                    question_rows = data.loc[mask].copy()
                    if "distortion_id" not in question_rows:
                        question_rows = kernel.validate_variants(project, question_rows, question_ids=[selected_q])
                        question_rows.index = data.loc[mask].index
                        data.loc[mask, "distortion_id"] = question_rows.distortion_id.to_numpy()
                    original = question_rows.iloc[0]
                    st.markdown("**Original question**")
                    st.text(original.question_text)
                    st.json(json.loads(original.options_json))
                    st.caption(f"Correct answer: {original.answer}. This key is never passed to the target model.")
                    if settings["modality"] != "text":
                        st.markdown("**Task invariants to preserve**")
                        st.text(str(original.get("invariants", "")))
                    table_columns = [column for column in ("distortion_id", "trial_index", "miu", "question_mu", "media_mu", "axis", "transform", "distorted_question", "semantic_review", "reviewer", "review_reason") if column in question_rows]
                    review_table = question_rows[table_columns].copy()
                    for column in ("miu", "question_mu", "media_mu"):
                        if column in review_table:
                            review_table[column] = review_table[column].map(lambda value: format_mu(value) if str(value).strip() else "")
                    st.dataframe(review_table, hide_index=True, use_container_width=True)
                    row_index = st.selectbox("Variant to inspect", question_rows.index.tolist(),
                        format_func=lambda i: f"μ={format_mu(data.loc[i, 'miu'])} · {data.loc[i, 'distortion_id']}",
                        key=f"variant_{selection}_{selected_q}")
                    row = data.loc[row_index]
                    assets_ready = True
                    if settings["modality"] != "text":
                        left, right = st.columns(2)
                        with left:
                            try:
                                _preview_asset(st, project, row.get("original_asset_path", row.asset_path), settings["modality"], "Original asset")
                            except (ValueError, OSError) as exc:
                                assets_ready = False
                                st.warning(f"Original asset unavailable: {exc} Generate missing variants to repair the draft.")
                        with right:
                            try:
                                _preview_asset(st, project, row.asset_path, settings["modality"], "Presented asset")
                            except (ValueError, OSError) as exc:
                                assets_ready = False
                                st.warning(f"Presented asset unavailable: {exc} Generate missing variants to repair the draft.")
                        with st.expander("Transform and asset provenance"):
                            st.json({column: str(row.get(column, "")) for column in ("asset_path", "asset_sha256", "original_asset_sha256", "question_mu", "media_mu", "axis", "transform", "provenance_json")})
                    baseline = float(row.miu) == 0
                    wording_locked = baseline or (settings["modality"] != "text" and row.get("axis") == "media")
                    edited_wording = st.text_area("Question presented to the model", str(row.distorted_question),
                        disabled=wording_locked, key=f"wording_{selection}_{row.distortion_id}_{variants_path.stat().st_mtime_ns}")
                    changed = edited_wording != row.distorted_question
                    if st.button("Save wording", disabled=wording_locked or not changed):
                        candidate = question_rows.copy()
                        candidate.loc[row_index, "distorted_question"] = edited_wording
                        kernel.save_variants(project, candidate, question_ids=[selected_q],
                                             allow_incomplete=True)
                        st.rerun()
                    if changed:
                        st.info("Save edited wording before approving it. Changing a reviewed variant resets its review.")
                    reviewer = st.text_input("Reviewer name", key=f"reviewer_{selection}")
                    reason = st.text_area("Review reason", key=f"review_reason_{selection}_{selected_q}",
                        help="Explain why the question and asset still support the same answer, or why this variant must be rejected.")
                    approve_column, reject_column = st.columns(2)
                    decision_ready = assets_ready and not baseline and not changed and bool(reviewer.strip()) and bool(reason.strip())
                    with approve_column:
                        approve = st.button("Approve this variant", type="primary", disabled=not decision_ready)
                    with reject_column:
                        reject = st.button("Reject this variant", disabled=not decision_ready)
                    if approve or reject:
                        kernel.review_variants(project, reviewer=reviewer.strip(), reason=reason.strip(), approved=approve,
                            question_ids=[selected_q], distortion_ids=[str(row.distortion_id)])
                        st.rerun()
                    if baseline:
                        st.caption("This exact original is the baseline and requires no distortion review.")
                    review_status = data.get("semantic_review", pd.Series("unreviewed", index=data.index))
                    approved = int((review_status.isin(["approved", "baseline"]) | data.miu.eq(0)).sum())
                    st.progress(approved / len(data), text=f"{approved} / {len(data)} rows approved, including baselines")
                    st.download_button("Download variants for external review", data.to_csv(index=False), "variants.csv", "text/csv")
                except (ValueError, OSError, KeyError) as exc:
                    st.error(str(exc))

    with run_tab:
        if project is None:
            st.info("Select a project, then review its variants.")
        else:
            st.subheader("Connect your target model")
            st.caption("These fields select the connection for this run. Use Settings to change the saved target connection.")
            target_config = project.get_user_config().get("target_model", {})
            saved_url = target_config.get("base_url")
            saved_provider = target_config.get("provider", target_config.get("vendor", "openai"))
            if saved_url:
                saved_provider = "openai-compatible"
            if saved_provider not in ui_providers:
                saved_provider = "openai"
            provider = st.selectbox("Provider", ui_providers, index=ui_providers.index(saved_provider),
                                    format_func=lambda p: PROVIDER_SPECS[p]["label"], key=f"provider_{selection}")
            base_url = st.text_input("API base URL", saved_url or "http://localhost:1234/v1", key=f"target_url_{selection}") if provider == "openai-compatible" else None
            if provider == "openai-compatible":
                st.caption("LM Studio, llama.cpp, vLLM, or another compatible server. In Docker, use host.docker.internal instead of localhost for a server on the host.")
            target = st.text_input("Model ID", target_config.get("name", project.config.model_name) if provider == saved_provider else "", key=f"target_model_{selection}_{provider}")
            env_name = PROVIDER_SPECS[provider]["api_key_env"]
            if provider == saved_provider and base_url == saved_url:
                env_name = target_config.get("api_key_env") or env_name
            key_help = f"Leave blank to use {env_name}." if env_name else "Leave blank for a local server with no authentication. No ambient cloud key is forwarded."
            target_key = st.text_input("Target API key", type="password", help=key_help, key=f"target_key_{selection}_{provider}_{base_url}")
            project_env = dotenv_values(project.project_dir / ".env")
            selected_key = target_key or ((os.getenv(env_name) or project_env.get(env_name)) if env_name else None)
            compatible = True
            sample = None
            if settings["modality"] != "text":
                from chameleon.models.multimodal import provider_capabilities
                capability = provider_capabilities(provider)[settings["modality"]]
                compatible = capability["supported"]
                (st.info if compatible else st.warning)(capability["note"])
                try:
                    source = pd.read_csv(project.original_data_dir / "questions.csv", dtype=str, keep_default_na=False).iloc[0]
                    sample = {"question": source.question, "choices": json.loads(source.answer_options),
                              "assets": [{"path": str(resolve_project_asset(project, source.asset_path)), "sha256": source.asset_sha256}]}
                except (ValueError, OSError, KeyError, IndexError, AttributeError) as exc:
                    st.error("The original asset cannot be loaded: " + str(exc))
                    compatible = False
                st.caption("Test connection sends the first question and its original asset to the selected model. It verifies the actual modality transport; the answer key is excluded.")
            else:
                st.caption("Test connection sends one small request to the selected model. Hosted provider charges may apply.")
            if st.button("Test model connection", key="test_connection", disabled=not target.strip() or not compatible):
                try:
                    with st.spinner("Contacting your model..."):
                        check_model_connection(target, provider, base_url, selected_key, modality=settings["modality"], sample=sample,
                                               transport=settings.get("transport"))
                    st.success("Connection verified: the selected model returned a text response.")
                except (ValueError, ImportError) as exc:
                    st.error(str(exc))
                except Exception:
                    st.error("Connection failed. Check the model ID, API key, endpoint, and whether the server is running. No benchmark was started.")
            approved_data = None
            try:
                path = project.distorted_data_dir / "distortions_complete.csv"
                if not path.is_file():
                    raise ValueError("Generate or import variants in Distortion & review, then approve their meaning before running.")
                approved_data = validate_review_bindings(validate_reviewed_variants(project, kernel.load_variants(project)), strict=True)
                if "semantic_review" not in approved_data or not approved_data.semantic_review.isin(["approved", "baseline"]).all():
                    raise ValueError("Approve every variant in Distortion & review before running this benchmark.")
                st.info(f"Ready: {len(approved_data)} requests to {base_url or PROVIDER_SPECS[provider]['label']}")
            except (ValueError, OSError) as exc:
                st.warning(str(exc))
                approved_data = None
            run_ok = st.checkbox("Send the reviewed questions, answer choices, and any assets to this endpoint. Provider charges may apply.", key=f"evaluation_consent_{selection}_{provider}_{base_url}_{target}")
            if st.button("Run benchmark", type="primary", disabled=not run_ok or approved_data is None or not compatible):
                try:
                    bar = st.progress(0.0)
                    with st.spinner("Evaluating each original and rewritten question..."):
                        outputs = kernel.evaluate(project, data=approved_data, model=target, provider=provider,
                            base_url=base_url, api_key=selected_key,
                            progress_callback=lambda done, total: bar.progress(done / total))
                    saved_summary = json.loads(Path(outputs["score"]).read_text(encoding="utf-8"))
                    if saved_summary.get("chameleon_score") is None:
                        st.warning("Run saved with incomplete or rejected data. The score is withheld; Results lists the failures.")
                    else:
                        st.success("Run saved. Open Results for the score, coverage, and failures.")
                except (ValueError, ImportError, NotImplementedError) as exc:
                    st.error(str(exc))
                except Exception:
                    st.error("The run could not finish. Check the endpoint/model configuration and review input validation. No score is claimed for a failed run.")

    with report_tab:
        if project is None:
            st.info("Select a project to explore its results.")
        else:
            reports = sorted(project.results_dir.rglob("REPORT.md"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
            if not reports:
                st.info("Run a benchmark to see results here.")
                legacy = project.results_dir / "analysis" / "EXECUTIVE_REPORT.md"
                if legacy.is_file():
                    st.markdown(legacy.read_text(encoding="utf-8"))
            else:
                chosen = st.selectbox("Saved run", reports, format_func=lambda p: str(p.parent.relative_to(project.results_dir)))
                st.download_button("Download complete run", report_archive(chosen.parent), f"{project.config.project_name}_{chosen.parent.name}.zip", "application/zip")
                score = chosen.parent / "score.json"
                if score.is_file():
                    summary = json.loads(score.read_text(encoding="utf-8"))
                    metric_columns = st.columns(4)
                    headline = summary.get("chameleon_score")
                    baseline = summary.get("baseline_accuracy")
                    coverage = summary.get("coverage", {})
                    review = summary.get("semantic_review", {})
                    metric_columns[0].metric("Chameleon Score", "Withheld" if headline is None else f"{headline:.1f} / 100")
                    metric_columns[1].metric("Baseline accuracy", "Unavailable" if baseline is None else f"{baseline:.1%}")
                    metric_columns[2].metric("Response coverage", f"{coverage.get('completed', 0)} / {coverage.get('expected', 0)}")
                    metric_columns[3].metric("Reviewed variants", f"{review.get('approved', 0)} / {review.get('expected', 0)}")
                    interval = summary.get("confidence_interval_95")
                    if interval:
                        st.caption(f"95% question-bootstrap interval: {interval[0]:.1f}–{interval[1]:.1f}. Conditional on this dataset and these variants.")
                    for warning in summary.get("warnings", []):
                        st.warning(warning)
                    if summary.get("experimental_design"):
                        st.subheader("Experiment conditions")
                        st.json(summary["experimental_design"], expanded=False)
                    if summary.get("accuracy_by_condition"):
                        st.dataframe(pd.DataFrame(summary["accuracy_by_condition"]), hide_index=True, use_container_width=True)
                    if summary.get("accuracy_by_miu"):
                        st.subheader("Accuracy and score contribution at each μ")
                        reported_scoring = summary.get("scoring", {})
                        st.caption(f"Saved method: {reported_scoring.get('aggregation', 'legacy mean')} · μ weighting: {reported_scoring.get('weighting', 'legacy severity')} · answer matching: {reported_scoring.get('answer_policy', 'legacy strict')}.")
                        st.latex(r"\mathrm{Chameleon\ Score}=100\,\frac{\sum_{\mu}w_{\mu}A_{\mu}}{\sum_{\mu}w_{\mu}}")
                        st.caption("Aμ is the saved aggregation at that μ. The baseline uses one answer per question. Each weighted contribution is in score points; their sum is the reported score.")
                        by_mu = pd.DataFrame(summary["accuracy_by_miu"])
                        columns = [column for column in (
                            "miu", "trial_count", "N", "question_count", "expected", "completed", "correct", "incorrect",
                            "invalid_answers", "request_errors", "mean_accuracy", "median_accuracy", "question_median_accuracy",
                            "accuracy", "weight", "weighted_contribution", "format_compliant", "format_completed",
                            "format_fraction", "correct_noncompliant",
                        ) if column in by_mu]
                        display_mu = by_mu[columns].copy()
                        display_mu["miu"] = display_mu.miu.map(format_mu)
                        st.dataframe(display_mu, hide_index=True, use_container_width=True)
                        if "accuracy" in by_mu and by_mu.accuracy.notna().any():
                            st.caption("Accuracy by μ uses the saved scoring aggregation, including the selected median or mean.")
                            st.line_chart(by_mu.set_index("miu")["accuracy"])
                        trials = [{"miu": format_mu(level["miu"]), **trial}
                                  for level in summary["accuracy_by_miu"] for trial in level.get("trials", [])]
                        if trials:
                            with st.expander("Individual trial accuracies"):
                                st.dataframe(pd.DataFrame(trials), hide_index=True, use_container_width=True)
                    answer_format = summary.get("answer_format", {})
                    if answer_format:
                        def count_label(value):
                            return "unavailable" if value is None else f"{value:,}"
                        st.caption(f"Response-format adherence: {count_label(answer_format.get('compliant'))} / {count_label(answer_format.get('completed'))} completed responses. "
                                   f"Correct answers outside the requested format: {count_label(answer_format.get('scored_correct_noncompliant'))}.")
                    with st.expander("Score details and provenance"):
                        st.json(summary)
                with st.expander("Complete explanation and report", expanded=True):
                    st.markdown(chosen.read_text(encoding="utf-8"))
                results_file = chosen.parent / "results.csv"
                if results_file.is_file():
                    results = pd.read_csv(results_file, keep_default_na=False)
                    with st.expander("Every answer and failure"):
                        st.dataframe(results, hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
