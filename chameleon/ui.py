"""Local browser workspace for creating, reviewing, and running text benchmarks."""

import argparse
import io
import json
import os
import subprocess
import sys
import zipfile
from importlib.util import find_spec
from pathlib import Path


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


def create_benchmark_project(data, name, model, projects_dir, levels, variants, provider="openai", base_url=None):
    """Compatibility helper; lifecycle behavior lives in the shared kernel."""
    from chameleon.kernel import BenchmarkKernel
    from chameleon.models.providers import PROVIDER_SPECS
    kernel = BenchmarkKernel(projects_dir)
    project = kernel.create_project(
        data, name, model, levels, variants, provider=provider, base_url=base_url,
    )
    target = project.get_user_config()["target_model"]
    provider = target["provider"]
    endpoint = target.get("base_url")
    key_env = PROVIDER_SPECS[provider]["api_key_env"]
    project.update_user_config({"distortion": {"engine": {
        "vendor": provider, "provider": provider, "model_name": target["name"],
        "api_base_url": endpoint, "base_url": endpoint,
        "api_key_env_var": key_env, "api_key_env": key_env,
    }}})
    return kernel.load_project(name)


def check_model_connection(model, provider, base_url=None, api_key=None):
    """Send one explicit diagnostic request through the real selected adapter."""
    from chameleon.models.providers import create_target_adapter
    with create_target_adapter(model, provider=provider, base_url=base_url, api_key=api_key) as adapter:
        response = adapter.complete([{"role": "user", "content": "Reply with the word OK."}])
    if not response.strip():
        raise ValueError("The model returned no text. Check that this model supports text chat completions.")
    return True


def validate_reviewed_variants(project, data, question_ids=None):
    """Use the text module's shared source/answer/grid invariants."""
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


def main():
    import pandas as pd
    import streamlit as st

    from chameleon.core.project import list_projects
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
    st.markdown("**Same meaning. Different wording. How well does your model hold up?**")
    st.caption("Text benchmark • One correct answer • Fixed answer choices • μ = 0 to 1")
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
        st.caption("Images, audio, video, time-series, and sensor modules are planned. This release evaluates text.")
    create_tab, review_tab, run_tab, report_tab = st.tabs([
        "1 · Questions", "2 · Distortion & review", "3 · Evaluate", "4 · Results"
    ])
    project = kernel.load_project(selection) if selection in projects else None

    with create_tab:
        st.subheader("Create your benchmark")
        st.write("Add your multiple-choice questions and connect your model. Chameleon changes the wording while keeping the choices and correct answer fixed.")
        if project is not None:
            st.success(f"{project.config.project_name} is selected. Continue in Distortion & review to generate variants, or create another project below.")
        template = 'question_id,subject,question,answer_options,correct_answer\nmath_1,Math,What is 2 plus 2?,"{""A"":""3"",""B"":""4""}",B\n'
        st.download_button("Download CSV template", template, "questions.csv", "text/csv")
        input_method = st.radio("Add questions", ["Upload CSV", "Paste CSV"], horizontal=True)
        if input_method == "Upload CSV":
            uploaded = st.file_uploader("Questions CSV", type=["csv"])
        else:
            pasted = st.text_area("Paste your questions CSV", height=180, key="questions_csv",
                help="Use the same columns as the downloadable template. Your data stays local until you run generation or evaluation.")
            uploaded = io.StringIO(pasted) if pasted.strip() else None
        if uploaded is not None:
            try:
                frame = kernel.validate_input(pd.read_csv(uploaded, dtype=str, keep_default_na=False))
                st.dataframe(frame, hide_index=True, use_container_width=True)
                with st.container():
                    name = st.text_input("Project name", "my_benchmark", key="new_project_name")
                    create_provider = st.selectbox("Target provider", ui_providers, format_func=lambda p: PROVIDER_SPECS[p]["label"], key="create_provider")
                    create_url = st.text_input("Target API base URL", "http://localhost:1234/v1") if create_provider == "openai-compatible" else None
                    model = st.text_input("Target model name", key=f"create_model_{create_provider}", help="Use the exact model ID served by your provider or local server. This connection is also the initial generator; you can change it later.")
                    preset = st.radio("Distortion grid", ["Quick: 0, 0.3, 0.6, 1", "Full: 0 to 1 in steps of 0.1"])
                    variants = st.number_input("Variants per question per nonzero μ", min_value=1, max_value=100, value=1)
                    levels = [0.0, 0.3, 0.6, 1.0] if preset.startswith("Quick") else [i / 10 for i in range(11)]
                    total = len(frame) * (1 + (len(levels) - 1) * variants)
                    st.caption(f"{len(frame)} questions → {total} target-model requests. Generation is a separate provider operation.")
                    submitted = st.button("Create project", type="primary", key="create_submit")
                if submitted:
                    created = create_benchmark_project(frame, name, model, projects_dir, levels, variants, create_provider, create_url)
                    st.session_state["pending_project"] = created.config.project_name
                    st.rerun()
            except (ValueError, OSError) as exc:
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
                generator_providers = ["mistral", *ui_providers]
                saved_generator = engine.get("vendor", "mistral")
                if saved_generator not in generator_providers:
                    saved_generator = "mistral"
                generator_provider = st.selectbox("Generator provider", generator_providers,
                    index=generator_providers.index(saved_generator),
                    format_func=lambda p: "Mistral (batch generator)" if p == "mistral" else PROVIDER_SPECS[p]["label"],
                    key=f"generator_provider_{selection}")
                initial_model = engine.get("model_name", "mistral-small-latest") if generator_provider == saved_generator else ""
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
                    candidate = pd.read_csv(imported, keep_default_na=False, dtype={"question_id": str})
                    candidate["semantic_review"] = "unreviewed"
                    candidate = validate_reviewed_variants(project, candidate)
                    candidate.loc[candidate.miu == 0, "semantic_review"] = "approved"
                    candidate.to_csv(variants_path, index=False)
                    st.success("Imported. Review approval is reset for imported variants.")
                except (ValueError, OSError) as exc:
                    st.error(str(exc))
            if variants_path.exists():
                try:
                    data = pd.read_csv(variants_path, keep_default_na=False, dtype={"question_id": str})
                    if data.empty:
                        raise ValueError("The variants CSV has no data rows.")
                    needed = {"question_id", "question_text", "options_json", "answer", "distorted_question", "miu"}
                    if not needed <= set(data):
                        raise ValueError("Variants CSV is missing required columns: " + ", ".join(sorted(needed - set(data))))
                    if "semantic_review" not in data:
                        data["semantic_review"] = "unreviewed"
                    data.loc[data.miu == 0, "semantic_review"] = "approved"
                    data["approved"] = data.semantic_review.isin(["approved", "baseline"])
                    if "review_notice" in st.session_state:
                        st.info(st.session_state.pop("review_notice"))
                    selected_q = st.selectbox("Review question", data.question_id.drop_duplicates().tolist())
                    mask = data.question_id == selected_q
                    original = data.loc[mask].iloc[0]
                    st.markdown("**Original question**")
                    st.text(original.question_text)
                    st.json(json.loads(original.options_json))
                    st.caption(f"Correct answer: {original.answer}. This key is never passed to the target model.")
                    editable = data.loc[mask, ["miu", "distorted_question", "approved"]].copy()
                    edited = st.data_editor(editable, disabled=["miu"], hide_index=True,
                        column_config={"approved": st.column_config.CheckboxColumn("Meaning and answer preserved"),
                                       "distorted_question": st.column_config.TextColumn("Question presented to model", width="large")},
                        use_container_width=True, key=f"review_{selection}_{selected_q}_{variants_path.stat().st_mtime_ns}")
                    if st.button("Save this review", type="primary"):
                        candidate = data.drop(columns="approved").copy()
                        candidate.loc[mask, "distorted_question"] = edited.distorted_question.to_numpy()
                        candidate.loc[mask, "semantic_review"] = ["approved" if x else "unreviewed" for x in edited.approved]
                        changed_approved = (
                            data.loc[mask, "distorted_question"].to_numpy() != edited.distorted_question.to_numpy()
                        ) & data.loc[mask, "semantic_review"].eq("approved").to_numpy()
                        if changed_approved.any():
                            changed_indices = candidate.loc[mask].index[changed_approved]
                            candidate.loc[changed_indices, "semantic_review"] = "unreviewed"
                            st.session_state["review_notice"] = "Edited wording was saved as unreviewed. Check it again and approve the new wording."
                        selected = validate_reviewed_variants(project, candidate.loc[mask], question_ids=[selected_q])
                        for column in selected.columns:
                            candidate.loc[mask, column] = selected[column].to_numpy()
                        candidate.to_csv(variants_path, index=False)
                        st.success("Review saved.")
                        st.rerun()
                    approved = int(data.approved.sum())
                    st.progress(approved / len(data), text=f"{approved} / {len(data)} rows approved, including baselines")
                    st.download_button("Download variants for external review", data.drop(columns="approved").to_csv(index=False), "variants.csv", "text/csv")
                except (ValueError, OSError, KeyError) as exc:
                    st.error(str(exc))

    with run_tab:
        if project is None:
            st.info("Select a project, then review its variants.")
        else:
            st.subheader("Connect your target model")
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
            st.caption("Test connection sends one small request to the selected model. Hosted provider charges may apply.")
            if st.button("Test model connection", key="test_connection", disabled=not target.strip()):
                try:
                    with st.spinner("Contacting your model..."):
                        check_model_connection(target, provider, base_url, selected_key)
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
                approved_data = validate_reviewed_variants(project, pd.read_csv(path, keep_default_na=False, dtype={"question_id": str}))
                if "semantic_review" not in approved_data or not approved_data.semantic_review.isin(["approved", "baseline"]).all():
                    raise ValueError("Approve every variant in Distortion & review before running this benchmark.")
                st.info(f"Ready: {len(approved_data)} requests to {base_url or PROVIDER_SPECS[provider]['label']}")
            except (ValueError, OSError) as exc:
                st.warning(str(exc))
                approved_data = None
            run_ok = st.checkbox("Send the reviewed questions and answer choices to this endpoint. Provider charges may apply.", key=f"evaluation_consent_{selection}_{provider}_{base_url}_{target}")
            if st.button("Run benchmark", type="primary", disabled=not run_ok or approved_data is None):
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
                    with st.expander("Score details and provenance"):
                        st.json(summary)
                with st.expander("Complete explanation and report", expanded=True):
                    st.markdown(chosen.read_text(encoding="utf-8"))
                results_file = chosen.parent / "results.csv"
                if results_file.is_file():
                    results = pd.read_csv(results_file, keep_default_na=False)
                    if "is_correct" in results and "miu" in results:
                        valid = results[results.is_correct.astype(str).str.lower().isin(["true", "false", "1", "0"])]
                        if not valid.empty:
                            correct = valid.is_correct.astype(str).str.lower().isin(["true", "1"])
                            chart = valid.assign(accuracy=correct).groupby(["question_id", "miu"]).accuracy.mean().groupby("miu").mean()
                            st.caption("Question-balanced accuracy among completed responses at each μ level.")
                            st.line_chart(chart)
                    with st.expander("Every answer and failure"):
                        st.dataframe(results, hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
