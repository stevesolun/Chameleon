"""Local browser workspace for creating, reviewing, and running text benchmarks."""

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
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


def create_benchmark_project(data, name, model, projects_dir, levels, variants):
    """Create a validated text project without any credential or API operation."""
    from chameleon.core.datasets import normalize_original_data
    from chameleon.core.project import Project
    from chameleon.core.schemas import BackendType, Modality

    data = normalize_original_data(data)
    if data.correct_answer.str.contains(",", regex=False).any():
        raise ValueError("The direct benchmark requires exactly one correct answer per question.")
    if 0.0 not in levels or len(levels) < 2:
        raise ValueError("Include the original baseline (μ=0) and at least one distorted level.")
    if not model.strip():
        raise ValueError("Enter the target model name.")
    project = Project.create(name, Modality.TEXT, model.strip(), BackendType.OPENAI,
                             base_dir=projects_dir, distortion_levels=levels,
                             distortions_per_question=variants)
    try:
        data.to_csv(project.original_data_dir / "questions.csv", index=False)
        project.create_user_config({
            "project": {"name": name, "modality": "text"},
            "target_model": {"vendor": "openai", "name": model.strip(), "mode": "direct"},
            "distortion": {"miu_values": levels, "distortions_per_question": variants,
                           "engine": {"vendor": "mistral", "model_name": "mistral-small-latest"}},
        })
    except Exception:
        shutil.rmtree(project.project_dir)
        raise
    return project


def validate_reviewed_variants(project, data, question_ids=None):
    """Anchor imported/edited variants to the original question and answer key."""
    from chameleon.core.datasets import load_original_files
    from chameleon.evaluation.direct import validate_benchmark_data

    data = validate_benchmark_data(data)
    originals = load_original_files(sorted(project.original_data_dir.glob("*.csv")))
    originals = originals.set_index("question_id")
    if question_ids is not None:
        originals = originals.loc[question_ids]
    if set(data.question_id) != set(originals.index):
        raise ValueError("Variants must contain every original question, with the same question IDs.")
    for qid, rows in data.groupby("question_id", sort=False):
        original = originals.loc[qid]
        if (rows.question_text != original.question).any():
            raise ValueError(f"{qid}: the original question was changed. Edit only distorted_question.")
        if (rows.answer != original.correct_answer).any():
            raise ValueError(f"{qid}: the correct answer must remain unchanged.")
        data.loc[data.question_id == qid, "subject"] = original.subject
        expected = json.loads(original.answer_options)
        for options in rows.options_json:
            if (json.loads(options) if isinstance(options, str) else options) != expected:
                raise ValueError(f"{qid}: answer choices must remain unchanged.")
    expected_levels = set(project.config.distortion_config.miu_values)
    if set(data.miu) != expected_levels:
        raise ValueError("The variant μ levels must match the project's configured grid.")
    return data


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

    from chameleon.core.project import Project, list_projects

    parser = argparse.ArgumentParser()
    parser.add_argument("--projects-dir", default="Projects")
    args, _ = parser.parse_known_args()
    projects_dir = Path(args.projects_dir).expanduser().resolve()
    st.set_page_config(page_title="Chameleon | Robustness benchmark", page_icon="🦎", layout="wide")
    st.title("🦎 Chameleon")
    st.markdown("**Same meaning. Different wording. How well does your model hold up?**")
    st.caption("Text benchmark • One correct answer • Fixed answer choices • μ = 0 to 1")
    with st.sidebar:
        st.header("Your workspace")
        st.caption(str(projects_dir))
        projects = [p["name"] for p in list_projects(projects_dir) if not p.get("error")]
        selection = st.selectbox("Project", ["Create a new project", *projects])
        st.divider()
        st.markdown("1. Add your questions\n2. Generate and review variants\n3. Connect a model\n4. Explore failures")
        st.caption("Images, audio, video, and sensor modules are planned. This release evaluates text.")
    create_tab, review_tab, run_tab, report_tab = st.tabs([
        "1 · Questions", "2 · Distortion & review", "3 · Evaluate", "4 · Results"
    ])
    project = Project.load(projects_dir / selection) if selection in projects else None

    with create_tab:
        st.subheader("Start with a small experiment")
        st.write("Upload multiple-choice questions. The question wording will change; the choices and correct answer stay fixed.")
        template = 'question_id,subject,question,answer_options,correct_answer\nmath_1,Math,What is 2 plus 2?,"{""A"":""3"",""B"":""4""}",B\n'
        st.download_button("Download CSV template", template, "questions.csv", "text/csv")
        uploaded = st.file_uploader("Questions CSV", type=["csv"])
        if uploaded is not None:
            try:
                from chameleon.core.datasets import normalize_original_data
                frame = normalize_original_data(pd.read_csv(uploaded, dtype=str, keep_default_na=False))
                st.dataframe(frame, hide_index=True, use_container_width=True)
                with st.container():
                    name = st.text_input("Project name", "my_benchmark")
                    model = st.text_input("Target model name", help="Use the exact model ID served by your provider or local server.")
                    preset = st.radio("Distortion grid", ["Quick: 0, 0.3, 0.6, 1", "Full: 0 to 1 in steps of 0.1"])
                    variants = st.number_input("Variants per question per nonzero μ", min_value=1, max_value=100, value=1)
                    levels = [0.0, 0.3, 0.6, 1.0] if preset.startswith("Quick") else [i / 10 for i in range(11)]
                    total = len(frame) * (1 + (len(levels) - 1) * variants)
                    st.caption(f"{len(frame)} questions → {total} target-model requests. Generation is a separate provider operation.")
                    submitted = st.button("Create project", type="primary", key="create_submit")
                if submitted:
                    created = create_benchmark_project(frame, name, model, projects_dir, levels, variants)
                    st.success(f"Created {created.config.project_name}. Select it in the sidebar to continue.")
                    st.rerun()
            except (ValueError, OSError) as exc:
                st.error(str(exc))
        with st.expander("Try without API keys"):
            demo_name = st.text_input("Demo project name", "demo")
            if st.button("Create synthetic demo report"):
                try:
                    from chameleon.demo import run_demo
                    with st.spinner("Building an explicitly synthetic example..."):
                        report = run_demo(demo_name, projects_dir)
                    st.success(f"Demo ready: {report}")
                    st.markdown(Path(report).read_text(encoding="utf-8"))
                except (ValueError, OSError, ImportError) as exc:
                    st.error(str(exc))

    with review_tab:
        if project is None:
            st.info("Create or select a project first.")
        else:
            st.subheader("Preserve the question's meaning")
            st.write("Inspect each variant against the original and choices. Fix ambiguous rewrites, changed facts, lost negations, or hints to the correct answer before approving.")
            variants_path = project.distorted_data_dir / "distortions_complete.csv"
            user_config = project.get_user_config()
            with st.expander("Generate variants with Mistral"):
                generator = st.text_input("Distortion model", user_config.get("distortion", {}).get("engine", {}).get("model_name", "mistral-small-latest"))
                generation_key = st.text_input("Mistral API key", type="password", help="Held in this browser session; never written to project files.")
                generation_ok = st.checkbox("Send question text to Mistral and reset review approvals. Provider charges may apply.")
                if st.button("Generate missing variants", disabled=not generation_ok):
                    try:
                        from chameleon.distortion.runner import DistortionConfig, DistortionRunner
                        key = generation_key or os.getenv("MISTRAL_API_KEY", "")
                        if not key:
                            raise ValueError("Enter a Mistral API key or set MISTRAL_API_KEY before starting the UI.")
                        if variants_path.exists():
                            existing = pd.read_csv(variants_path, keep_default_na=False, dtype={"question_id": str})
                            existing["semantic_review"] = "unreviewed"
                            existing.loc[existing.miu == 0, "semantic_review"] = "baseline"
                            existing.to_csv(variants_path, index=False)
                        project.update_user_config({"distortion": {"engine": {"vendor": "mistral", "model_name": generator}}})
                        project.config.distortion_config.engine.model_name = generator
                        project._save_config()
                        config = DistortionConfig(project.project_dir,
                            project.config.distortion_config.miu_values,
                            project.config.distortion_config.distortions_per_question,
                            generator, key, max_retries_per_question=3)
                        with st.spinner("Generating variants. Large runs may take several minutes..."):
                            result = DistortionRunner(config).run(display_progress=False)
                        if result.get("incomplete"):
                            st.warning("Some variants are missing. Fill them in below or retry generation.")
                        else:
                            st.success("Variants generated. Review them before evaluation.")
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
            destination = st.radio("Endpoint", ["OpenAI", "Custom / local OpenAI-compatible server"], index=1 if saved_url else 0)
            base_url = st.text_input("API base URL", saved_url or "http://localhost:8000/v1") if destination.startswith("Custom") else None
            target = st.text_input("Model ID", project.config.model_name)
            target_key = st.text_input("Target API key", type="password", help="Leave blank for local servers that do not need a key. A custom endpoint never receives your ambient OpenAI key.")
            approved_data = None
            try:
                path = project.distorted_data_dir / "distortions_complete.csv"
                approved_data = validate_reviewed_variants(project, pd.read_csv(path, keep_default_na=False, dtype={"question_id": str}))
                if "semantic_review" not in approved_data or not approved_data.semantic_review.isin(["approved", "baseline"]).all():
                    raise ValueError("Approve every variant in Distortion & review before running this benchmark.")
                st.info(f"Ready: {len(approved_data)} requests to {base_url or 'https://api.openai.com/v1'}")
            except (ValueError, OSError) as exc:
                st.warning(str(exc))
                approved_data = None
            run_ok = st.checkbox("Send the reviewed questions and answer choices to this endpoint. Provider charges may apply.")
            if st.button("Run benchmark", type="primary", disabled=not run_ok or approved_data is None):
                try:
                    from chameleon.benchmark import write_benchmark_report
                    from chameleon.evaluation.direct import evaluate_dataframe
                    bar = st.progress(0.0)
                    with st.spinner("Evaluating each original and rewritten question..."):
                        results = evaluate_dataframe(approved_data, target, base_url=base_url,
                            api_key=target_key or (os.getenv("OPENAI_API_KEY") if base_url is None else None),
                            progress_callback=lambda done, total: bar.progress(done / total))
                        run_dir = project.results_dir / "direct" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                        write_benchmark_report(results, run_dir)
                    st.success("Run saved. Open Results for the score, coverage, and failures.")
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
                st.markdown(chosen.read_text(encoding="utf-8"))
                score = chosen.parent / "score.json"
                if score.is_file():
                    with st.expander("Score details and provenance"):
                        st.json(json.loads(score.read_text(encoding="utf-8")))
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
