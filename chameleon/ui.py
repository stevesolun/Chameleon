"""Local browser workspace backed by the same benchmark kernel as the CLI."""

import argparse
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from importlib.util import find_spec
from pathlib import Path, PurePosixPath


# A truncated file can also contain valid JSON with the wrong value types.
# Streamlit renders hidden tabs, so isolate each damaged run from the workspace.
_RUN_READ_ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError, RecursionError)
# Media validation can invoke FFprobe, including when a CLI-created project is
# reopened on a machine without FFmpeg. Keep the other tabs usable in that case.
_MEDIA_ERRORS = (ValueError, OSError, ImportError, subprocess.TimeoutExpired)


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
                             modality="text", experiment=None, mu_generation=None, scoring=None, generator=None):
    """Compatibility helper; lifecycle behavior lives in the shared kernel."""
    from chameleon.kernel import BenchmarkKernel
    kernel = BenchmarkKernel(projects_dir)
    existed = (kernel.projects_dir / name).exists()
    if generator is not None:
        from chameleon.core.experiment import normalize_connection
        generator = normalize_connection(generator, generator=True)
    created = kernel.create_project(
        data, name, model, levels, variants, provider=provider, base_url=base_url,
        modality=modality, experiment=experiment,
        mu_generation=mu_generation, scoring=scoring,
    )
    try:
        if generator is not None:
            kernel.configure(created, generator=generator)
        return kernel.load_project(name)
    except Exception:
        # Only this freshly reserved project can be rolled back. Never remove
        # a pre-existing project if a settings write or reload fails.
        if not existed and created.project_dir.parent.resolve() == kernel.projects_dir.resolve() and not created.project_dir.is_symlink():
            import shutil
            shutil.rmtree(created.project_dir)
        raise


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


def _run_file(directory, name):
    """Only offer regular files belonging to this run, including nested reports."""
    path = directory / name
    parents = list(path.parents)[:len(Path(name).parts)]
    if any(parent.is_symlink() for parent in parents) or path.is_symlink() or not path.is_file():
        return None
    try:
        return path if path.stat().st_nlink == 1 else None
    except FileNotFoundError:
        return None


def report_archive(directory, *, pdf=None):
    """Make a download of one run's public result files, never project credentials."""
    directory = Path(directory)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name in ("REPORT.md", "score.json", "results.csv", "run_metadata.json", "failures.csv",
                     "run.json", "inputs.csv", "events.jsonl", "estimate.json",
                     "generation_run.json", "generation_events.jsonl", "generation_estimate.json",
                     "connection_checks.json", "final_report/REPORT.md", "final_report/score.json"):
            path = _run_file(directory, name)
            if path is not None:
                bundle.writestr(name, path.read_bytes())
        # Only include bytes prepared for this revision. A PDF left on disk by
        # an earlier, interrupted evaluation can describe an obsolete score.
        if pdf is not None:
            bundle.writestr("final_report/REPORT.pdf", pdf)
    return archive.getvalue()


def saved_report_paths(directory):
    """Select each run root once, keeping its sibling data and evidence files."""
    return sorted((path for path in Path(directory).rglob("REPORT.md")
                   if path.parent.name != "final_report" and _run_file(path.parent, path.name) is not None),
                  key=lambda path: path.stat().st_mtime_ns, reverse=True)


def _answer_filters(results):
    """Build row filters without interpreting identifiers or raw replies as numbers."""
    import pandas as pd
    from chameleon.models.usage import OUTPUT_LIMIT_REASONS

    correct = pd.to_numeric(results["is_correct"], errors="coerce")
    baseline = results["miu"].map(float).eq(0)
    question = results["question_id"]
    if question[baseline].duplicated().any():
        raise ValueError("Duplicate baseline")
    before = question.map(pd.Series(correct[baseline].values, index=question[baseline]))
    filters = {
        "All responses": pd.Series(True, index=results.index),
        "Correct to wrong": ~baseline & before.eq(1) & correct.eq(0),
        "Wrong to correct": ~baseline & before.eq(0) & correct.eq(1),
        "Invalid answers": results.evaluation_status.eq("invalid_answer"),
        "Unanswered": correct.isna(),
    }
    if "finish_reason" in results and results.finish_reason.ne("").any():
        filters["Output cutoffs"] = results.finish_reason.isin(OUTPUT_LIMIT_REASONS)
    return filters


def _show_run_answers(st, directory):
    """Isolate missing or unreadable CSV evidence from the rest of the report."""
    import pandas as pd

    try:
        path = _run_file(directory, "results.csv")
        if path is None:
            candidate = directory / "results.csv"
            if candidate.is_symlink() or candidate.exists():
                st.warning("The answer table requires a regular, unlinked results.csv in this run.")
            return
        results = pd.read_csv(path, keep_default_na=False, dtype={key: str for key in (
            "question_id", "distortion_id", "question_type", "answer", "correct_answer", "expected_answer",
            "raw_model_answer", "target_model_answer", "model_answer", "options_json", "question_text",
            "distorted_question", "miu", "mu", "finish_reason",
        )})
        if not {"question_id", "is_correct"}.issubset(results.columns):
            raise ValueError
        filters = _answer_filters(results) if {"miu", "evaluation_status"}.issubset(results) else {}
    except _RUN_READ_ERRORS:
        st.warning("The answer table could not be read. Check the format of this run's results.csv.")
        return
    with st.expander("Every answer and failure", expanded=True):
        if filters:
            selected = st.selectbox("Filter responses", list(filters), key=f"answer_filter_{directory.name}")
            rows = results.loc[filters[selected]]
            st.caption(f"Showing {len(rows):,} of {len(results):,} planned responses. Downloads include the entire run.")
            first = [key for key in ("question_id", "miu", "trial_index", "is_correct", "evaluation_status",
                                      "finish_reason", "raw_model_answer", "expected_answer", "question_text",
                                      "distorted_question") if key in rows]
            results = rows[first + [key for key in rows if key not in first]]
        st.dataframe(results, hide_index=True, use_container_width=True)


def _verify_saved_run(st, directory):
    """Verify only on demand. A subsequent page render can represent a resumed run."""
    if not st.button("Verify saved run", key=f"verify_run_{directory.parent.name}_{directory.name}",
                     help="Recheck saved answers, coverage and score locally without calling a model."):
        return
    from chameleon.verification import verify_run
    with st.spinner("Checking saved responses and score…"):
        result = verify_run(directory)
    if result["ok"]:
        st.success("Run evidence verified.")
        if result["status"] == "complete_unreviewed":
            st.warning("The score is provisional because some variants lack review. It cannot be used for paired comparisons.")
        score = result["score"]
        summary = "Score withheld." if score is None else f"Recalculated score of {score:.2f} / 100."
        st.write(f"{result['completed']:,} of {result['rows']:,} responses completed. {summary}")
    else:
        st.error("Verification failed. Check the files for this run before sharing its score.")
        for error in result["errors"]:
            st.text(error)
    st.caption("Verification checks saved data and arithmetic. A reviewer still needs to confirm that each variant preserves the task.")
    if result["checks"]:
        with st.expander("Verification checks"):
            for check in result["checks"]:
                st.text(check)


def _show_saved_score(st, directory):
    """Report damaged metrics locally, keeping verification and other tabs usable."""
    score = _run_file(directory, "score.json")
    if score is None:
        return
    try:
        summary = json.loads(score.read_text(encoding="utf-8"))
        if not isinstance(summary, dict):
            raise ValueError
        _show_score_metrics(st, summary)
    except _RUN_READ_ERRORS:
        st.error("The saved score could not be read. The Markdown report and run archive are still available.")


def _show_score_metrics(st, summary):
    import pandas as pd

    metric_columns = st.columns(4)
    headline = summary.get("chameleon_score")
    baseline = summary.get("baseline_accuracy")
    coverage = summary.get("coverage", {})
    review = summary.get("semantic_review", {})
    metric_columns[0].metric("Chameleon Score", "Withheld" if headline is None else f"{headline:.1f} / 100")
    metric_columns[1].metric("Baseline accuracy", "Unavailable" if baseline is None else f"{baseline:.1%}")
    metric_columns[2].metric("Response coverage", f"{coverage.get('completed', 0)} / {coverage.get('expected', 0)}")
    metric_columns[3].metric("Reviewed variants", f"{review.get('approved', 0)} / {review.get('expected', 0)}")
    from chameleon.benchmark import explain_responses
    if breakdown := explain_responses(summary):
        st.write(breakdown)
    interval = summary.get("confidence_interval_95")
    if interval and summary.get("question_count") != 1:
        st.caption(f"95% question-bootstrap interval: {interval[0]:.1f}–{interval[1]:.1f}. Conditional on this dataset and these variants.")
    for warning in summary.get("warnings", []):
        st.warning(warning)
    if summary.get("wording_audit"):
        from chameleon.wording import audit_note
        with st.expander("Observed wording changes"):
            audit = summary["wording_audit"]
            st.caption(audit_note(audit))
            observed = pd.DataFrame(audit["by_mu"]).rename(columns={
                "mu": "Requested μ", "median_distance": "Median trigram distance",
                "reused_from_lower_mu": "Reused from lower μ", "variants": "Rows"})
            st.dataframe(observed, hide_index=True, use_container_width=True)
    if summary.get("experimental_design"):
        st.subheader("Experiment conditions")
        st.json(summary["experimental_design"], expanded=False)
    if summary.get("accuracy_by_condition"):
        st.dataframe(pd.DataFrame(summary["accuracy_by_condition"]), hide_index=True, use_container_width=True)
    question_types = summary.get("question_types", {})
    has_choices = not question_types or question_types.get("multiple_choice", 0) > 0
    if summary.get("accuracy_by_miu"):
        st.subheader("Accuracy and score contribution at each μ")
        reported_scoring = summary.get("scoring", {})
        method = f"Saved method: {reported_scoring.get('aggregation', 'legacy mean')} · μ weighting: {reported_scoring.get('weighting', 'legacy severity')}"
        if has_choices:
            method += f" · Multiple-choice matching: {reported_scoring.get('answer_policy', 'legacy strict')}"
        st.caption(method)
        if question_types.get("reference_answer"):
            rule = summary.get("answer_rules", {}).get("reference_answer", "Normalized exact match.")
            st.caption(f"Reference-answer matching: {rule}")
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
    pairs = summary.get("response_diagnostics", {}).get("by_mu")
    if pairs:
        from chameleon.benchmark import PAIR_LABELS, PAIR_NOTE
        with st.expander("Changes from baseline"):
            st.caption(PAIR_NOTE)
            table = pd.DataFrame(pairs)[list(PAIR_LABELS)]
            table["miu"] = table.miu.map(format_mu)
            st.dataframe(table.rename(columns=PAIR_LABELS), hide_index=True, use_container_width=True)
    answer_format = summary.get("answer_format", {})
    if answer_format and has_choices:
        def count_label(value):
            return "unavailable" if value is None else f"{value:,}"
        st.caption(f"Response-format adherence: {count_label(answer_format.get('compliant'))} / {count_label(answer_format.get('completed'))} multiple-choice responses. "
                   f"Correct answers outside the requested format: {count_label(answer_format.get('scored_correct_noncompliant'))}.")
    with st.expander("Score details and provenance"):
        st.json(summary)


def _show_run_accounting(st, kernel, project, directory):
    """Keep the saved quote and usage independently accessible after partial file loss."""
    if (directory / "run.json").exists() or (directory / "run.json").is_symlink():
        try:
            if _run_file(directory, "run.json") is None:
                raise ValueError
            status = kernel.run_status(project, directory.name)
            st.subheader("Usage and cost")
            _usage_cost(st, status)
        except _RUN_READ_ERRORS:
            st.warning("Usage and cost could not be read. Check run.json and events.jsonl with Verify saved run.")
    if (directory / "estimate.json").exists() or (directory / "estimate.json").is_symlink():
        try:
            path = _run_file(directory, "estimate.json")
            if path is None:
                raise ValueError
            estimate = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(estimate, dict):
                raise ValueError
            with st.expander("Estimate saved before this run"):
                st.caption("These are the token and rate assumptions used before execution, not a provider invoice.")
                st.json(estimate, expanded=True)
        except _RUN_READ_ERRORS:
            st.warning("The saved estimate could not be read. Check estimate.json with Verify saved run.")


def _pdf_revision(directory):
    """Invalidate prepared bytes if a prospective resume changes the report."""
    revision = [str(directory.resolve())]
    for name in ("score.json", "failures.csv", "REPORT.md"):
        path = _run_file(directory, name)
        if path is None:
            if name == "failures.csv" and not (directory / name).exists() and not (directory / name).is_symlink():
                revision.append(None)
                continue
            return None
        info = path.stat()
        revision.append((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns))
    return tuple(revision)


def _report_downloads(st, directory, project_name):
    """Prepare a PDF on demand and keep only the active report in this session."""
    stem = re.sub(r"[^A-Za-z0-9_.-]", "_", f"chameleon_{project_name}_{directory.name}")[:180]
    revision = _pdf_revision(directory)
    cache_key = "_prepared_report_pdf"
    cached = st.session_state.get(cache_key)
    if cached and cached[0] != revision:
        st.session_state.pop(cache_key, None)
        cached = None
    pdf = cached[1] if cached else None
    markdown_column, pdf_column, archive_column = st.columns(3)
    markdown = _run_file(directory, "REPORT.md")
    if markdown is not None:
        markdown_column.download_button("Download Markdown", markdown.read_bytes(), f"{stem}.md", "text/markdown", on_click="ignore")
    slot = pdf_column.empty()
    if pdf is None and slot.button("Prepare PDF", disabled=revision is None,
                                   help="Build a printable report locally from this run's saved score and failures."):
        try:
            from chameleon.pdf_report import render_pdf
            with st.spinner("Preparing PDF…"):
                rendered = render_pdf(directory)
            if _pdf_revision(directory) != revision:
                st.warning("This run changed while the PDF was being prepared. Prepare it again for the updated results.")
            else:
                pdf = rendered
                st.session_state[cache_key] = (revision, pdf)
        except ImportError:
            st.error("PDF support is unavailable. Install chameleon-eval[pdf] and restart the dashboard.")
        except Exception:
            # Avoid exposing local paths, document contents or library diagnostics.
            st.error("Could not prepare the PDF. Check that the saved score and failures are readable. Markdown and the run archive are still available.")
    if pdf is not None:
        slot.download_button("Download PDF", pdf, f"{stem}.pdf", "application/pdf", on_click="ignore")
    archive_column.download_button("Download complete run", report_archive(directory, pdf=pdf),
                                   f"{stem}.zip", "application/zip", on_click="ignore")
    if revision is None:
        st.caption("A saved score is required for PDF export.")
    elif pdf is not None:
        st.caption("The complete run ZIP includes this PDF, the Markdown report and the underlying data.")


def display_money(value, currency="USD"):
    """Unknown is never formatted as a zero charge."""
    if value is None:
        return "Unavailable"
    amount = float(value)
    if not math.isfinite(amount) or amount < 0:
        return "Unavailable"
    return f"{currency} {amount:,.6f}"


def read_run_events(directory, limit=200):
    """Read recent persisted redacted events without changing their evidence file."""
    path = Path(directory) / "events.jsonl"
    if not path.is_file():
        return []
    events = []
    with path.open("rb") as stream:
        stream.seek(0, 2)
        position, tail = stream.tell(), b""
        while position and tail.count(b"\n") <= limit:
            size = min(position, 65536)
            position -= size
            stream.seek(position)
            tail = stream.read(size) + tail
        for line in tail.splitlines()[-limit:]:
            try:
                event = json.loads(line)
                if isinstance(event, dict):
                    events.append(event)
            except (TypeError, ValueError, UnicodeDecodeError):
                events.append({"event": "unreadable_log_line", "note": "The original evidence file is retained."})
    return events


def _cost_calculator(st, kernel, project, provider, model, base_url, *, generator_connection=None, design=None):
    from chameleon.models.pricing import DEFAULT_TOKEN_ASSUMPTIONS, estimate_project

    selection = project.config.project_name if project is not None else "setup"
    prefix = f"cost_{selection}"
    assumptions, rates, errors = {}, {}, []
    with st.expander("Pre-run cost calculator" if project is not None else "Pre-create cost calculator", expanded=True):
        st.caption("Full experiment estimate, including generation and target evaluation. Token counts below are assumptions, not measured usage or billed charges. Local endpoint cost remains unknown unless you enter rates.")
        for role in ("target", "generator"):
            title = role.title()
            left, right = st.columns(2)
            assumptions[role] = {
                "input_tokens": left.number_input(f"{title} input tokens per request", min_value=0,
                    value=DEFAULT_TOKEN_ASSUMPTIONS[role]["input_tokens"], step=1, key=f"{prefix}_{role}_input_tokens"),
                "output_tokens": right.number_input(f"{title} output tokens per request", min_value=0,
                    value=DEFAULT_TOKEN_ASSUMPTIONS[role]["output_tokens"], step=1, key=f"{prefix}_{role}_output_tokens"),
            }
            if st.checkbox(f"Set {role} rates manually", key=f"{prefix}_{role}_manual"):
                incoming = st.text_input(f"{title} input rate (USD per million tokens)", key=f"{prefix}_{role}_input_rate")
                outgoing = st.text_input(f"{title} output rate (USD per million tokens)", key=f"{prefix}_{role}_output_rate")
                try:
                    parsed = [float(incoming), float(outgoing)]
                    if not all(math.isfinite(value) and value >= 0 for value in parsed):
                        raise ValueError
                    rates[role] = {"input_per_million": parsed[0], "output_per_million": parsed[1], "currency": "USD"}
                except (ValueError, OverflowError):
                    errors.append(f"{title}: enter both nonnegative finite rates. Enter 0 explicitly only when that assumption is appropriate.")
        for error in errors:
            st.error(error)
        overrides = {"target": {"provider": provider, "model": model, "base_url": base_url}}
        if generator_connection is not None:
            overrides["generator"] = generator_connection
        signature = hashlib.sha256(json.dumps({"settings": kernel.get_settings(project) if project is not None else design, "connections": overrides,
            "assumptions": assumptions, "manual_rates": rates}, sort_keys=True, allow_nan=False).encode()).hexdigest()
        calculate_column, refresh_column = st.columns(2)
        calculate = calculate_column.button("Calculate estimate", key=f"{prefix}_calculate", disabled=bool(errors) or not model.strip())
        refresh = refresh_column.button("Refresh live prices", key=f"{prefix}_refresh", disabled=bool(errors) or not model.strip(),
            help="Explicitly refresh the public pricing catalogs for supported hosted providers. Custom endpoints require manual rates; enabled overrides take precedence.")
        if calculate or refresh:
            try:
                with st.spinner("Calculating from your assumptions and selected price source..."):
                    options = dict(refresh_prices=refresh, token_assumptions=assumptions, manual_rates=rates,
                                   connection_overrides=overrides)
                    if project is not None:
                        estimate = estimate_project(project, **options)
                    else:
                        from chameleon.models.pricing import estimate_design
                        estimate = estimate_design(design["question_count"], design["settings"],
                            cache_dir=kernel.projects_dir / ".pricing", **options)
                st.session_state[f"{prefix}_result"] = {"signature": signature, "estimate": estimate}
                if refresh:
                    st.info("Pricing refresh requested. Each source, retrieval time, and any unavailable price are shown below. Manual rates and custom endpoints do not trigger catalog lookups.")
            except (ValueError, OSError, RuntimeError) as exc:
                st.error(f"The estimate could not be calculated: {exc}")
        stored = st.session_state.get(f"{prefix}_result", {})
        estimate = stored.get("estimate") if stored.get("signature") == signature and not errors else None
        if estimate is None:
            st.info("Calculate an estimate for the current settings. Refresh is explicit; opening this calculator makes no external request.")
            return None
        st.metric("Estimated experiment cost", display_money(estimate.get("total_estimated_cost"), estimate.get("currency", "USD")))
        for role in ("target", "generator"):
            quote = estimate[role]
            price = quote.get("pricing", {})
            st.markdown(f"**{role.title()}: {quote['provider']} / {quote['model']}**")
            st.write(f"{quote['requests']:,} planned requests · {quote['estimated_input_tokens']:,.0f} assumed input tokens · "
                     f"{quote['estimated_output_tokens']:,.0f} assumed output tokens · {display_money(quote.get('estimated_cost'))}")
            st.caption(f"Price status: {price.get('status', 'unknown')} · Source: {price.get('source_url') or 'unavailable'} · Retrieved: {price.get('retrieved_at') or 'not retrieved'}")
            if price.get("note"):
                st.caption(price["note"])
            if role == "generator":
                st.caption(f"Generator retry ceiling: {quote.get('max_attempt_requests', quote['requests']):,} attempts · "
                           f"estimated cost at that ceiling: {display_money(quote.get('max_attempt_estimated_cost'))}.")
        for warning in estimate.get("warnings", []):
            st.warning(warning)
        st.download_button("Download cost estimate", json.dumps(estimate, indent=2, ensure_ascii=False),
                           f"{selection}_estimate.json", "application/json", key=f"{prefix}_download", on_click="ignore")
        return estimate


def _runtime_progress(st, title, *, kind="evaluation"):
    """Render runtime events as they arrive; the kernel owns every statistic."""
    st.markdown(f"**{title}**")
    progress = st.progress(0.0, text="Waiting for the first persisted event...")
    panel = st.empty()
    from collections import deque
    recent = deque(maxlen=5)

    def update(event):
        event = dict(event or {})
        recent.append(event)
        total = int(event.get("total", 0) or 0)
        completed = int(event.get("completed", 0) or 0)
        failed = int(event.get("failed", event.get("errors", 0)) or 0)
        attempted = completed + failed
        progress.progress(min(1.0, attempted / total) if total else 0.0,
                          text=f"{completed:,} completed · {failed:,} errors · {max(0, total - attempted):,} pending / {total:,} total")
        with panel.container():
            columns = st.columns(4)
            if kind == "generation":
                columns[0].metric("Saved variants", f"{completed:,} / {total:,}")
                columns[1].metric("Unresolved variants", failed)
                columns[2].metric("Generator requests", event.get("usage_coverage", {}).get("requests", "Unavailable"))
                columns[3].metric("Pending variants", event.get("pending", max(0, total - attempted)))
                st.caption("Progress covers this generation attempt. Saved variants still require semantic review; existing completed variants are retained when continuing.")
            else:
                columns[0].metric("Completed requests", f"{completed:,} / {total:,}")
                columns[1].metric("Correct answers", event.get("correct", "Unavailable"))
                columns[2].metric("Incorrect answers", event.get("incorrect", "Unavailable"))
                columns[3].metric("Request errors", failed)
                lower_bound = event.get("provisional_score_lower_bound")
                st.metric("Provisional score lower bound", "Unavailable" if lower_bound is None else f"{lower_bound:.1f} / 100")
                st.caption("Provisional only: pending or failed answers are treated as incorrect for this running lower bound. The completed report determines the final score.")
            _usage_cost(st, event)
            st.caption(f"Latest event: {event.get('event', 'status')} · {event.get('timestamp', event.get('updated_at', ''))}")
            st.json(list(recent), expanded=False)
    return update


def _usage_cost(st, status):
    usage = status.get("usage") or {}
    cost = status.get("cost") or {}
    if not isinstance(usage, dict):
        usage = {}
    if not isinstance(cost, dict):
        cost = {}
    token_label = lambda value: "unavailable" if value is None else f"{value:,}"
    coverage = status.get("usage_coverage") or {}
    attempts = coverage.get("requests", 0)
    sources = ", ".join(status.get("usage_sources") or []) or "unavailable"
    st.caption(f"Reported token totals: input {token_label(usage.get('input_tokens'))} · output {token_label(usage.get('output_tokens'))} · "
               f"total {token_label(usage.get('total_tokens'))}. Usage sources: {sources}.")
    st.caption(f"Usage coverage: {coverage.get('reported_requests', 0):,} / {attempts:,} attempts reported any tokens; "
               f"input {coverage.get('input_tokens', 0):,} / {attempts:,}, output {coverage.get('output_tokens', 0):,} / {attempts:,}, "
               f"total {coverage.get('total_tokens', 0):,} / {attempts:,}. "
               f"Unreported: {coverage.get('unavailable_requests', 0):,}; unresolved requests: {coverage.get('unresolved_requests', 0):,}. Partial totals exclude unknown usage.")
    st.caption(f"Provider-reported cost: {display_money(cost.get('reported_usd'))} ({cost.get('reported_requests', 0):,} attempts) · "
               f"Usage-based cost estimate: {display_money(cost.get('estimated_usd'))} ({cost.get('estimated_requests', 0):,} attempts). "
               f"Cost unavailable for {cost.get('unavailable_requests', 0):,} attempts. Unknown or incomplete cost is not zero; estimates are not billed charges.")


def _run_directory(project, record):
    value = Path(record["run_directory"])
    directory = (value if value.is_absolute() else project.project_dir / value).resolve()
    try:
        directory.relative_to(project.project_dir.resolve())
    except ValueError as exc:
        raise ValueError("Run evidence must stay inside the selected project.") from exc
    if not directory.is_dir():
        raise ValueError("The saved run evidence directory is missing.")
    return directory


def _saved_run_connection(record):
    configuration = record.get("configuration", {})
    if record.get("kind") == "generation":
        return {key: configuration.get(key) for key in ("model", "provider", "base_url", "api_key_env")}
    return dict(configuration.get("target", {}))


def _draft_field(key):
    """Allow only setup values; credentials, file widgets and sessions stay out."""
    exact = {"setup_mode", "setup_step", "setup_input_method", "questions_csv", "new_modality",
             "new_project_name", "new_variants", "new_variants_edited", "new_axis", "new_transform", "new_seed",
             "create_provider", "create_url", "create_same_generator", "create_generator_provider", "create_generator_url",
             "create_target_preset", "create_generator_preset", "setup_builder_questions", "setup_builder_edit_id"}
    prefixes = ("new_mu", "new_scoring_", "new_parameters_", "create_model_", "create_generator_model_")
    builder = {"builder_question_id", "builder_text", "builder_type", "builder_subject", "builder_reference",
               "builder_asset", "builder_invariants", "builder_choice_count", "builder_correct_choice"}
    return key in exact or key in builder or bool(re.fullmatch(r"builder_choice_[A-H]", key)) or key.startswith(prefixes) or bool(re.fullmatch(
        r"cost_setup_(target|generator)_(input_tokens|output_tokens|manual|input_rate|output_rate)", key))


def _draft_digest(state, files):
    uploads = [{"slot": item["slot"], "name": item["name"], "sha256": hashlib.sha256(item["data"]).hexdigest()} for item in files]
    return hashlib.sha256(json.dumps({"state": state, "uploads": uploads}, sort_keys=True).encode()).hexdigest()


def _validate_draft_values(values):
    from chameleon.models.providers import PROVIDER_SPECS
    from chameleon.preflight import LOCAL_SERVER_PRESETS
    enums = {
        "setup_mode": {"Guided setup", "All settings"}, "setup_input_method": {"Upload CSV", "Paste CSV", "Build questions manually"},
        "new_modality": {"text", "image", "audio", "video", "time_series", "sensor"},
        "new_mu_preset": {"Default: 10 nonzero μ levels", "Range μ grid", "Random μ grid", "Custom μ grid"},
        "new_axis": {"question", "media", "joint"}, "new_scoring_aggregation": {"trial_median", "mean", "question_median"},
        "new_scoring_weighting": {"uniform", "severity"}, "new_scoring_answer_policy": {"choice", "strict"},
        "create_provider": set(PROVIDER_SPECS) - {"python"}, "create_generator_provider": set(PROVIDER_SPECS) - {"python"},
    }
    for key, value in values.items():
        if key in enums:
            valid = isinstance(value, str) and value in enums[key]
        elif key == "setup_builder_questions":
            valid = isinstance(value, list) and all(isinstance(row, dict) for row in value)
            if valid and value:
                from chameleon.core.datasets import normalize_original_data
                import pandas as pd
                normalized = normalize_original_data(pd.DataFrame(value))
                valid = all(row.question_type != "multiple_choice" or 2 <= len(json.loads(row.answer_options)) <= 8
                            for row in normalized.itertuples())
        elif key == "builder_choice_count":
            valid = type(value) is int and 2 <= value <= 8
        elif key == "builder_type":
            valid = value in ("multiple_choice", "reference_answer")
        elif key == "builder_correct_choice":
            valid = isinstance(value, str) and value in "ABCDEFGH" and len(value) == 1
        elif key in ("create_target_preset", "create_generator_preset"):
            valid = isinstance(value, str) and value in LOCAL_SERVER_PRESETS and not (key == "create_generator_preset" and value == "media")
        elif key == "setup_step":
            valid = type(value) is int and 0 <= value <= 3
        elif key in ("new_variants", "new_mu_random_count"):
            valid = type(value) is int and 1 <= value <= (2**53 - 1)
        elif key == "new_seed":
            valid = type(value) is int and 0 <= value < 2**32
        elif key.endswith(("_input_tokens", "_output_tokens")):
            valid = type(value) is int and 0 <= value <= (2**53 - 1)
        elif key in ("create_same_generator", "new_variants_edited") or key.endswith("_manual"):
            valid = type(value) is bool
        else:
            valid = isinstance(value, str)
        if not valid:
            raise ValueError(f"Saved setup field {key} has an unsupported value. Discard this draft or repair its configuration before resuming.")
    if values.get("new_modality", "text") != "text" and "new_transform" in values:
        from chameleon.media.transforms import available_transforms
        if values["new_transform"] not in available_transforms(values["new_modality"]):
            raise ValueError("Saved asset transform does not match the saved modality. Discard or repair this draft before resuming.")


def _clear_launch_credentials(st):
    """Reset browser widget identities as well as their server-side values."""
    st.session_state["_launch_credentials_epoch"] = int(st.session_state.get("_launch_credentials_epoch", 0)) + 1
    for key in list(st.session_state):
        if key.startswith(("setup_session_key_", "operation_key_")):
            st.session_state[key] = ""
        elif key.startswith(("setup_launch_consent_", "operation_consent_")):
            st.session_state[key] = False
        elif key.startswith("setup_receipt_"):
            del st.session_state[key]


def _initialize_draft(st, store):
    if st.session_state.pop("_reset_setup", False):
        _clear_launch_credentials(st)
        st.session_state["_setup_epoch"] = int(st.session_state.get("_setup_epoch", 0)) + 1
        for key in list(st.session_state):
            if _draft_field(key) or key.startswith(("_draft_", "_last_create_", "new_assets_", "setup_questions_upload", "questions_csv_reset", "cost_setup_")):
                del st.session_state[key]
    if not st.session_state.get("_draft_initialized"):
        try:
            draft = store.load()
            st.session_state["_draft_revision"] = (draft or {}).get("revision")
            st.session_state["_draft_updated"] = (draft or {}).get("updated_at")
            values = {key: value for key, value in (draft or {}).get("state", {}).items() if _draft_field(key)}
            _validate_draft_values(values)
            # Older drafts keyed parameters by transform alone. Image blur
            # and video blur use different units, names and defaults.
            modality = values.get("new_modality", "text")
            if modality != "text":
                from chameleon.media.transforms import available_transforms
                for transform in available_transforms(modality):
                    old_key = f"new_parameters_{transform}"
                    if old_key in values:
                        values.setdefault(f"new_parameters_{modality}_{transform}", values.pop(old_key))
            st.session_state["_draft_values"] = values
            st.session_state["_draft_files"] = (draft or {}).get("uploads", [])
            st.session_state["_draft_revision"] = (draft or {}).get("revision")
            st.session_state["_draft_updated"] = (draft or {}).get("updated_at")
            if draft:
                st.session_state["_draft_restored"] = True
            st.session_state["_draft_initialized"] = True
        except (ValueError, OSError) as exc:
            st.session_state["_draft_error"] = str(exc)
            st.session_state["_draft_blocked"] = True
    for key, value in st.session_state.get("_draft_values", {}).items():
        if key not in st.session_state:
            st.session_state[key] = value


def _draft_uploads(st, slot):
    streams = []
    for item in st.session_state.get("_draft_files", []):
        if item["slot"] == slot:
            stream = io.BytesIO(item["data"])
            stream.name = item["name"]
            streams.append(stream)
    return streams


def _save_setup_draft(st, store, uploaded=None, assets=None):
    if st.session_state.get("_draft_blocked"):
        return
    values = dict(st.session_state.get("_draft_values", {}))
    values.update({key: st.session_state[key] for key in st.session_state if _draft_field(key)})
    files = list(st.session_state.get("_draft_files", []))
    if uploaded is not None and hasattr(uploaded, "getvalue") and isinstance(uploaded.getvalue(), bytes):
        files = [item for item in files if item["slot"] != "questions"]
        files.append({"slot": "questions", "name": uploaded.name, "data": uploaded.getvalue()})
    if assets:
        files = [item for item in files if item["slot"] != "assets"]
        files.extend({"slot": "assets", "name": item.name, "data": item.getvalue()} for item in assets)
    digest = _draft_digest(values, files)
    prior = st.session_state.get("_draft_digest")
    if prior == digest:
        return
    pristine = prior is None and not st.session_state.get("_draft_revision") and not files and not values.get("questions_csv")
    st.session_state["_draft_values"] = values
    if pristine:
        st.session_state["_draft_digest"] = digest
        return
    try:
        metadata = store.save(values, uploads=files, expected_revision=st.session_state.get("_draft_revision"))
        st.session_state["_draft_files"] = files
        st.session_state["_draft_revision"] = metadata["revision"]
        st.session_state["_draft_updated"] = metadata.get("updated_at")
        st.session_state["_draft_digest"] = digest
        st.session_state.pop("_draft_error", None)
    except (ValueError, OSError) as exc:
        from chameleon.storage import DraftConflictError
        if isinstance(exc, DraftConflictError):
            st.session_state["_draft_blocked"] = True
        st.session_state["_draft_error"] = str(exc)
        st.error("Setup draft was not saved: " + str(exc))
        if isinstance(exc, DraftConflictError):
            st.rerun()


def _vault_key(st, provider, base_url):
    session = st.session_state.get("_vault_session")
    if session is None:
        return None
    try:
        return session.get(provider, base_url=base_url)
    except (ValueError, OSError) as exc:
        session.lock()
        st.session_state.pop("_vault_session", None)
        st.session_state["_clear_launch_credentials_pending"] = True
        st.error("Saved keys could not be read safely. The vault was locked; unlock it again before retrying. " + str(exc))
        st.stop()


def _credential_controls(st, projects_dir, providers):
    from chameleon.storage import CredentialVault
    from chameleon.models.providers import PROVIDER_SPECS
    vault = CredentialVault(projects_dir)
    with st.expander("Encrypted API key storage", expanded=True):
        st.caption("Optional encrypted storage on this computer or Docker volume. Unlock with your passphrase for this browser session. No accounts; passphrases are never saved.")
        if st.session_state.pop("_vault_clear_fields", False):
            st.session_state["vault_passphrase"] = ""
            st.session_state["vault_passphrase_confirm"] = ""
            for key in list(st.session_state):
                if key.startswith("vault_entry_secret_"):
                    st.session_state[key] = ""
        session = st.session_state.get("_vault_session")
        if session is None:
            exists = vault.exists()
            with st.form("vault_unlock_form"):
                passphrase = st.text_input("Vault passphrase", type="password", key="vault_passphrase", help="Use at least 12 characters. Keep this passphrase: it cannot be recovered from the encrypted file.")
                confirmation = st.text_input("Confirm vault passphrase", type="password", key="vault_passphrase_confirm") if not exists else None
                unlock = st.form_submit_button("Unlock saved keys" if exists else "Create encrypted key vault")
            if unlock:
                try:
                    if not exists and passphrase != confirmation:
                        raise ValueError("The passphrases do not match. Re-enter them before creating the vault.")
                    st.session_state["_vault_session"] = vault.unlock(passphrase, create=not exists)
                    st.session_state["_vault_clear_fields"] = True
                    st.rerun()
                except (ValueError, OSError, ImportError) as exc:
                    st.error(str(exc))
        else:
            st.success("Key vault unlocked for this browser session.")
            if st.button("Lock saved keys", key="vault_lock"):
                session.lock()
                del st.session_state["_vault_session"]
                _clear_launch_credentials(st)
                for key in list(st.session_state):
                    if key.startswith(("target_key_", "generator_key_")):
                        st.session_state[key] = ""
                    if key.startswith(("evaluation_consent_", "generation_consent_")):
                        st.session_state[key] = False
                active = st.session_state.get("active_project")
                if active:
                    for role in ("target", "generator"):
                        epoch_key = f"credential_epoch_{active}_{role}"
                        st.session_state[epoch_key] = int(st.session_state.get(epoch_key, 0)) + 1
                st.session_state["_vault_clear_fields"] = True
                st.rerun()
            provider = st.selectbox("Saved-key provider", providers, format_func=lambda value: PROVIDER_SPECS[value]["label"], key="vault_provider")
            url = st.text_input("Saved-key API base URL", "http://localhost:1234/v1", key="vault_base_url") if provider == "openai-compatible" else None
            try:
                existing = session.get(provider, base_url=url)
                st.caption("A key is saved for this exact provider and endpoint." if existing else "No saved key for this provider and endpoint.")
                destination = hashlib.sha256(json.dumps([provider, url]).encode()).hexdigest()[:16]
                entry_key = f"vault_entry_secret_{st.session_state.get('_vault_entry_epoch', 0)}_{destination}"
                with st.form("vault_entry_form_" + entry_key):
                    entered_key = st.text_input("API key to save", type="password", key=entry_key)
                    save_key = st.form_submit_button("Replace saved API key" if existing else "Save API key")
                if save_key:
                    session.set(provider, entered_key, base_url=url)
                    st.session_state["_vault_entry_epoch"] = st.session_state.get("_vault_entry_epoch", 0) + 1
                    st.session_state["_vault_clear_fields"] = True
                    st.rerun()
                if st.button("Delete saved API key", key="vault_delete", disabled=existing is None):
                    session.delete(provider, base_url=url)
                    st.session_state["_vault_clear_fields"] = True
                    st.rerun()
                st.caption("Unlocked keys are used only for their saved destination when you explicitly run generation, evaluation or a connection test. Typed session keys and named environment variables take precedence.")
            except (ValueError, OSError) as exc:
                st.error(str(exc))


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


def _read_questions_csv(kernel, uploaded, modality):
    """Preserve relative asset names until the matching uploads are staged."""
    import pandas as pd
    from chameleon.core.datasets import normalize_original_data

    uploaded.seek(0)
    frame = pd.read_csv(uploaded, dtype=str, keep_default_na=False)
    if modality == "text":
        return kernel.validate_input(frame, modality="text")
    return normalize_original_data(frame)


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
        mime = {".mov": "video/quicktime", ".webm": "video/webm"}.get(path.suffix.lower(), "video/mp4")
        data = path.read_bytes()
        st.video(data, format=mime)
        st.download_button(f"Download {caption.lower()}", data, file_name=path.name, mime=mime,
                           on_click="ignore", help="Open the file in a local player if the browser cannot play it.")
    else:
        preview = pd.read_csv(path, dtype=str, keep_default_na=False, nrows=200)
        st.dataframe(preview, hide_index=True, use_container_width=True)
        st.caption("Preview: first 200 rows. The evaluator reads the full asset within its size limit.")


def _experiment_controls(st, modality, prefix, current=None):
    current = current or {}
    if modality == "text":
        return {"axis": "question", "transform": "paraphrase", "seed": int(current.get("seed", 42)), "parameters": {}}
    from chameleon.media.transforms import available_transforms, default_transform, normalize_experiment
    transforms = available_transforms(modality)
    axes = ["question", "media", "joint"]
    axis = st.selectbox("What changes?", axes, index=axes.index(current.get("axis", "question")),
        format_func=lambda a: {"question": "Question wording only", "media": "Asset only", "joint": "Question and asset together"}[a],
        key=f"{prefix}_axis")
    names = list(transforms)
    saved = current.get("transform") or default_transform(modality)
    if st.session_state.get(f"{prefix}_transform", saved) not in names:
        st.session_state[f"{prefix}_transform"] = saved
    transform = st.selectbox("Asset distortion", names, index=names.index(saved) if saved in names else 0,
        format_func=lambda t: transforms[t]["label"], key=f"{prefix}_transform", disabled=axis == "question")
    if axis == "question":
        st.caption("Only the wording changes. The asset stays identical at every μ.")
    else:
        st.caption("μ=0 keeps the original. Each changed asset uses a seeded strength between 0.75 × μ and μ. Review each variant to confirm the answer still holds.")
    numeric = modality in {"time_series", "sensor"}
    if numeric:
        st.caption("Set time_column to the first CSV column name, even when only the wording changes.")
    defaults = {name: spec["default"] for name, spec in transforms[transform].get("parameters", {}).items()}
    parameters = current.get("parameters") if transform == saved and current.get("parameters") else defaults
    raw = st.text_area("Asset distortion parameters (JSON)", json.dumps(parameters, indent=2),
        key=f"{prefix}_parameters_{modality}_{transform}", disabled=axis == "question" and not numeric)
    with st.expander("Parameter meanings and limits"):
        st.json(transforms[transform].get("parameters", {}))
    seed = st.number_input("Media transform seed", min_value=0, max_value=4294967295,
        value=int(current.get("seed", 42)), step=1, key=f"{prefix}_seed")
    return normalize_experiment(modality, {"axis": axis, "transform": transform, "seed": int(seed),
                                           "parameters": parse_transform_parameters(raw)})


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


def _launch_questions(document):
    """Present the exact launch document as a scannable table with literal answers."""
    import pandas as pd

    rows = []
    for question in document["questions"]:
        choices = question["answer_options"]
        answer = question["correct_answer"]
        row = {
            "Question ID": question["question_id"],
            "Question": question["question_text"],
            "Answer choices": "  |  ".join(f"{label}. {text}" for label, text in choices.items()),
            "Correct answer": f"{answer}. {choices[answer]}" if answer in choices else answer,
            "Type": "Multiple choice" if choices else "Reference answer",
            "Subject": question["subject"],
        }
        if "asset_path" in question:
            row["Asset"] = question["asset_path"]
            row["Must preserve"] = question.get("invariants", "")
        rows.append(row)
    return pd.DataFrame(rows)


def _question_builder(st, modality):
    """Edit one canonical question at a time; all nonsecret edits are draftable."""
    import pandas as pd
    from chameleon.core.datasets import normalize_original_data

    rows = list(st.session_state.get("setup_builder_questions", []))
    identifiers = [str(row["question_id"]) for row in rows]
    options = ["", *identifiers]
    def new_question():
        # Explicit defaults prevent draft hydration from restoring deleted
        # editor values before the next widget render.
        st.session_state.update({"setup_builder_edit_id": "", "builder_selection": "",
            "builder_question_id": f"question_{len(st.session_state.get('setup_builder_questions', [])) + 1}",
            "builder_text": "", "builder_type": "multiple_choice", "builder_subject": "General",
            "builder_reference": "", "builder_choice_count": 2, "builder_correct_choice": "A",
            "builder_asset": "", "builder_invariants": ""})
        for letter in "ABCDEFGH":
            st.session_state[f"builder_choice_{letter}"] = ""
    st.button("Start another question", key="builder_new", on_click=new_question)
    previous = st.session_state.get("setup_builder_edit_id", "")
    selected = st.selectbox("Saved question to edit", options,
        index=options.index(previous) if previous in options else 0,
        format_func=lambda value: value or "Add a new question", key="builder_selection")
    if selected != previous:
        row = next((item for item in rows if str(item["question_id"]) == selected), {})
        choices = row.get("answer_options", {})
        if isinstance(choices, str):
            choices = json.loads(choices)
        st.session_state.update({"setup_builder_edit_id": selected,
            "builder_question_id": selected or f"question_{len(rows) + 1}",
            "builder_text": row.get("question", row.get("question_text", "")),
            "builder_type": row.get("question_type", "multiple_choice"),
            "builder_subject": row.get("subject", "General"),
            "builder_reference": row.get("correct_answer", "") if row.get("question_type") == "reference_answer" else "",
            "builder_choice_count": max(2, len(choices)),
            "builder_correct_choice": row.get("correct_answer", "A") if choices else "A",
            "builder_asset": row.get("asset_path", ""), "builder_invariants": row.get("invariants", "")})
        for letter in "ABCDEFGH":
            st.session_state[f"builder_choice_{letter}"] = choices.get(letter, "")
    question_id = st.text_input("Question ID", value=f"question_{len(rows) + 1}", key="builder_question_id")
    question = st.text_area("Question text", key="builder_text")
    subject = st.text_input("Subject", value="General", key="builder_subject")
    kind = st.selectbox("Question type", ["multiple_choice", "reference_answer"],
        format_func=lambda value: "Multiple choice" if value == "multiple_choice" else "Reference answer", key="builder_type")
    choices = {}
    if kind == "multiple_choice":
        count = st.number_input("Number of answer choices", min_value=2, max_value=8, value=2, step=1, key="builder_choice_count")
        for letter in "ABCDEFGH"[:count]:
            choices[letter] = st.text_input(f"Choice {letter}", key=f"builder_choice_{letter}")
        letters = list(choices)
        if st.session_state.get("builder_correct_choice", "A") not in letters:
            st.session_state["builder_correct_choice"] = "A"
        answer = st.selectbox("Correct choice", letters, key="builder_correct_choice")
    else:
        answer = st.text_input("Literal reference answer", key="builder_reference")
        st.caption("Reference answers use Unicode NFC, case-insensitive and whitespace-normalized exact matching. Punctuation and mathematical symbols are preserved. Free-form semantic equivalence is not graded.")
    asset, invariants = "", ""
    if modality != "text":
        asset = st.text_input("Asset file name or ZIP path", key="builder_asset")
        invariants = st.text_area("What must the distortion preserve?", key="builder_invariants")
    save, remove = st.columns(2)
    if save.button("Update question" if selected else "Add question", key="builder_save"):
        try:
            candidate = {"question_id": question_id.strip(), "question": question,
                "question_type": kind, "subject": subject, "answer_options": choices, "correct_answer": answer}
            if not candidate["question_id"]:
                raise ValueError("Enter a question ID.")
            if modality != "text":
                candidate.update(asset_path=asset, invariants=invariants)
            others = [item for item in rows if str(item["question_id"]) != selected]
            normalized = normalize_original_data(pd.DataFrame([*others, candidate]))
            rows = normalized.to_dict("records")
            for row in rows:
                row["answer_options"] = json.loads(row["answer_options"]) if isinstance(row["answer_options"], str) else row["answer_options"]
            st.session_state["setup_builder_questions"] = rows
            st.success(f"Saved {candidate['question_id']}. Select a saved question to edit or remove it.")
        except (ValueError, TypeError) as exc:
            st.error(str(exc))
    if remove.button("Remove question", key="builder_remove", disabled=not selected):
        rows = [item for item in rows if str(item["question_id"]) != selected]
        st.session_state["setup_builder_questions"] = rows
        st.success("Question removed.")
    st.caption(f"{len(rows):,} saved question(s). Add the current editor contents before continuing.")
    return normalize_original_data(pd.DataFrame(rows)) if rows else None


def _local_server_controls(st, role, url_key, modality=None):
    from chameleon.media.local import MODELS, VIDEO_SAMPLING
    from chameleon.media.transforms import default_transform
    from chameleon.preflight import LOCAL_SERVER_PRESETS
    key = f"create_{role}_preset"
    options = [name for name in LOCAL_SERVER_PRESETS if name != "media" or (role == "target" and modality in MODELS)]
    if st.session_state.get(key) == "media" and "media" not in options:
        st.session_state[key] = "custom"
    preset = st.selectbox(f"{role.title()} local server preset", options,
        format_func=lambda value: LOCAL_SERVER_PRESETS[value]["label"], key=key)
    marker = "_last_" + key
    selection = (preset, modality if preset == "media" else None)
    previous = st.session_state.get(marker)
    if selection != previous:
        if preset != "custom" and ((previous is not None and previous[0] != preset) or url_key not in st.session_state):
            st.session_state[url_key] = LOCAL_SERVER_PRESETS[preset]["base_url"]
        model_key = "create_model_openai-compatible"
        if preset == "media" and (previous is not None or not st.session_state.get(model_key)):
            st.session_state[model_key] = MODELS[modality]
            st.session_state["new_axis"] = "media"
            st.session_state["new_transform"] = "brightness" if modality == "image" else default_transform(modality)
        elif previous and previous[0] == "media" and st.session_state.get(model_key) in MODELS.values():
            st.session_state[model_key] = ""
        st.session_state[marker] = selection
    if preset == "media":
        st.caption("This server ranks multiple-choice answers. Use files up to 8 MiB and a separate text generator for wording changes.")
        if modality == "video":
            st.caption(VIDEO_SAMPLING)
        elif modality == "audio":
            st.caption("Use PCM WAV clips up to 10 seconds long. The model receives the whole waveform.")
        return preset
    if st.button(f"Use Docker host for {role}", key=f"create_{role}_docker_host"):
        from urllib.parse import urlsplit, urlunsplit
        parsed = urlsplit(st.session_state.get(url_key, LOCAL_SERVER_PRESETS[preset].get("base_url") or "http://localhost:1234/v1"))
        if parsed.hostname in ("localhost", "127.0.0.1", "::1"):
            st.session_state[url_key] = urlunsplit((parsed.scheme, "host.docker.internal" + (f":{parsed.port}" if parsed.port else ""), parsed.path, "", ""))
        else:
            st.info("The current endpoint is not a loopback address. Edit it explicitly if the model runs on your Docker host.")
    st.caption("Presets fill an editable endpoint. Start your own server and use its exact loaded model ID. Docker host substitution is explicit.")
    return preset


def _setup_connection_check(st, role, connection, *, modality, data_fingerprint, sample_factory=None, transport=None, disabled=False):
    from chameleon.preflight import check_connection, connection_signature
    from chameleon.models.providers import PROVIDER_SPECS
    scope = hashlib.sha256(json.dumps({key: connection.get(key) for key in ("provider", "base_url")}, sort_keys=True).encode()).hexdigest()[:16]
    epoch = st.session_state.get("_launch_credentials_epoch", 0)
    entered = st.text_input(f"Setup {role} API key", type="password", key=f"setup_session_key_{role}_{scope}_{epoch}",
        help="Optional session-only key. An environment variable or unlocked encrypted key for this exact endpoint can also be used.")
    env = connection.get("api_key_env") or PROVIDER_SPECS.get(connection.get("provider"), {}).get("api_key_env")
    key = entered or (os.getenv(env) if env else None) or _vault_key(st, connection.get("provider"), connection.get("base_url"))
    binding = None
    if not disabled:
        # The dataset fingerprint includes uploaded bytes. Bind credentials and
        # destination without reopening large temporary media on every rerender.
        binding = hashlib.sha256((connection_signature(connection, api_key=key, modality="text", transport=transport)
            + json.dumps({"dataset": data_fingerprint, "modality": modality, "transport": transport}, sort_keys=True)).encode()).hexdigest()
    st.caption(f"Checking the {role} sends one actual request to the displayed endpoint. Hosted charges may apply. The actual request and reply are shown below.")
    if st.button(f"Check {role} connection", key=f"setup_check_{role}", disabled=disabled):
        try:
            with st.spinner(f"Checking {role} connection..."):
                if sample_factory is None:
                    receipt = check_connection(connection, api_key=key, modality=modality, transport=transport)
                else:
                    with sample_factory() as sample:
                        receipt = check_connection(connection, api_key=key, modality=modality, sample=sample, transport=transport)
            st.session_state[f"setup_receipt_{role}"] = {"binding": binding, "receipt": receipt}
        except (ValueError, OSError, ImportError) as exc:
            st.session_state.pop(f"setup_receipt_{role}", None)
            st.error(str(exc))
        except Exception:
            st.session_state.pop(f"setup_receipt_{role}", None)
            st.error(f"The {role} connection check failed. Verify its model, endpoint and credentials. No benchmark was launched.")
    stored = st.session_state.get(f"setup_receipt_{role}", {})
    valid = bool(binding and stored.get("binding") == binding and stored.get("receipt", {}).get("status") == "connected")
    if valid:
        receipt = stored["receipt"]
        st.success(f"{role.title()} connection verified with an actual response.")
        st.markdown("**Test message**")
        st.code(receipt.get("request_message", ""), language=None)
        st.markdown("**Actual model response**")
        st.code(receipt.get("response", ""), language=None)
        st.caption(f"Checked: {receipt.get('checked_at')} · Latency: {receipt.get('latency_seconds', 0):.2f}s")
        with st.expander(f"{role.title()} connection evidence"):
            st.json(receipt, expanded=True)
    elif stored:
        st.warning(f"The {role} check is stale. Recheck after changing a model, endpoint, key, or dataset.")
    return valid, key, stored.get("receipt") if valid else None


def _operation_panel(st, kernel, project, *, defer=False):
    from chameleon.operations import operation_status, request_pause, continue_operation
    from dotenv import dotenv_values

    # The first call belongs to an already-full script render. Only later
    # timer/widget fragment calls need to refresh the rest of the page.
    # Interrupting the first call with another full rerun can leave a stale
    # fragment widget tree after Streamlit cleans its unmounted secret inputs.
    initial_render = True
    # Take a snapshot before the tabs read the run. A completion during a
    # full render will then trigger a fresh results view on the next tick.
    try:
        snapshot = operation_status(project)
    except _RUN_READ_ERRORS as exc:
        snapshot = exc

    @st.fragment(run_every=2)
    def render():
        try:
            record = snapshot if initial_render else operation_status(project)
            if isinstance(record, Exception):
                raise record
        except _RUN_READ_ERRORS as exc:
            st.error("The saved operation cannot be read safely: " + str(exc))
            return
        if not record:
            return
        operation_id = record["operation_id"]
        status, stage = record["status"], record["stage"]
        marker = f"operation_seen_{project.config.project_name}"
        previous = st.session_state.get(marker)
        st.session_state[marker] = (operation_id, status)
        if not initial_render and previous and previous != (operation_id, status) and status not in ("active", "pausing"):
            st.rerun()
        if status == "completed":
            st.write(f"Operation status: **{status}** · Stage: **{stage}**")
            st.success("Run saved. Open Results for the score, coverage, and failures.")
            return
        st.subheader("Live benchmark operation")
        st.write(f"Operation status: **{status}** · Stage: **{stage}**")
        st.caption("The operation runs in the background. Pause stops after the in-flight request is saved. Continue preserves completed work; interrupted network requests may still have been billed.")
        progress = record.get("progress", {})
        completed, total = int(progress.get("completed", 0) or 0), int(progress.get("total", 0) or 0)
        if total:
            st.progress(min(completed / total, 1.0), text=f"{completed:,} / {total:,} saved requests")
        counters = st.columns(4)
        for column, field, label in zip(counters, ("completed", "correct", "incorrect", "failed"), ("Completed", "Correct", "Incorrect", "Errors")):
            column.metric("Live " + label.lower(), progress.get(field, 0))
        if stage == "evaluation" and progress.get("provisional_score_lower_bound") is not None:
            st.metric("Provisional running score lower bound", f"{progress['provisional_score_lower_bound']:.1f} / 100")
            st.caption("Provisional only: unfinished responses count as incorrect until completed.")
        _usage_cost(st, progress)
        if status == "needs_review":
            st.success("Variants generated. Review them before evaluation.")
            st.info("Generation is saved. Review every variant in Distortion & review, then Continue to evaluate. Launch never approves semantic equivalence automatically.")
        elif status == "paused" and stage == "generation":
            st.warning("Some variants are missing. Fill them in below or continue generation.")
        elif status == "paused" and stage == "evaluation":
            st.warning("Run saved with incomplete or rejected data. The score is withheld; Results lists the failures.")
        if record.get("error_type"):
            st.warning("The operation stopped: " + record["error_type"] + ". Check the endpoint or quota, then continue when ready.")
        if record.get("pause_reason"):
            reason = str(record["pause_reason"]).replace("_", " ")
            st.warning(f"Paused: {reason}. For provider rate, credit or token limits, wait for the reset or refill your quota, then Continue. Saved requests will not be repeated.")
        if st.button("Pause", key=f"operation_pause_{project.config.project_name}", disabled=status != "active"):
            try:
                request_pause(project, operation_id)
                st.rerun()
            except (ValueError, OSError) as exc:
                st.error(str(exc))
        if status in ("paused", "failed", "needs_review"):
            next_stage = "evaluation" if status == "needs_review" else stage
            connection = kernel.get_settings(project)["target"] if next_stage == "evaluation" and status == "needs_review" else record.get("configuration", {})
            st.caption(f"Continue destination: {connection.get('provider')} / {connection.get('model')} · {connection.get('base_url') or 'native provider endpoint'}")
            scope = hashlib.sha256(json.dumps(connection, sort_keys=True).encode()).hexdigest()[:16]
            epoch = st.session_state.get("_launch_credentials_epoch", 0)
            supplied = st.text_input("Operation API key", type="password", key=f"operation_key_{operation_id}_{scope}_{epoch}")
            env_name = connection.get("api_key_env")
            env_values = dotenv_values(project.project_dir / ".env")
            key = supplied or ((os.getenv(env_name) or env_values.get(env_name)) if env_name else None) or _vault_key(st, connection.get("provider"), connection.get("base_url"))
            consent = st.checkbox("Continue requests to this saved connection. Provider charges may apply.", key=f"operation_consent_{operation_id}_{status}_{scope}_{epoch}")
            ready = True
            if next_stage == "evaluation":
                try:
                    from chameleon.core.experiment import validate_review_bindings
                    data = validate_review_bindings(kernel.validate_variants(project, kernel.load_variants(project)), strict=True)
                    ready = data.semantic_review.isin(["approved", "baseline"]).all()
                except (*_MEDIA_ERRORS, AttributeError):
                    ready = False
                if not ready:
                    st.warning("Approve every generated variant before evaluation can continue.")
            if st.button("Continue operation", type="primary", key=f"operation_continue_{project.config.project_name}", disabled=not consent or not ready):
                try:
                    continue_operation(kernel, project, operation_id, stage=next_stage, api_key=key)
                    st.rerun()
                except (ValueError, OSError) as exc:
                    st.error(str(exc))
    def mount():
        nonlocal initial_render
        render()
        initial_render = False

    if defer:
        return mount
    mount()


def main():
    import pandas as pd
    import streamlit as st

    from chameleon.core.project import list_projects
    from chameleon.core.experiment import validate_review_bindings
    from chameleon.kernel import BenchmarkKernel
    from chameleon.storage import DraftStore
    from chameleon.models.providers import PROVIDER_SPECS
    from dotenv import dotenv_values

    parser = argparse.ArgumentParser()
    parser.add_argument("--projects-dir", default="Projects")
    args, _ = parser.parse_known_args()
    projects_dir = Path(args.projects_dir).expanduser().resolve()
    kernel = BenchmarkKernel(projects_dir)
    ui_providers = [p for p in PROVIDER_SPECS if p != "python"]
    st.set_page_config(page_title="Chameleon | Robustness benchmark", page_icon="🦎", layout="wide")
    if st.session_state.pop("_clear_launch_credentials_pending", False):
        _clear_launch_credentials(st)
    draft_store = DraftStore(projects_dir)
    _initialize_draft(st, draft_store)
    st.title("🦎 Chameleon")
    st.markdown("**Same task. Controlled changes. How well does your model hold up?**")
    st.caption("Fixed correct answers • Multiple choice or reference answers • Question and asset distortions • μ = 0 to 1")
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
        _credential_controls(st, projects_dir, ui_providers)
    project = kernel.load_project(selection) if selection in projects else None
    settings = kernel.get_settings(project) if project is not None else None
    restore = st.session_state.pop("restore_run_connection", None)
    if restore and project is not None and restore.get("project") == selection:
        try:
            _clear_launch_credentials(st)
            restore_record = kernel.run_status(project, restore["run_id"])
            connection = _saved_run_connection(restore_record)
            if not connection.get("provider") or not connection.get("model"):
                raise ValueError("The selected run has no saved model connection.")
            generation_restore = restore_record.get("kind") == "generation"
            epoch_key = f"credential_epoch_{selection}_{'generator' if generation_restore else 'target'}"
            st.session_state[epoch_key] = int(st.session_state.get(epoch_key, 0)) + 1
            for key in list(st.session_state):
                prefixes = (f"generator_key_{selection}_", f"generation_consent_{selection}_") if generation_restore else (f"target_key_{selection}_", f"evaluation_consent_{selection}_")
                if key.startswith(prefixes):
                    # Deleting a mounted widget's state allows the browser to
                    # restore its old value. Explicit values reset both sides.
                    st.session_state[key] = "" if key.startswith(prefixes[0]) else False
            st.session_state[f"generator_provider_{selection}" if generation_restore else f"provider_{selection}"] = connection["provider"]
            role = "generator" if generation_restore else "target"
            st.session_state[f"{role}_model_{selection}_{connection['provider']}"] = connection["model"]
            if connection.get("base_url"):
                st.session_state[f"{role}_url_{selection}"] = connection["base_url"]
            st.session_state[f"restored_{'generator_' if generation_restore else ''}connection_{selection}"] = connection
            st.session_state["generator_connection_loaded" if generation_restore else "run_connection_loaded"] = True
        except _RUN_READ_ERRORS:
            st.error("The saved connection could not be restored. Check the selected run in Results.")
    question_count = None
    if settings is not None:
        st.info(f"**{settings['modality']}** · {len(settings['levels']) - 1:,} nonzero μ levels + baseline · "
                f"N = {settings['variants']:,} variant(s) per question per nonzero μ · {settings['axis']} changes · "
                f"Target: {settings['target']['provider']} / {settings['target']['model']}")
        st.caption("The Settings tab shows and edits the same saved experiment used by the CLI.")
        with st.expander("Saved μ values"):
            st.code(", ".join(format_mu(value) for value in settings["levels"]), language=None)
        try:
            from chameleon.core.datasets import load_project_questions
            question_count = len(load_project_questions(project))
            _request_plan(st, question_count, settings["levels"], settings["variants"])
        except (ValueError, OSError) as exc:
            st.warning(f"The request plan cannot be calculated from this project's source questions: {exc}")
    if project is not None:
        # Reserve the top position, but let actions that start or resume work
        # rerun the page before emitting any obsolete password/consent widgets.
        operation_slot = st.container()
        mount_operation = _operation_panel(st, kernel, project, defer=True)
    create_tab, settings_tab, review_tab, run_tab, report_tab, history_tab = st.tabs([
        "1 · Questions", "Settings · μ & models", "2 · Distortion & review", "3 · Evaluate", "4 · Results", "Runs & activity"
    ])

    with create_tab:
        st.subheader("Create your benchmark")
        st.write("Add your questions, verify model connections, review the complete plan, then launch. Saving a project alone makes no model request.")
        if project is not None:
            st.success(f"{project.config.project_name} is selected. Continue in Distortion & review to generate variants, or create another project below.")
        if st.session_state.get("setup_completion_notice"):
            st.warning(st.session_state.pop("setup_completion_notice"))
        draft_status = st.empty()
        def show_draft_status():
            if st.session_state.get("_draft_updated"):
                draft_status.info(f"Setup draft {'restored' if st.session_state.get('_draft_restored') else 'saved'} locally · {st.session_state['_draft_updated']}. Questions, uploaded assets and setup choices survive a browser or server restart. API keys are excluded.")
        show_draft_status()
        if st.session_state.get("_draft_error"):
            st.error("Setup draft needs attention: " + st.session_state["_draft_error"])
            if st.button("Reload saved setup draft", key="draft_reload"):
                st.session_state["_reset_setup"] = True
                st.rerun()
        if st.button("Discard saved setup draft", key="draft_discard", disabled=not (st.session_state.get("_draft_revision") or st.session_state.get("_draft_error"))):
            try:
                draft_store.clear()
                st.session_state["_reset_setup"] = True
                st.rerun()
            except (ValueError, OSError) as exc:
                st.error("The saved draft could not be discarded safely. " + str(exc))
        mode = st.radio("Setup mode", ["Guided setup", "All settings"], horizontal=True, key="setup_mode")
        guided = mode == "Guided setup"
        step = int(st.session_state.get("setup_step", 0))
        steps = ["Questions and modality", "Model connections", "Experiment settings", "Review and launch"]
        if guided:
            st.progress((step + 1) / len(steps), text=f"Step {step + 1} of 4 · {steps[step]}")
            st.caption("Use Back and Continue to move through setup. Drafts save locally as you edit, including uploaded questions and assets.")
        modules = {module["id"]: module for module in kernel.list_modules()}
        frame, uploaded, assets, data_error = None, None, [], None
        with st.expander("1 · Questions and modality", expanded=not guided or step == 0):
            modality_names = ["text", *[name for name in modules if name != "text"]]
            modality = st.selectbox("Modality", modality_names, format_func=lambda name: modules[name]["title"], key="new_modality")
            st.caption(modules[modality]["description"])
            name = st.text_input("Project name", "my_benchmark", key="new_project_name")
            template = 'question_id,subject,question,answer_options,correct_answer\nmath_1,Math,What is 2 plus 2?,"{""A"":""3"",""B"":""4""}",B\n'
            if modality != "text":
                suffix = {"image": "png", "audio": "wav", "video": "mp4", "time_series": "csv", "sensor": "csv"}[modality]
                template = ('question_id,subject,question,answer_options,correct_answer,asset_path,invariants\n'
                            f'item_1,My domain,Replace with your question,"{{""A"":""First answer"",""B"":""Second answer""}}",A,asset.{suffix},Describe what the distortion must preserve\n')
            st.download_button("Download CSV template", template, "questions.csv", "text/csv", on_click="ignore")
            setup_epoch = st.session_state.get("_setup_epoch", 0)
            method_key = f"setup_input_method_reset{setup_epoch}" if setup_epoch else "setup_input_method"
            methods = ["Upload CSV", "Paste CSV", "Build questions manually"]
            input_method = st.radio("Add questions", methods, horizontal=True, key=method_key,
                index=methods.index(st.session_state.get("setup_input_method", "Upload CSV")))
            if setup_epoch:
                st.session_state["setup_input_method"] = input_method
            if input_method == "Upload CSV":
                uploaded = st.file_uploader("Questions CSV", type=["csv"], key=f"setup_questions_upload_{setup_epoch}_{st.session_state.get('_questions_upload_epoch', 0)}")
                saved_questions = _draft_uploads(st, "questions")
                if uploaded is None and saved_questions:
                    uploaded = saved_questions[0]
                    st.caption("Using saved questions file: " + uploaded.name)
                    if st.button("Remove saved questions file", key="draft_remove_questions"):
                        st.session_state["_draft_files"] = [item for item in st.session_state["_draft_files"] if item["slot"] != "questions"]
                        st.session_state["_questions_upload_epoch"] = st.session_state.get("_questions_upload_epoch", 0) + 1
                        st.rerun()
            elif input_method == "Paste CSV":
                pasted_key = f"questions_csv_reset{setup_epoch}" if setup_epoch else "questions_csv"
                pasted = st.text_area("Paste your questions CSV", value=st.session_state.get("questions_csv", ""), height=180, key=pasted_key,
                    help="Use the template columns. A connection check can send a sample input to the selected endpoint before generation or evaluation.")
                if setup_epoch:
                    st.session_state["questions_csv"] = pasted
                uploaded = io.StringIO(pasted) if pasted.strip() else None
            else:
                frame = _question_builder(st, modality)
            assets = st.file_uploader("Assets referenced by asset_path (files or ZIP)", accept_multiple_files=True,
                key=f"new_assets_{modality}_{setup_epoch}_{st.session_state.get('_assets_upload_epoch', 0)}", help="Paths in the CSV must match uploaded file names or relative paths inside the ZIP.") if modality != "text" else []
            if modality != "text" and not assets:
                assets = _draft_uploads(st, "assets")
                if assets:
                    st.caption("Using saved assets: " + ", ".join(item.name for item in assets))
                    if st.button("Remove saved assets", key="draft_remove_assets"):
                        st.session_state["_draft_files"] = [item for item in st.session_state["_draft_files"] if item["slot"] != "assets"]
                        st.session_state["_assets_upload_epoch"] = st.session_state.get("_assets_upload_epoch", 0) + 1
                        st.rerun()
            if uploaded is not None:
                try:
                    frame = _read_questions_csv(kernel, uploaded, modality)
                    st.dataframe(frame, hide_index=True, use_container_width=True)
                except (ValueError, OSError) as exc:
                    data_error = str(exc)
                    frame = None
                    st.error(data_error)
            elif frame is None:
                st.info("Upload or paste a CSV, or build your questions one at a time.")
            if frame is not None:
                from chameleon.core.datasets import questions_document
                document = questions_document(frame)
                with st.expander("Structured questions preview", expanded=True):
                    st.json(document, expanded=2)
                    st.download_button("Download structured questions", json.dumps(document, indent=2, ensure_ascii=False),
                        "questions.json", "application/json", key="setup_questions_json", on_click="ignore")

        with st.expander("2 · Model connections", expanded=not guided or step == 1):
            from chameleon.preflight import media_preset_model, media_server_command, validate_media_connection
            st.caption("Choose your target model and the model that rewrites question wording. Save API keys in the encrypted sidebar vault, enter them later for one session, or use environment variables. Setup drafts never contain secret values.")
            create_provider = st.selectbox("Target provider", ui_providers, format_func=lambda p: PROVIDER_SPECS[p]["label"], key="create_provider")
            local_preset = None
            if create_provider == "openai-compatible":
                local_preset = _local_server_controls(st, "target", "create_url", modality)
            create_url = st.text_input("Target API base URL", "http://localhost:1234/v1", key="create_url") if create_provider == "openai-compatible" else None
            model = st.text_input("Target model name", key=f"create_model_{create_provider}", help="Use the exact model ID served by your provider or local server.")
            same_generator = st.checkbox("Use the target connection for generation", value=True, key="create_same_generator")
            if same_generator:
                new_generator = {"provider": create_provider, "model": model, "base_url": create_url}
                if local_preset == "media":
                    st.caption("Asset-only transformations run locally without a generator. Uncheck this box to use a separate model for paraphrasing.")
                else:
                    st.caption("Generation and evaluation use the same connection. You can choose a separate generator here or change either connection later in Settings.")
            else:
                generator_provider_new = st.selectbox("Generator provider", ui_providers, format_func=lambda p: PROVIDER_SPECS[p]["label"], key="create_generator_provider")
                generator_model_new = st.text_input("Generator model name", key=f"create_generator_model_{generator_provider_new}")
                if generator_provider_new == "openai-compatible":
                    _local_server_controls(st, "generator", "create_generator_url")
                generator_url_new = st.text_input("Generator API base URL", "http://localhost:1234/v1", key="create_generator_url") if generator_provider_new == "openai-compatible" else None
                new_generator = {"provider": generator_provider_new, "model": generator_model_new, "base_url": generator_url_new}
            connection_error = None
            try:
                from chameleon.core.experiment import normalize_connection
                new_target = normalize_connection({"provider": create_provider, "model": model, "base_url": create_url})
                if local_preset == "media":
                    media_preset_model(modality, model, create_url)
                    st.code('python -m pip install "chameleon-eval[ui,local-media]"\n' + media_server_command(modality, create_url), language="bash")
                validate_media_connection(new_target, modality, frame.question_type if frame is not None else ())
                new_generator = normalize_connection(new_generator, generator=True)
            except ValueError as exc:
                connection_error = str(exc)
                new_target = {"provider": create_provider, "model": model, "base_url": create_url}
                if not guided or step == 1:
                    st.info(connection_error)
            if modality != "text":
                from chameleon.models.multimodal import provider_capabilities
                capability = provider_capabilities(create_provider)[modality]
                (st.info if capability["supported"] else st.warning)(capability["note"])
                if not capability["supported"]:
                    connection_error = capability["note"]

        with st.expander("3 · Experiment settings", expanded=not guided or step == 2):
            levels, mu_generation, experiment, design_error = None, None, None, None
            try:
                levels, mu_generation = _mu_controls(st, "new")
                experiment = _experiment_controls(st, modality, "new")
                if not connection_error and experiment["axis"] != "media":
                    validate_media_connection(new_generator, "text")
            except (ValueError, KeyError) as exc:
                design_error = str(exc)
                experiment = None
                st.error(design_error)
            from chameleon.core.design import DEFAULT_VARIANTS
            # Preserve actual edits and older drafts, even if N is explicitly 10.
            edited_n = st.session_state.setdefault("new_variants_edited", "new_variants" in st.session_state)
            default_n = 1 if local_preset == "media" else DEFAULT_VARIANTS
            if not edited_n and st.session_state.get("new_variants") != default_n:
                st.session_state["new_variants"] = default_n

            def mark_variants_edited():
                st.session_state["new_variants_edited"] = True

            variants = st.number_input("Variants per question per nonzero μ (N)", min_value=1, step=1,
                                       key="new_variants", on_change=mark_variants_edited)
            if local_preset == "media":
                st.caption("Start with N=1. Similar strengths can produce identical pixels or audio samples. Chameleon rejects duplicate variants.")
            st.caption("μ=0 is the unchanged baseline. Higher μ asks for a stronger change under the selected transform.")
            with st.expander("Scoring settings", expanded=True):
                new_scoring = _scoring_controls(st, "new_scoring", new_project=True)
            if frame is not None and levels is not None:
                _request_plan(st, len(frame), levels, variants)
            if experiment and experiment["axis"] == "media":
                st.info("Asset-only transforms run locally. The generator connection is saved for future wording experiments but is not called for this design.")

        def validate_setup_data():
            if frame is None:
                raise ValueError(data_error or "Upload or paste a valid questions CSV before continuing.")
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
                raise ValueError("Project name must start with a letter or number and contain only letters, numbers, underscores or hyphens.")
            if (projects_dir / name).exists():
                raise ValueError("That project name already exists. Choose a new name or select the existing project in the sidebar.")
            if modality != "text":
                with tempfile.TemporaryDirectory(prefix="chameleon-check-upload-") as directory:
                    staged = stage_uploaded_assets(frame, assets, directory)
                    kernel.validate_input(staged, modality=modality)

        with st.expander("4 · Review and launch", expanded=not guided or step == 3):
            launch_ready, launch_consent = False, False
            setup_estimate, setup_generation_key = None, None
            target_receipt, generator_receipt = None, None
            if frame is None or levels is None or experiment is None or connection_error:
                st.info("Complete the questions, model connections and experiment settings to see the final plan.")
            else:
                plan = _request_plan(st, len(frame), levels, variants)
                st.write(f"**{name}** · {modules[modality]['title']} · {len(frame):,} questions · {len(levels) - 1:,} nonzero μ levels · N={variants:,}")
                st.write(f"Target: **{new_target['provider']} / {new_target['model']}** · Generator: **{new_generator['provider']} / {new_generator['model']}**")
                st.caption(f"Scoring: {new_scoring['aggregation']} · μ weights: {new_scoring['weighting']} · answer matching: {new_scoring['answer_policy']}.")
                generation_count = 0 if experiment["axis"] == "media" else plan["distorted_requests"]
                st.caption(f"{generation_count:,} wording variants to generate; generator retries can add requests. {plan['target_requests']:,} target responses per model. Semantic review is required before evaluation.")
                st.subheader("Questions and answers")
                st.caption("Check every question and answer key before launching. The target receives the questions and any choices, without the answer key.")
                st.dataframe(_launch_questions(document), hide_index=True, use_container_width=True)
                full_settings = {"modality": modality, **experiment, "levels": levels, "variants": int(variants),
                    "mu_generation": mu_generation, "scoring": new_scoring, "target": new_target, "generator": new_generator}
                preview = {"question_count": len(frame), "settings": full_settings}
                full_plan = {"project": name, **preview, "questions": document,
                    "review_policy": "Every generated variant requires semantic review before evaluation."}
                with st.expander("Complete configuration and questions", expanded=True):
                    st.json(full_plan, expanded=2)
                    # The bytes already describe the displayed plan. A download
                    # should not trigger another render while Chromium fetches it.
                    st.download_button("Download launch configuration", json.dumps(full_plan, indent=2, ensure_ascii=False),
                        f"{name}_launch.json", "application/json", key="setup_plan_download", on_click="ignore")
                setup_estimate = _cost_calculator(st, kernel, None, create_provider, model, create_url,
                    generator_connection={key: new_generator.get(key) for key in ("provider", "model", "base_url")}, design=preview)
                asset_hashes = [{"name": item.name, "sha256": hashlib.sha256(item.getvalue()).hexdigest()} for item in assets]
                data_fingerprint = hashlib.sha256(json.dumps({"questions": document, "assets": asset_hashes, "modality": modality}, sort_keys=True).encode()).hexdigest()
                from contextlib import contextmanager
                @contextmanager
                def uploaded_sample():
                    with tempfile.TemporaryDirectory(prefix="chameleon-probe-") as directory:
                        staged = kernel.validate_input(stage_uploaded_assets(frame, assets, directory), modality=modality)
                        first = staged.iloc[0]
                        yield {"question": first.question, "choices": json.loads(first.answer_options),
                               "assets": [{"path": first.asset_path}]}
                target_checked, setup_target_key, target_receipt = _setup_connection_check(st, "target", new_target,
                    modality=modality, data_fingerprint=data_fingerprint,
                    sample_factory=uploaded_sample if modality != "text" else None)
                if generation_count == 0:
                    generator_checked = True
                    st.caption("This design transforms assets locally; no generator connection request is needed.")
                elif same_generator and modality == "text":
                    generator_checked, setup_generation_key = target_checked, setup_target_key
                    st.caption("The target check also verifies the identical text generator connection.")
                else:
                    generator_checked, setup_generation_key, generator_receipt = _setup_connection_check(st, "generator", new_generator,
                        modality="text", data_fingerprint=data_fingerprint)
                consent_signature = hashlib.sha256(json.dumps({"plan": full_plan, "estimate": setup_estimate,
                    "checks": [st.session_state.get("setup_receipt_target"), st.session_state.get("setup_receipt_generator")]}, sort_keys=True).encode()).hexdigest()[:16]
                launch_consent = st.checkbox("I reviewed this configuration, the actual connection responses, token assumptions and estimated costs. Launch generation; I will review variants before evaluation.",
                    key=f"setup_launch_consent_{consent_signature}_{st.session_state.get('_launch_credentials_epoch', 0)}")
                launch_ready = target_checked and generator_checked and setup_estimate is not None
                if setup_estimate is None:
                    st.info("Calculate the current estimate before launching. An unavailable price is shown explicitly and must be accepted as unknown.")
            st.markdown('<style>.st-key-launch_submit button {background-color:#b91c1c;color:white;min-height:3.4rem;font-size:1.2rem;font-weight:700;width:100%}</style>', unsafe_allow_html=True)
            launch_clicked = st.button("Launch benchmark", type="primary", key="launch_submit",
                disabled=not launch_ready or not launch_consent or (guided and step != 3), use_container_width=True)
            st.caption("Advanced: save the configured project without sending model requests, then generate or evaluate from its tabs.")
            submitted = st.button("Create project", key="create_submit",
                disabled=(guided and step != 3) or frame is None or levels is None or experiment is None or bool(connection_error))
            if submitted or launch_clicked:
                try:
                    validate_setup_data()
                    with tempfile.TemporaryDirectory(prefix="chameleon-upload-") as directory:
                        staged = stage_uploaded_assets(frame, assets, directory) if modality != "text" else frame
                        created = create_benchmark_project(staged, name, model, projects_dir, levels, variants,
                            create_provider, create_url, modality=modality, experiment=experiment,
                            mu_generation=mu_generation, scoring=new_scoring, generator=new_generator)
                    st.session_state["pending_project"] = created.config.project_name
                    from chameleon.preflight import save_connection_receipt
                    for role, receipt in (("target", target_receipt), ("generator", generator_receipt)):
                        if receipt is not None:
                            save_connection_receipt(created, receipt, role=role)
                    if launch_clicked:
                        from chameleon.operations import start_operation
                        start_operation(kernel, created, stage="generation", model=new_generator["model"],
                            provider=new_generator["provider"], base_url=new_generator.get("base_url"), api_key=setup_generation_key,
                            cost_estimate=setup_estimate)
                    try:
                        draft_store.clear(expected_revision=st.session_state.get("_draft_revision"))
                    except (ValueError, OSError):
                        st.session_state["setup_completion_notice"] = "Project created successfully. The saved draft changed in another session or could not be cleared, so it was retained. Reload or discard it explicitly if needed."
                    st.session_state["_reset_setup"] = True
                    st.rerun()
                except (*_MEDIA_ERRORS, zipfile.BadZipFile) as exc:
                    st.error(str(exc))
        if guided:
            previous, following = st.columns(2)
            if previous.button("Back", key="setup_back", disabled=step == 0):
                st.session_state["setup_step"] = step - 1
                _save_setup_draft(st, draft_store, uploaded, assets)
                st.rerun()
            if following.button("Continue to " + steps[min(step + 1, 3)].lower(), key="setup_next", disabled=step == 3):
                try:
                    validate_setup_data()
                    if step >= 1 and connection_error:
                        raise ValueError(connection_error)
                    if step >= 2 and (levels is None or experiment is None):
                        raise ValueError(design_error or "Complete the experiment settings before continuing.")
                    st.session_state["setup_step"] = step + 1
                    _save_setup_draft(st, draft_store, uploaded, assets)
                    st.rerun()
                except (ValueError, OSError, zipfile.BadZipFile) as exc:
                    st.error(str(exc))
        _save_setup_draft(st, draft_store, uploaded, assets)
        show_draft_status()

    with settings_tab:
        if project is None:
            st.info("Create or select a project to inspect its saved settings. Set μ and modality above when creating it.")
        else:
            st.subheader("Actual experiment settings")
            st.caption("These values are saved to the project and shared with the CLI. API key values are never stored here.")
            with st.expander("Saved settings as JSON"):
                st.json(settings)
                st.download_button("Download project configuration", json.dumps(project.configuration_document(), indent=2, ensure_ascii=False),
                    f"{selection}_configuration.json", "application/json", key=f"saved_config_download_{selection}", on_click="ignore")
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
                    generator_choices = ui_providers
                    generator_settings = _connection_settings(st, "Generator", generator_choices, settings["generator"], f"{settings_key}_generator")
                with st.expander("Target connection", expanded=True):
                    from chameleon.media.local import ENDPOINT, MODELS
                    if settings["modality"] in MODELS and st.button("Use Chameleon local media", key=f"{settings_key}_local_media"):
                        st.session_state[f"{settings_key}_target_provider"] = "openai-compatible"
                        st.session_state[f"{settings_key}_target_url"] = ENDPOINT
                        st.session_state[f"{settings_key}_target_model_openai-compatible"] = MODELS[settings["modality"]]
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
                    generator_providers = ui_providers
                    saved_generator = engine.get("vendor", "openai")
                    if saved_generator not in generator_providers:
                        saved_generator = "openai"
                    generator_provider = st.selectbox("Generator provider", generator_providers,
                        index=generator_providers.index(saved_generator),
                        format_func=lambda p: PROVIDER_SPECS[p]["label"],
                        key=f"generator_provider_{selection}")
                    initial_model = engine.get("model_name", "") if generator_provider == saved_generator else ""
                    generator = st.text_input("Distortion model", initial_model, key=f"generator_model_{selection}_{generator_provider}")
                    generator_url = st.text_input("Generator API base URL", engine.get("api_base_url") or "http://localhost:1234/v1", key=f"generator_url_{selection}") if generator_provider == "openai-compatible" else None
                    generator_env = "MISTRAL_API_KEY" if generator_provider == "mistral" else PROVIDER_SPECS[generator_provider]["api_key_env"]
                    if generator_provider == saved_generator and generator_url == engine.get("api_base_url"):
                        generator_env = engine.get("api_key_env_var") or generator_env
                    restored_generator = st.session_state.get(f"restored_generator_connection_{selection}", {})
                    if (restored_generator.get("provider"), restored_generator.get("model"), restored_generator.get("base_url")) == (generator_provider, generator, generator_url):
                        generator_env = restored_generator.get("api_key_env") or generator_env
                    generator_epoch = st.session_state.get(f"credential_epoch_{selection}_generator", 0)
                    generator_suffix = f"_reset{generator_epoch}" if generator_epoch else ""
                    generation_key = st.text_input("Generator API key", type="password", key=f"generator_key_{selection}_{generator_provider}_{generator_url}{generator_suffix}", help=f"Use {generator_env} or enter a key here." if generator_env else "Leave blank for an unauthenticated local server.")
                    generation_ok = st.checkbox("Send original question text to this generator. Provider charges may apply; review new wording before evaluation.", key=f"generation_consent_{selection}_{generator_provider}_{generator_url}_{generator}{generator_suffix}")
                    if _vault_key(st, generator_provider, generator_url):
                        st.caption("An unlocked encrypted key is available for this exact generator provider and endpoint.")
                if st.session_state.pop("generator_connection_loaded", False):
                    st.success("Saved generator connection loaded. Enable generator consent before continuing missing variants in Runs & activity.")
                def generate_selected():
                    try:
                        from chameleon.operations import start_operation
                        env_values = dotenv_values(project.project_dir / ".env")
                        key = generation_key or ((os.getenv(generator_env) or env_values.get(generator_env)) if generator_env else None) or _vault_key(st, generator_provider, generator_url)
                        return start_operation(kernel, project, stage="generation", model=generator, api_key=key,
                            provider=generator_provider, base_url=generator_url)
                    except (ValueError, ImportError, NotImplementedError) as exc:
                        st.error(str(exc))
                    except Exception:
                        st.error("Generation did not complete. Check the provider, model, and key, then retry. Existing files are retained.")
                    return None
                if st.button("Generate missing variants", disabled=not generation_ok or (not asset_only and not generator.strip())):
                    if generate_selected() is not None:
                        st.rerun()
            imported = st.file_uploader("Or import a complete variants CSV", type=["csv"], key="variants_upload")
            if imported is not None and st.button("Import variants"):
                try:
                    imported.seek(0)
                    candidate = pd.read_csv(imported, keep_default_na=False, dtype=str)
                    kernel.save_variants(project, candidate)
                    st.success("Imported. New or changed variants require review; imported approval labels are not trusted.")
                except _MEDIA_ERRORS as exc:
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
                    st.download_button("Download variants for external review", data.to_csv(index=False), "variants.csv", "text/csv", on_click="ignore")
                except (*_MEDIA_ERRORS, KeyError) as exc:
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
            restored = st.session_state.get(f"restored_connection_{selection}", {})
            if (restored.get("provider"), restored.get("model"), restored.get("base_url")) == (provider, target, base_url):
                env_name = restored.get("api_key_env") or env_name
            key_help = f"Leave blank to use {env_name}." if env_name else "Leave blank for a local server with no authentication. No ambient cloud key is forwarded."
            target_epoch = st.session_state.get(f"credential_epoch_{selection}_target", 0)
            target_suffix = f"_reset{target_epoch}" if target_epoch else ""
            target_key = st.text_input("Target API key", type="password", help=key_help, key=f"target_key_{selection}_{provider}_{base_url}{target_suffix}")
            project_env = dotenv_values(project.project_dir / ".env")
            selected_key = target_key or ((os.getenv(env_name) or project_env.get(env_name)) if env_name else None) or _vault_key(st, provider, base_url)
            if _vault_key(st, provider, base_url):
                st.caption("An unlocked encrypted key is available for this exact target provider and endpoint.")
            if st.session_state.pop("run_connection_loaded", False):
                st.success("Saved run connection loaded. Enter its key if needed and enable evaluation consent before resuming in Runs & activity.")
            compatible = True
            try:
                validate_media_connection({"provider": provider, "model": target.strip(), "base_url": base_url},
                                          settings["modality"], project=project)
            except (ValueError, OSError) as exc:
                st.warning(str(exc))
                compatible = False
            sample = None
            if settings["modality"] != "text":
                from chameleon.models.multimodal import provider_capabilities
                capability = provider_capabilities(provider)[settings["modality"]]
                compatible = compatible and capability["supported"]
                (st.info if capability["supported"] else st.warning)(capability["note"])
                try:
                    from chameleon.core.datasets import load_project_questions
                    source = load_project_questions(project).iloc[0]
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
                    from chameleon.preflight import check_connection, save_connection_receipt
                    with st.spinner("Contacting your model..."):
                        receipt = check_connection({"model": target, "provider": provider, "base_url": base_url, "api_key_env": env_name},
                            api_key=selected_key, modality=settings["modality"], sample=sample, transport=settings.get("transport"))
                        save_connection_receipt(project, receipt, role="target")
                    st.success("Connection verified: the selected model returned a text response.")
                    st.markdown("**Test message**")
                    st.code(receipt["request_message"], language=None)
                    st.markdown("**Actual model response**")
                    st.code(receipt["response"], language=None)
                    st.caption("Diagnostic usage is saved separately from benchmark usage and scores.")
                except (ValueError, ImportError) as exc:
                    st.error(str(exc))
                except Exception:
                    st.error("Connection failed. Check the model ID, API key, endpoint, and whether the server is running. No benchmark was started.")
            cost_estimate = _cost_calculator(st, kernel, project, provider, target, base_url,
                generator_connection={"provider": generator_provider, "model": generator, "base_url": generator_url})
            approved_data = None
            try:
                path = project.distorted_data_dir / "distortions_complete.csv"
                if not path.is_file():
                    raise ValueError("Generate or import variants in Distortion & review, then approve their meaning before running.")
                approved_data = validate_review_bindings(validate_reviewed_variants(project, kernel.load_variants(project)), strict=True)
                if "semantic_review" not in approved_data or not approved_data.semantic_review.isin(["approved", "baseline"]).all():
                    raise ValueError("Approve every variant in Distortion & review before running this benchmark.")
                st.info(f"Ready: {len(approved_data)} requests to {base_url or PROVIDER_SPECS[provider]['label']}")
            except _MEDIA_ERRORS as exc:
                st.warning(str(exc))
                approved_data = None
            run_ok = st.checkbox("Send the reviewed questions, answer choices, and any assets to this endpoint. Provider charges may apply.", key=f"evaluation_consent_{selection}_{provider}_{base_url}_{target}{target_suffix}")
            def evaluate_selected(resume_run_id=None):
                try:
                    from chameleon.operations import start_operation
                    return start_operation(kernel, project, stage="evaluation", model=target,
                        provider=provider, base_url=base_url, api_key=selected_key,
                        resume_run_id=resume_run_id, cost_estimate=cost_estimate)
                except (ValueError, ImportError, NotImplementedError) as exc:
                    st.error(str(exc))
                except Exception:
                    st.error("The run could not finish. Its saved request checkpoints and activity are available in Runs & activity. Fix the endpoint or model configuration before resuming; no final score is claimed for a failed run.")
                return None

            if st.button("Run benchmark", type="primary", disabled=not run_ok or approved_data is None or not compatible or not target.strip()):
                if evaluate_selected() is not None:
                    st.rerun()

    with history_tab:
        if project is None:
            st.info("Select a project to see its saved runs and activity.")
        else:
            st.subheader("Durable run history")
            st.caption("Each request is checkpointed. Resuming preserves completed answers and retries only unfinished requests. A request interrupted after transmission may have been billed even when its response was not saved.")
            if st.button("Refresh run history", key=f"history_refresh_{selection}"):
                st.rerun()
            try:
                saved_runs = kernel.list_runs(project)
                if not saved_runs:
                    st.info("No checkpointed runs yet. Generate variants or start a benchmark from Evaluate.")
                else:
                    runs_by_id = {item["id"]: item for item in saved_runs}
                    history_columns = ("id", "kind", "status", "model", "provider", "completed", "failed", "pending", "indeterminate", "total", "created_at", "updated_at")
                    st.dataframe(pd.DataFrame([{key: item.get(key) for key in history_columns} for item in saved_runs]),
                                 hide_index=True, use_container_width=True)
                    chosen_run = st.selectbox("Run history", list(runs_by_id),
                        format_func=lambda value: f"{value} · {runs_by_id[value].get('kind', 'evaluation')} · {runs_by_id[value].get('status', 'unknown')} · {runs_by_id[value].get('model', '')}",
                        key=f"history_run_{selection}")
                    record = kernel.run_status(project, chosen_run)
                    generation_run = record.get("kind") == "generation"
                    directory = _run_directory(project, record)
                    st.write(f"Status: **{record.get('status', 'unknown')}** · Created: {record.get('created_at', 'unavailable')} · Updated: {record.get('updated_at', 'unavailable')}")
                    counters = st.columns(4)
                    if generation_run:
                        counters[0].metric("Saved generated variants", f"{record.get('completed', 0):,} / {record.get('total', 0):,}")
                        counters[1].metric("Unresolved generation slots", record.get("failed", 0))
                        counters[2].metric("Generation attempts", record.get("usage_coverage", {}).get("requests", 0))
                        counters[3].metric("Pending generation slots", record.get("pending", 0))
                        st.caption("Continuing fills only missing variants or assets and creates a new generation journal. Completed wording and assets stay saved. Every new variant still needs semantic review.")
                    else:
                        counters[0].metric("Saved completed requests", f"{record.get('completed', 0):,} / {record.get('total', 0):,}")
                        counters[1].metric("Saved correct answers", record.get("correct", "Unavailable"))
                        counters[2].metric("Saved incorrect answers", record.get("incorrect", "Unavailable"))
                        counters[3].metric("Saved request errors", record.get("failed", 0))
                        st.caption(f"Pending: {record.get('pending', 0):,} · Indeterminate: {record.get('indeterminate', 0):,}. Completed responses, including invalid answer formats, are not sent again on resume.")
                    _usage_cost(st, record)
                    connection = _saved_run_connection(record)
                    local_generation = generation_run and connection.get("provider") == "local"
                    if local_generation:
                        st.caption("Saved destination: local asset transform. No model connection or API consent is required.")
                    else:
                        st.caption(f"Saved destination: {connection.get('provider', record.get('provider', 'unknown'))} / {connection.get('model', record.get('model', 'unknown'))} · {connection.get('base_url') or 'native provider endpoint'}")
                    load_col, resume_col = st.columns(2)
                    if load_col.button("Load saved run connection", key=f"history_load_{selection}", disabled=not connection or local_generation):
                        st.session_state["restore_run_connection"] = {"project": selection, "run_id": chosen_run}
                        st.rerun()
                    current_connection = (generator_provider, generator, generator_url) if generation_run else (provider, target, base_url)
                    destination_matches = (connection.get("provider"), connection.get("model"), connection.get("base_url")) == current_connection
                    if local_generation:
                        destination_matches = asset_only and record.get("configuration", {}).get("modality") == settings["modality"]
                    unfinished = sum(int(record.get(key, 0) or 0) for key in ("pending", "failed", "indeterminate"))
                    if unfinished and not generation_run:
                        partial = record.get("provisional_score_lower_bound")
                        st.metric("Saved provisional score lower bound", "Unavailable" if partial is None else f"{partial:.1f} / 100")
                        st.caption("This provisional lower bound counts unfinished responses as incorrect. It is not a completed benchmark score.")
                    resumable = bool(record.get("can_resume", unfinished > 0))
                    consent_ready = generation_ok if generation_run else run_ok
                    inputs_ready = True if generation_run else approved_data is not None and compatible
                    resume_ready = resumable and destination_matches and consent_ready and inputs_ready
                    if resumable and not destination_matches:
                        st.info("Load this run's saved connection before resuming. The provider, model and endpoint must match the original run.")
                    if resumable and not consent_ready:
                        st.info("Enable generator consent in Distortion & review before continuing." if generation_run else "Enable evaluation consent in Evaluate before resuming this run.")
                    if resume_col.button("Resume missing variants" if generation_run else "Resume unfinished requests", type="primary", key=f"history_resume_{selection}", disabled=not resume_ready):
                        outcome = generate_selected() if generation_run else evaluate_selected(resume_run_id=chosen_run)
                        if outcome is not None:
                            st.session_state[f"run_resumed_{selection}"] = True
                            st.rerun()
                    if st.session_state.pop(f"run_resumed_{selection}", False):
                        st.success("Resume started in the background. Previously completed requests are preserved. Follow live progress above.")
                    events = read_run_events(directory)
                    with st.expander("Run activity and events", expanded=True):
                        if events:
                            columns = ("timestamp", "event", "row_id", "completed", "correct", "incorrect", "failed", "pending", "indeterminate", "total")
                            event_rows = [{**event.get("snapshot", {}), **event} for event in events]
                            st.dataframe(pd.DataFrame([{key: event.get(key) for key in columns} for event in event_rows]), hide_index=True, use_container_width=True)
                            st.caption("Showing the last 200 events. The download contains the complete persisted event log.")
                            with st.expander("Event details"):
                                st.json(events, expanded=2)
                        else:
                            st.info("No persisted events are available for this run yet.")
                    event_file = _run_file(directory, "events.jsonl")
                    if event_file is not None:
                        st.download_button("Download event log", event_file.read_bytes(),
                                           f"{selection}_{chosen_run}_events.jsonl", "application/x-ndjson", key=f"history_events_{selection}", on_click="ignore")
                    st.download_button("Download run evidence", report_archive(directory), f"{selection}_{chosen_run}_evidence.zip",
                                       "application/zip", key=f"history_evidence_{selection}", on_click="ignore")
            except _RUN_READ_ERRORS:
                st.warning("Run history could not be read. Check the saved files in Results with Verify saved run.")

    with report_tab:
        if project is None:
            st.info("Select a project to explore its results.")
        else:
            reports = saved_report_paths(project.results_dir)
            if not reports:
                st.info("Run a benchmark to see results here.")
                legacy = project.results_dir / "analysis" / "EXECUTIVE_REPORT.md"
                if legacy.is_file():
                    st.markdown(legacy.read_text(encoding="utf-8"))
            else:
                chosen = st.selectbox("Saved run", reports, format_func=lambda p: str(p.parent.relative_to(project.results_dir)))
                _report_downloads(st, chosen.parent, project.config.project_name)
                _verify_saved_run(st, chosen.parent)
                _show_saved_score(st, chosen.parent)
                _show_run_accounting(st, kernel, project, chosen.parent)
                with st.expander("Complete explanation and report", expanded=True):
                    try:
                        st.markdown(chosen.read_text(encoding="utf-8"))
                    except (OSError, UnicodeDecodeError):
                        st.warning("The Markdown report could not be read. Check REPORT.md with Verify saved run.")
                # Filter interactions should only redraw the answer table. A full
                # rerun can remove transient verification results, shift the
                # widget tree and collapse the table the operator is reading.
                @st.fragment
                def answer_explorer():
                    _show_run_answers(st, chosen.parent)

                answer_explorer()
                from chameleon.comparison import comparison_panel
                comparison_panel(st, chosen, reports)

    if project is not None:
        with operation_slot:
            mount_operation()


if __name__ == "__main__":
    main()
