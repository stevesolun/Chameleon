"""The orchestration kernel shared by the dashboard, CLI and Python API.

The kernel dispatches lifecycle operations to registered modality modules. A
module owns its input representation, generation, review checks and evaluation.
Provider credentials are passed to a single operation, never retained here.
"""

import re
from pathlib import Path
from typing import Any, Iterable, Optional, Protocol
from chameleon.operations import guarded_project_method


class BenchmarkModule(Protocol):
    module_id: str
    title: str
    description: str

    def validate_input(self, data: Any) -> Any: ...
    def create_project(self, data: Any, **kwargs) -> Any: ...
    def validate_variants(self, project: Any, data: Any, question_ids=None) -> Any: ...
    def generate_variants(self, project: Any, **kwargs) -> dict: ...
    def evaluate(self, project: Any, **kwargs) -> dict: ...


class BenchmarkKernel:
    """Coordinate registered benchmark modules without coupling callers to them.

    `modules=None` installs the executable text and media modules. An explicit
    iterable supplies a custom registry for independent plugins and isolated tests.
    """

    def __init__(self, projects_dir="Projects", modules: Optional[Iterable[BenchmarkModule]] = None):
        self.projects_dir = Path(projects_dir).expanduser().resolve()
        self._modules = {}
        if modules is None:
            from chameleon.modules.text import TextModule
            from chameleon.modules.media import MediaModule
            modules = [TextModule(), *(MediaModule(kind) for kind in ("image", "audio", "video", "time_series", "sensor"))]
        for module in modules:
            self.register_module(module)

    def register_module(self, module: BenchmarkModule, *, replace: bool = False) -> None:
        """Register an executable module, rejecting incomplete or duplicate plugins."""
        module_id = getattr(module, "module_id", "")
        if not isinstance(module_id, str) or not re.fullmatch(r"[a-z][a-z0-9_-]*", module_id):
            raise ValueError("A module needs a lowercase module_id, such as text or image.")
        if not isinstance(getattr(module, "title", None), str) or not module.title.strip():
            raise ValueError("A module needs a human-readable title.")
        if not isinstance(getattr(module, "description", None), str):
            raise ValueError("A module needs a description.")
        for method in ("validate_input", "create_project", "validate_variants", "generate_variants", "evaluate"):
            if not callable(getattr(module, method, None)):
                raise TypeError(f"Module {module_id!r} must implement {method}().")
        if module_id in self._modules and not replace:
            raise ValueError(f"Module {module_id!r} is already registered.")
        self._modules[module_id] = module

    def list_modules(self) -> list:
        """Return the actual registry used for dispatch, including added plugins."""
        return [
            {"id": key, "title": module.title, "description": module.description}
            for key, module in sorted(self._modules.items())
        ]

    def _module(self, modality):
        module_id = getattr(modality, "value", modality)
        if module_id not in self._modules:
            available = ", ".join(sorted(self._modules)) or "none"
            raise NotImplementedError(
                f"No executable module is registered for {module_id!r}. Available modules: {available}."
            )
        return self._modules[module_id]

    def load_project(self, name):
        from chameleon.core.project import Project
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
            raise ValueError("Pass a project name within this kernel's projects directory.")
        project = Project.load(self.projects_dir / name)
        self._module(project.config.modality)
        return project

    def validate_input(self, data, modality="text"):
        return self._module(modality).validate_input(data)

    def create_project(
        self, data, name, model, levels=None, variants=10, *, modality="text", provider="openai", base_url=None,
        experiment=None, mu_generation=None, scoring=None,
    ):
        from chameleon.core.experiment import normalize_experiment, validate_design
        from chameleon.core.design import parse_mu_levels, mu_generation_config, normalize_mu_generation, normalize_scoring
        if mu_generation is not None:
            mu_generation = normalize_mu_generation(mu_generation)
        requested = levels
        mu_seed = mu_generation.get("seed", 42) if mu_generation and mu_generation.get("method") == "random" else 42
        if levels is None and mu_generation:
            if mu_generation.get("method") == "random":
                requested, mu_seed = f"random:{mu_generation.get('count')}", mu_generation.get("seed", 42)
            elif mu_generation.get("method") == "range":
                requested = mu_generation.get("spec")
        levels = parse_mu_levels(requested, seed=mu_seed)
        levels, variants = validate_design(levels, variants)
        mu_generation = normalize_mu_generation(mu_generation or mu_generation_config(requested, seed=mu_seed), levels=levels)
        scoring = normalize_scoring(scoring, new_project=True)
        extra = {}
        if modality in ("text", "image", "audio", "video", "time_series", "sensor"):
            extra["experiment"] = normalize_experiment(modality, experiment)
        elif experiment is not None:
            extra["experiment"] = experiment
        module = self._module(modality)
        from chameleon.modules.text import TextModule
        from chameleon.modules.media import MediaModule
        builtin = type(module) in (TextModule, MediaModule)
        expected_path = self.projects_dir / name
        existed = expected_path.exists()
        project = module.create_project(
            data, name=name, model=model, projects_dir=self.projects_dir,
            levels=levels, variants=variants, provider=provider, base_url=base_url, **extra,
        )
        try:
            if hasattr(project, "update_user_config"):
                project.update_user_config({"scoring": scoring, "distortion": {"miu_generation": mu_generation}})
        except Exception:
            # Built-in modules reserved this new directory atomically. Do not
            # leave a loadable project with silently different scoring defaults
            # when the final settings write fails. Plugins own their storage.
            if builtin and not existed and project.project_dir == expected_path:
                import shutil
                shutil.rmtree(project.project_dir)
            raise
        return project

    def get_settings(self, project):
        from chameleon.core.experiment import get_experiment_settings
        return get_experiment_settings(project)

    @guarded_project_method
    def configure(self, project, *, levels=None, variants=None, axis=None, transform=None,
                  seed=None, parameters=None, generator=None, target=None, transport=None, reset_variants=False,
                  mu_generation=None, scoring=None):
        """Validate settings before changing files; archive drafts when design changes."""
        import shutil
        import copy
        from datetime import datetime, timezone
        from uuid import uuid4
        from chameleon.core.experiment import normalize_connection, normalize_experiment, validate_design
        from chameleon.models.multimodal import normalize_transport_settings
        from chameleon.core.design import (parse_mu_levels, mu_generation_config, normalize_mu_generation,
                                           normalize_scoring, ensure_trial_indices)

        current = self.get_settings(project)
        if mu_generation is not None:
            mu_generation = normalize_mu_generation(mu_generation)
        if scoring is not None and not isinstance(scoring, dict):
            raise ValueError("Scoring settings must be an object.")
        requested = current["levels"] if levels is None else levels
        mu_seed = mu_generation.get("seed", 42) if mu_generation and mu_generation.get("method") == "random" else 42
        if levels is None and mu_generation:
            if mu_generation.get("method") == "random":
                requested, mu_seed = f"random:{mu_generation.get('count')}", mu_generation.get("seed", 42)
            elif mu_generation.get("method") == "range":
                requested = mu_generation.get("spec")
        new_levels, new_variants = validate_design(
            parse_mu_levels(requested, seed=mu_seed),
            current["variants"] if variants is None else variants,
        )
        mu_generation = normalize_mu_generation(
            mu_generation if mu_generation is not None else
            current["mu_generation"] if levels is None else mu_generation_config(requested, seed=mu_seed),
            levels=new_levels,
        )
        scoring = normalize_scoring({**current["scoring"], **(scoring or {})})
        settings = {key: current[key] for key in ("axis", "transform", "seed", "parameters")}
        if transform is not None and transform != current["transform"] and parameters is None:
            settings["parameters"] = {}
        for key, value in {"axis": axis, "transform": transform, "seed": seed, "parameters": parameters}.items():
            if value is not None:
                settings[key] = value
        settings = normalize_experiment(current["modality"], settings)
        generator = normalize_connection(generator, current["generator"], generator=True)
        target = normalize_connection(target, current["target"])
        # Validate the combined destination and axis before archiving reviews.
        # A media classifier may be saved as an unused generator for asset-only runs.
        from chameleon.preflight import validate_media_connection
        validate_media_connection(target, current["modality"], project=project)
        if settings["axis"] != "media":
            validate_media_connection(generator, "text")
        transport = normalize_transport_settings(current["transport"] if transport is None else transport)
        changed = (new_levels != current["levels"] or new_variants != current["variants"]
                   or any(settings[k] != current[k] for k in settings))
        drafts = [path for path in project.distorted_data_dir.iterdir() if path.name != ".gitkeep"]
        if changed and drafts and not reset_variants:
            raise ValueError("Changing μ, variants or transforms requires resetting generated variants. Use reset_variants=True / --reset-variants; previous results remain available.")
        trial_update = None
        variants_path = project.distorted_data_dir / "distortions_complete.csv"
        if not changed and variants_path.is_file() and scoring["aggregation"] == "trial_median":
            existing = self.load_variants(project)
            trial_update = ensure_trial_indices(existing, previous=existing, variants=new_variants)
            from chameleon.core.experiment import validate_review_bindings
            trial_update = validate_review_bindings(trial_update)
        archive = None
        if changed and drafts:
            archive = project.project_dir / "variant_history" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8])
            archive.mkdir(parents=True)
        engine = {"vendor": generator["provider"], "provider": generator["provider"],
                  "model_name": generator["model"], "api_base_url": generator["base_url"],
                  "base_url": generator["base_url"], "api_key_env_var": generator["api_key_env"],
                  "api_key_env": generator["api_key_env"]}
        previous_config = project.get_user_config()
        updated_config = copy.deepcopy(previous_config)
        updated_config.update({"experiment": settings, "transport": transport, "scoring": scoring})
        distortion = updated_config.setdefault("distortion", {})
        distortion.update({"miu_values": new_levels, "distortions_per_question": new_variants,
                           "miu_generation": mu_generation})
        distortion["engine"] = {**distortion.get("engine", {}), **engine}
        updated_config["target_model"] = {**updated_config.get("target_model", {}),
                                         "provider": target["provider"], "vendor": target["provider"],
                                         "name": target["model"], "base_url": target["base_url"],
                                         "api_key_env": target["api_key_env"]}
        config_saved = False
        try:
            if archive is not None:
                for path in drafts:
                    shutil.move(str(path), archive / path.name)
            # Replace normalized schema objects. A recursive merge would retain
            # obsolete random seeds/range specs or parameters of an old transform.
            project.create_user_config(updated_config)
            config_saved = True
            if trial_update is not None:
                from chameleon.core.experiment import write_variants_atomic
                write_variants_atomic(variants_path, trial_update)
        except Exception:
            if config_saved:
                project.create_user_config(previous_config)
            if archive is not None:
                for path in archive.iterdir():
                    shutil.move(str(path), project.distorted_data_dir / path.name)
                archive.rmdir()
            raise
        return self.load_project(project.config.project_name)

    def load_variants(self, project):
        import pandas as pd
        path = project.distorted_data_dir / "distortions_complete.csv"
        if not path.is_file():
            raise FileNotFoundError("Generate or import variants before review or evaluation.")
        return pd.read_csv(path, keep_default_na=False, dtype={key: str for key in (
            "question_id", "distortion_id", "answer", "options_json", "question_type",
            "raw_model_answer", "target_model_answer")}, float_precision="round_trip")

    @guarded_project_method
    def save_variants(self, project, data, question_ids=None, *, allow_incomplete=False):
        """Save edits without trusting imported approvals.

        Opt into incomplete drafts to repair missing wording one slot at a
        time. This never changes the stricter review/evaluation validation.
        """
        import json
        import pandas as pd
        from chameleon.core.experiment import REVIEW_FIELDS, variant_fingerprint, validate_review_bindings, write_variants_atomic
        from chameleon.core.design import ensure_trial_indices
        path = project.distorted_data_dir / "distortions_complete.csv"
        old = self.load_variants(project) if path.is_file() else pd.DataFrame()
        settings = self.get_settings(project)
        if settings["scoring"]["aggregation"] == "trial_median" or "trial_index" in data:
            data = ensure_trial_indices(data, previous=old, variants=settings["variants"])
        if not isinstance(allow_incomplete, bool):
            raise ValueError("allow_incomplete must be a boolean.")
        if allow_incomplete:
            validate_draft = getattr(self._module(project.config.modality), "validate_draft_variants", None)
            if validate_draft is None:
                raise ValueError("This module does not support saving incomplete drafts.")
            candidate = validate_draft(project, data, question_ids)
        else:
            candidate = self.validate_variants(project, data, question_ids)
        decisions = {}
        old_groups, old_wording = set(), set()
        if not old.empty:
            for _, row in validate_review_bindings(old).iterrows():
                group = (str(row.question_id), float(row.miu))
                old_groups.add(group)
                old_wording.add((*group, str(row.distorted_question)))
                if row.semantic_review in ("approved", "rejected"):
                    decisions[variant_fingerprint(row)] = {key: row.get(key, "") for key in REVIEW_FIELDS}
        # A saved generator produced the previous stem, not a subsequent edit.
        # Match wording as well as question/level so changing a slot ID cannot
        # leave stale attribution attached to newly supplied text.
        for index, row in candidate.iterrows():
            group = (str(row.question_id), float(row.miu))
            if row.miu == 0 or group not in old_groups or (*group, str(row.distorted_question)) in old_wording:
                continue
            if "question_origin" not in candidate:
                candidate["question_origin"] = ""
            candidate.at[index, "question_origin"] = "edited_input"
            for field in ("generator_provider", "generator_model", "generation_error"):
                if field in candidate:
                    candidate.at[index, field] = ""
            if "provenance_json" in candidate and float(row.get("question_mu", 0)) > 0:
                provenance = json.loads(row.provenance_json)
                # Media validation already requires a question_rewrite record.
                # Retain transform provenance and mark the final wording as an
                # edit, without claiming that its importer was a human or LLM.
                provenance = [record for record in provenance
                              if not isinstance(record, dict) or record.get("name") != "question_rewrite"]
                provenance.append({"name": "question_rewrite", "version": "chameleon-question-edit-v1",
                                   "mu": float(row.get("question_mu", row.miu)), "method": "edited_input"})
                candidate.at[index, "provenance_json"] = json.dumps(provenance, sort_keys=True)
        for field in REVIEW_FIELDS:
            candidate[field] = "unreviewed" if field == "semantic_review" else ""
        for index, row in candidate.iterrows():
            if row.miu == 0:
                candidate.at[index, "semantic_review"] = "baseline"
            else:
                for field, value in decisions.get(variant_fingerprint(row), {}).items():
                    candidate.at[index, field] = value
        if question_ids is not None and not old.empty:
            candidate = pd.concat([old.loc[~old.question_id.isin(question_ids)], candidate], ignore_index=True)
        write_variants_atomic(path, candidate)
        return candidate

    @guarded_project_method
    def review_variants(self, project, data=None, *, reviewer, reason, approved=True,
                        question_ids=None, distortion_ids=None):
        """Record explicit review of exact rows; no other pending row is approved."""
        from datetime import datetime, timezone
        from chameleon.core.experiment import REVIEW_FIELDS, variant_fingerprint, validate_review_bindings, write_variants_atomic
        if not isinstance(reviewer, str) or not reviewer.strip() or not isinstance(reason, str) or not reason.strip():
            raise ValueError("Provide a reviewer name and a reason for the decision.")
        if not isinstance(approved, bool):
            raise ValueError("approved must be a boolean.")
        if data is not None:
            self.save_variants(project, data, question_ids=question_ids)
        frame = self.load_variants(project)
        mask = frame.miu.ne(0)
        if question_ids is not None:
            if not set(question_ids) <= set(frame.question_id):
                raise ValueError("Review selection contains unknown question IDs.")
            mask &= frame.question_id.isin(question_ids)
        if distortion_ids is not None:
            if not set(map(str, distortion_ids)) <= set(frame.distortion_id.astype(str)):
                raise ValueError("Review selection contains unknown distortion IDs.")
            mask &= frame.distortion_id.astype(str).isin(list(map(str, distortion_ids)))
        if not mask.any():
            raise ValueError("Select at least one nonbaseline variant to review.")
        selected_questions = frame.loc[mask, "question_id"].unique().tolist()
        validated = self.validate_variants(project, frame.loc[frame.question_id.isin(selected_questions)], selected_questions)
        # Copy canonical representations back before hashing, retaining other unfinished questions.
        frame = frame.loc[~frame.question_id.isin(selected_questions)]
        import pandas as pd
        frame = pd.concat([frame, validated], ignore_index=True)
        frame = validate_review_bindings(frame)
        for field in REVIEW_FIELDS:
            if field not in frame:
                frame[field] = ""
        mask = frame.question_id.isin(selected_questions) & frame.miu.ne(0)
        if distortion_ids is not None:
            mask &= frame.distortion_id.astype(str).isin(list(map(str, distortion_ids)))
        for index, row in frame.loc[mask].iterrows():
            frame.at[index, "semantic_review"] = "approved" if approved else "rejected"
            frame.at[index, "review_fingerprint"] = variant_fingerprint(row)
            frame.at[index, "reviewer"] = reviewer.strip()
            frame.at[index, "review_reason"] = reason.strip()
            frame.at[index, "reviewed_at"] = datetime.now(timezone.utc).isoformat()
        write_variants_atomic(project.distorted_data_dir / "distortions_complete.csv", frame)
        return frame

    def latest_report(self, project, run=None):
        """Return one report directory inside this project, never an arbitrary path."""
        candidates = [path.parent for path in project.results_dir.rglob("score.json")
                      if path.parent.name != "final_report" and (path.parent / "REPORT.md").is_file()]
        if run is not None:
            if not isinstance(run, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run):
                raise ValueError("Pass a saved run name, not a filesystem path.")
            candidates = [path for path in candidates if path.name == run]
        if not candidates:
            raise FileNotFoundError("No saved benchmark report found. Run an evaluation first.")
        return max(candidates, key=lambda path: (path / "score.json").stat().st_mtime_ns)

    def validate_variants(self, project, data, question_ids=None):
        return self._module(project.config.modality).validate_variants(project, data, question_ids)

    @guarded_project_method
    def generate_variants(
        self, project, model=None, api_key=None, *, provider=None, base_url=None,
        progress_callback=None, event_callback=None,
    ):
        if hasattr(project, "get_user_config"):
            saved = self.get_settings(project)["generator"]
            model = model or saved["model"]
            if provider is None:
                provider, base_url = saved["provider"], base_url or saved["base_url"]
        else:
            model, provider = model or "mistral-small-latest", provider or "mistral"
        return self._module(project.config.modality).generate_variants(
            project, model=model, api_key=api_key, provider=provider, base_url=base_url,
            progress_callback=progress_callback, **({"event_callback": event_callback} if event_callback is not None else {}),
        )

    @guarded_project_method
    def evaluate(
        self, project, data=None, model=None, *, provider=None, base_url=None,
        api_key=None, answer_fn=None, progress_callback=None, require_review=True,
        resume_run_id=None, event_callback=None, cost_estimate=None,
    ):
        """Evaluate one registered module and save an auditable, isolated run.

        The dashboard requires approved variants. Explicit programmatic callers
        may set `require_review=False` for exploratory work; the score report still
        exposes the review coverage and its interpretation limits.
        """
        if hasattr(project, "get_user_config"):
            from chameleon.core.experiment import validate_review_bindings
            data = self.load_variants(project) if data is None else data
            if self.get_settings(project)["scoring"]["aggregation"] == "trial_median" and "trial_index" not in data:
                raise ValueError("Save or import variants through the kernel before evaluation so trial_index assignments are persisted and reviewed.")
            data = validate_review_bindings(self.validate_variants(project, data), strict=require_review)
        return self._module(project.config.modality).evaluate(
            project, data=data, model=model, provider=provider, base_url=base_url,
            api_key=api_key, answer_fn=answer_fn, progress_callback=progress_callback,
            require_review=require_review,
            **({"resume_run_id": resume_run_id} if resume_run_id is not None else {}),
            **({"event_callback": event_callback} if event_callback is not None else {}),
            **({"cost_estimate": cost_estimate} if cost_estimate is not None else {}),
        )

    def list_runs(self, project):
        from chameleon.runs import list_runs
        return list_runs(project)

    def run_status(self, project, run_id):
        from chameleon.runs import run_status
        return run_status(project, run_id)

    def run_events(self, project, run_id, limit=1000):
        from chameleon.runs import run_events
        return run_events(project, run_id, limit=limit)
