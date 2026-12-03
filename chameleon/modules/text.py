"""Working text benchmark module: import, paraphrase, review, evaluate, report."""

import json
import shutil
from datetime import datetime, timezone
from uuid import uuid4


class TextModule:
    module_id = "text"
    title = "Text multiple choice"
    description = "Fixed-answer questions under meaning-preserving wording changes."

    def validate_input(self, data):
        from chameleon.core.datasets import normalize_original_data
        data = normalize_original_data(data)
        if data.correct_answer.str.contains(",", regex=False).any():
            raise ValueError("The direct benchmark requires exactly one correct answer per question.")
        return data

    def create_project(
        self, data, *, name, model, projects_dir, levels, variants=1, provider="openai", base_url=None,
        experiment=None,
    ):
        from chameleon.core.project import Project
        from chameleon.core.schemas import BackendType, DistortionEngineConfig, Modality
        from chameleon.evaluation.direct import validate_endpoint
        from chameleon.models.providers import normalize_provider, PROVIDER_SPECS
        from chameleon.core.experiment import normalize_experiment

        data = self.validate_input(data)
        levels = sorted(set(levels))
        if 0.0 not in levels or len(levels) < 2:
            raise ValueError("Include the original baseline (μ=0) and at least one distorted level.")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Enter the target model name.")
        base_url = validate_endpoint(base_url)
        provider = normalize_provider(provider, base_url)
        experiment = normalize_experiment("text", experiment)
        engine = {"vendor": provider, "provider": provider, "model_name": model.strip(),
                  "api_base_url": base_url, "api_key_env_var": PROVIDER_SPECS[provider]["api_key_env"]}
        backend = {"anthropic": BackendType.ANTHROPIC, "gemini": BackendType.GOOGLE}.get(provider, BackendType.OPENAI)
        project = Project.create(
            name, Modality.TEXT, model.strip(), backend, base_dir=projects_dir,
            distortion_levels=levels, distortions_per_question=variants,
            distortion_engine=DistortionEngineConfig(**engine),
        )
        try:
            data.to_csv(project.original_data_dir / "questions.csv", index=False)
            target = {"vendor": provider, "provider": provider, "name": model.strip(), "mode": "direct"}
            if base_url is not None:
                target["base_url"] = base_url
            project.create_user_config({
                "project": {"name": name, "modality": self.module_id},
                "target_model": target,
                "experiment": experiment,
                "distortion": {"miu_values": levels, "distortions_per_question": variants,
                               "engine": engine},
            })
        except Exception:
            shutil.rmtree(project.project_dir)
            raise
        return project

    def validate_variants(self, project, data, question_ids=None):
        """Bind generated/imported rows to the project originals and design grid."""
        return self._validate_variants(project, data, question_ids)

    def validate_draft_variants(self, project, data, question_ids=None):
        """Allow unfinished rewrite slots while preserving all source anchors."""
        return self._validate_variants(project, data, question_ids, allow_incomplete=True)

    def _validate_variants(self, project, data, question_ids=None, *, allow_incomplete=False):
        from chameleon.core.datasets import load_original_files
        from chameleon.evaluation.direct import validate_benchmark_data

        data = validate_benchmark_data(data, allow_incomplete=allow_incomplete)
        originals = load_original_files(sorted(project.original_data_dir.glob("*.csv"))).set_index("question_id")
        if question_ids is not None:
            missing = set(question_ids) - set(originals.index)
            if missing:
                raise ValueError("Unknown original question IDs: " + ", ".join(sorted(missing)))
            originals = originals.loc[list(question_ids)]
        if set(data.question_id) != set(originals.index):
            raise ValueError("Variants must contain every original question, with the same question IDs.")
        for qid, rows in data.groupby("question_id", sort=False):
            original = originals.loc[qid]
            if (rows.question_text != original.question).any():
                raise ValueError(f"{qid}: the original question was changed. Edit only distorted_question.")
            if (rows.answer != original.correct_answer).any():
                raise ValueError(f"{qid}: the correct answer must remain unchanged.")
            expected = json.loads(original.answer_options)
            for options in rows.options_json:
                if (json.loads(options) if isinstance(options, str) else options) != expected:
                    raise ValueError(f"{qid}: answer choices must remain unchanged.")
            data.loc[data.question_id == qid, "subject"] = original.subject
        config = project.config.distortion_config
        if set(data.miu) != set(config.miu_values):
            raise ValueError("The variant μ levels must match the project's configured grid.")
        counts = data.loc[data.miu.ne(0)].groupby(["question_id", "miu"]).size()
        if not counts.eq(config.distortions_per_question).all():
            raise ValueError("Each nonzero μ must have the configured number of variants for every question.")
        return data

    def generate_variants(
        self, project, *, model, api_key=None, provider="mistral", base_url=None, progress_callback=None
    ):
        """Generate through a provider adapter or the resumable Mistral runner."""
        import pandas as pd
        from chameleon.core.datasets import load_original_files
        from chameleon.distortion.runner import DistortionConfig, DistortionRunner

        if provider != "mistral":
            from chameleon.distortion.generator import generate_project_variants
            from chameleon.models.providers import PROVIDER_SPECS, normalize_provider, validate_endpoint
            base_url = validate_endpoint(base_url)
            provider = normalize_provider(provider, base_url)
            result = generate_project_variants(
                project, model=model, provider=provider, api_key=api_key, base_url=base_url,
                progress_callback=progress_callback,
            )
            # Persist connection choices only after source/checkpoint validation.
            engine = {"vendor": provider, "provider": provider, "model_name": model.strip(),
                      "api_base_url": base_url, "base_url": base_url,
                      "api_key_env_var": PROVIDER_SPECS[provider]["api_key_env"],
                      "api_key_env": PROVIDER_SPECS[provider]["api_key_env"]}
            project.update_user_config({"distortion": {"engine": engine}})
            project.config.distortion_config.engine.vendor = provider
            project.config.distortion_config.engine.model_name = model.strip()
            project.config.distortion_config.engine.api_base_url = base_url
            project.config.distortion_config.engine.api_key_env_var = engine["api_key_env_var"]
            project._save_config()
            return result
        if base_url is not None:
            raise ValueError("The Mistral runner uses its fixed provider endpoint; choose an OpenAI-compatible provider for custom URLs.")
        if not api_key or not isinstance(api_key, str):
            raise ValueError("Provide the Mistral API key for this generation operation.")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Provide the distortion model name.")
        self.validate_input(load_original_files(sorted(project.original_data_dir.glob("*.csv"))))
        path = project.distorted_data_dir / "distortions_complete.csv"
        if path.exists():
            existing = pd.read_csv(path, keep_default_na=False, dtype={"question_id": str}, float_precision="round_trip")
            existing["semantic_review"] = "unreviewed"
            existing.loc[existing.miu == 0, "semantic_review"] = "baseline"
            existing.to_csv(path, index=False)
        project.update_user_config({"distortion": {"engine": {
            "vendor": provider, "provider": provider, "model_name": model.strip(),
            "api_base_url": None, "base_url": None,
            "api_key_env_var": "MISTRAL_API_KEY", "api_key_env": "MISTRAL_API_KEY",
        }}})
        project.config.distortion_config.engine.model_name = model.strip()
        project.config.distortion_config.engine.vendor = "mistral"
        project.config.distortion_config.engine.api_base_url = None
        project.config.distortion_config.engine.api_key_env_var = "MISTRAL_API_KEY"
        project._save_config()
        settings = project.config.distortion_config
        runner_config = DistortionConfig(
            project.project_dir, settings.miu_values, settings.distortions_per_question,
            model.strip(), api_key, max_retries_per_question=3,
        )
        return DistortionRunner(runner_config).run(display_progress=False)

    def evaluate(
        self, project, *, data=None, model=None, provider=None, base_url=None,
        api_key=None, answer_fn=None, progress_callback=None, require_review=True,
    ):
        import pandas as pd
        from chameleon.benchmark import write_benchmark_report
        from chameleon.evaluation.direct import evaluate_dataframe
        from chameleon.core.experiment import get_experiment_settings

        target = project.get_user_config().get("target_model", {})
        if provider is None:
            if answer_fn is not None:
                provider = "python"
            elif base_url is not None:
                provider = "openai-compatible"
            else:
                provider = target.get("provider", target.get("vendor", "openai"))
                base_url = target.get("base_url")
        model = model or target.get("name") or project.config.model_name
        if data is None:
            source = project.distorted_data_dir / "distortions_complete.csv"
            if not source.is_file():
                raise FileNotFoundError(f"Generate and review paraphrases first. Missing: {source}")
            data = pd.read_csv(source, dtype={"question_id": str}, keep_default_na=False, float_precision="round_trip")
        data = self.validate_variants(project, data)
        if require_review and not data.semantic_review.isin(["approved", "baseline"]).all():
            raise ValueError("Approve every variant before running this benchmark, or explicitly choose exploratory unreviewed evaluation.")
        results = evaluate_dataframe(
            data, model=model, provider=provider, base_url=base_url,
            api_key=api_key, answer_fn=answer_fn, progress_callback=progress_callback,
            answer_policy=get_experiment_settings(project).get("scoring", {}).get("answer_policy", "strict"),
        )
        results["benchmark_module"] = self.module_id
        results.attrs["experiment_settings"] = get_experiment_settings(project)
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
        return write_benchmark_report(results, project.results_dir / "direct" / run_id)
