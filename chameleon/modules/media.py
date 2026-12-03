"""Executable image, audio, video, time-series and sensor benchmark modules."""

from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from uuid import uuid4

import pandas as pd

from chameleon.core.datasets import normalize_original_data
from chameleon.media.assets import local_asset, project_asset, read_variants, sha256_file
from chameleon.media.transforms import normalize_experiment, transform_asset, validate_asset

MAX_MEDIA_ATTEMPTS = 3


class MediaModule:
    def __init__(self, modality):
        if modality not in {"image", "audio", "video", "time_series", "sensor"}:
            raise ValueError("Choose an executable media modality.")
        self.module_id = modality
        self.title = {"image": "Images", "audio": "Audio", "video": "Video", "time_series": "Time series", "sensor": "Sensor data"}[modality]
        self.description = "Paired question/media/joint distortions with immutable assets and task-aware review."

    def validate_input(self, data):
        data = normalize_original_data(data)
        if data.correct_answer.str.contains(",", regex=False).any():
            raise ValueError("Media benchmarks require exactly one correct answer per question.")
        missing = {"asset_path", "invariants"} - set(data)
        if missing:
            raise ValueError("Media questions need columns: " + ", ".join(sorted(missing)))
        if data.invariants.isna().any() or data.invariants.astype(str).str.strip().eq("").any():
            raise ValueError("Write nonblank task invariants for every question, describing what its correct answer depends on.")
        data["invariants"] = data.invariants.astype(str).str.strip()
        data["asset_path"] = [str(local_asset(path)) for path in data.asset_path]
        for path in data.asset_path:
            if self.module_id == "video" and Path(path).suffix.lower() not in {".mp4", ".mov", ".webm"}:
                raise ValueError("Video assets must be MP4, MOV, or WebM files.")
        return data

    def create_project(self, data, *, name, model, projects_dir, levels, variants=1,
                       provider="openai", base_url=None, experiment=None):
        from chameleon.core.project import Project
        from chameleon.core.schemas import BackendType, DistortionEngineConfig, Modality
        from chameleon.models.providers import PROVIDER_SPECS, normalize_provider, validate_endpoint

        data = self.validate_input(data)
        settings = normalize_experiment(self.module_id, experiment)
        levels = sorted(set(levels))
        if len(levels) < 2 or levels[0] != 0:
            raise ValueError("Include baseline μ=0 and at least one nonzero level.")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Enter the exact target model ID.")
        base_url = validate_endpoint(base_url)
        provider = normalize_provider(provider, base_url)
        if provider == "python":
            key_env = None
        else:
            key_env = PROVIDER_SPECS[provider]["api_key_env"]
        for path in data.asset_path:
            validate_asset(path, self.module_id, settings["parameters"])
        backend = {"anthropic": BackendType.ANTHROPIC, "gemini": BackendType.GOOGLE}.get(provider, BackendType.OPENAI)
        engine = DistortionEngineConfig(vendor=provider, model_name=model.strip(), api_base_url=base_url, api_key_env_var=key_env)
        project = Project.create(name, Modality(self.module_id), model.strip(), backend,
                                 base_dir=projects_dir, distortion_levels=levels,
                                 distortions_per_question=variants, distortion_engine=engine)
        try:
            assets_dir = project.original_data_dir / "assets"
            assets_dir.mkdir()
            copied = data.copy()
            paths, hashes = [], []
            for path in data.asset_path:
                digest = sha256_file(path)
                destination = assets_dir / (digest + Path(path).suffix.lower())
                if not destination.exists():
                    shutil.copyfile(path, destination)
                paths.append(destination.relative_to(project.project_dir).as_posix())
                hashes.append(digest)
            copied["asset_path"], copied["asset_sha256"] = paths, hashes
            copied.to_csv(project.original_data_dir / "questions.csv", index=False)
            project.create_user_config({
                "project": {"name": name, "modality": self.module_id},
                "target_model": {"vendor": provider, "provider": provider, "name": model.strip(), "mode": "direct", "base_url": base_url, "api_key_env": key_env},
                "distortion": {"miu_values": levels, "distortions_per_question": variants,
                               "engine": {"vendor": provider, "provider": provider, "model_name": model.strip(),
                                          "api_base_url": base_url, "base_url": base_url, "api_key_env_var": key_env, "api_key_env": key_env}},
                "experiment": settings,
            })
        except Exception:
            shutil.rmtree(project.project_dir)
            raise
        return project

    def _originals(self, project):
        data = normalize_original_data(pd.read_csv(project.original_data_dir / "questions.csv", dtype=str, keep_default_na=False))
        if not {"asset_path", "asset_sha256", "invariants"} <= set(data):
            raise ValueError("Media project originals are missing asset hashes or task invariants.")
        for row in data.itertuples(index=False):
            project_asset(project, row.asset_path, row.asset_sha256)
        return data

    def _settings(self, project):
        return normalize_experiment(self.module_id, project.get_user_config().get("experiment"))

    def _new_rows(self, project, originals, settings):
        rows = []
        for question in originals.itertuples(index=False):
            for level in project.config.distortion_config.miu_values:
                for slot in range(project.config.distortion_config.distortions_per_question if level else 1):
                    question_mu = level if settings["axis"] in {"question", "joint"} else 0.0
                    media_mu = level if settings["axis"] in {"media", "joint"} else 0.0
                    rows.append({
                        "question_id": question.question_id, "subject": question.subject,
                        "question_text": question.question, "distorted_question": question.question if not question_mu else "",
                        "options_json": question.answer_options, "answer": question.correct_answer,
                        "distortion_id": f"{question.question_id}_d{slot}_m{float(level)!r}", "miu": level,
                        "trial_index": slot + 1 if level else 0,
                        "trial_index_source": "generated_slot_v1",
                        "question_mu": question_mu, "media_mu": media_mu,
                        "axis": settings["axis"] if level else "baseline", "modality": self.module_id,
                        "benchmark_module": self.module_id, "invariants": question.invariants,
                        "original_asset_path": question.asset_path, "original_asset_sha256": question.asset_sha256,
                        "asset_path": question.asset_path if not media_mu else "", "asset_sha256": question.asset_sha256 if not media_mu else "",
                        "transform": settings["transform"] if media_mu else "none",
                        "provenance_json": "[]", "semantic_review": "unreviewed" if level else "baseline",
                        "generation_error": "",
                    })
        return pd.DataFrame(rows)

    def _validate_anchors(self, project, data, question_ids=None):
        originals = self._originals(project).set_index("question_id")
        if question_ids is not None:
            if set(question_ids) - set(originals.index):
                raise ValueError("Unknown original question IDs.")
            originals = originals.loc[list(question_ids)]
        required = {"question_id", "question_text", "options_json", "answer", "distortion_id", "miu", "question_mu", "media_mu", "axis", "modality", "invariants", "original_asset_path", "original_asset_sha256", "asset_path", "asset_sha256", "transform", "provenance_json"}
        if required - set(data):
            raise ValueError("Media variants are missing columns: " + ", ".join(sorted(required - set(data))))
        if set(data.question_id) != set(originals.index):
            raise ValueError("Media variants must contain exactly the project question IDs.")
        settings = self._settings(project)
        expected_levels = set(project.config.distortion_config.miu_values)
        if set(data.miu) != expected_levels:
            raise ValueError("Variant μ levels must match the project's configured grid.")
        for qid, group in data.groupby("question_id", sort=False):
            original = originals.loc[qid]
            if set(group.miu) != expected_levels:
                raise ValueError(f"{qid}: missing configured μ levels.")
            for level, at_level in group.groupby("miu"):
                expected_count = project.config.distortion_config.distortions_per_question if level else 1
                if len(at_level) != expected_count:
                    raise ValueError(f"{qid}: unexpected variant count at μ={level}.")
            for column, expected in {"question_text": original.question, "answer": original.correct_answer,
                                     "original_asset_path": original.asset_path, "original_asset_sha256": original.asset_sha256,
                                     "invariants": original.invariants, "modality": self.module_id}.items():
                if not group[column].eq(expected).all():
                    raise ValueError(f"{qid}: {column} must remain unchanged.")
            if any(json.loads(value) != json.loads(original.answer_options) for value in group.options_json):
                raise ValueError(f"{qid}: answer choices must remain unchanged.")
            for _, row in group.iterrows():
                expected_axis = settings["axis"] if row.miu else "baseline"
                expected_question_mu = row.miu if expected_axis in {"question", "joint"} else 0
                expected_media_mu = row.miu if expected_axis in {"media", "joint"} else 0
                if row.axis != expected_axis or float(row.question_mu) != expected_question_mu or float(row.media_mu) != expected_media_mu:
                    raise ValueError(f"{qid}: axis and strengths must match the configured experiment.")
                if row["transform"] != (settings["transform"] if expected_media_mu else "none"):
                    raise ValueError(f"{qid}: transform must match the configured experiment.")
            data.loc[group.index, "subject"] = original.subject
        return data

    def validate_variants(self, project, data, question_ids=None):
        return self._validate_variants(project, data, question_ids)

    def validate_draft_variants(self, project, data, question_ids=None):
        """Permit missing generated components while retaining every fixed anchor.

        This is solely for incremental editing. Reviews and evaluation continue
        to require complete wording, assets and their provenance.
        """
        return self._validate_variants(project, data, question_ids, allow_incomplete=True)

    def _validate_variants(self, project, data, question_ids=None, *, allow_incomplete=False):
        from chameleon.evaluation.direct import validate_benchmark_data
        data = data.copy()
        for column in ("miu", "question_mu", "media_mu"):
            if column in data:
                try:
                    # pandas' fast string parser can round adjacent float μ
                    # values together. Python float preserves CSV round trips.
                    data[column] = data[column].map(float)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Every {column} must be a number between 0 and 1.") from exc
        data = self._validate_anchors(project, data, question_ids)
        data = validate_benchmark_data(data, allow_incomplete=allow_incomplete)
        settings = self._settings(project)
        metadata_cache = {}
        for index, row in data.iterrows():
            asset_missing = not str(row.asset_path).strip()
            hash_missing = not str(row.asset_sha256).strip()
            if asset_missing != hash_missing:
                raise ValueError("A presented asset path and SHA-256 must be supplied together.")
            if asset_missing and (not allow_incomplete or not row.media_mu):
                raise ValueError("Generate every missing media asset before reviewing or evaluating.")
            asset = None if asset_missing else project_asset(project, row.asset_path, row.asset_sha256)
            if row.media_mu and not asset_missing:
                if row.asset_sha256 == row.original_asset_sha256:
                    raise ValueError("Nonzero media μ must change the actual asset.")
            elif not row.media_mu and row.asset_sha256 != row.original_asset_sha256:
                raise ValueError("Media μ=0 must retain the original asset bytes.")
            try:
                provenance = json.loads(row.provenance_json)
            except (ValueError, TypeError) as exc:
                raise ValueError("provenance_json must be a JSON list of transform records.") from exc
            if not isinstance(provenance, list):
                raise ValueError("provenance_json must be a JSON list of transform records.")
            if row.media_mu and not asset_missing:
                matches = [record for record in provenance if isinstance(record, dict) and record.get("name") == settings["transform"]]
                if not matches or any(record.get("parameters") != settings["parameters"] or record.get("mu") != row.media_mu or record.get("experiment_seed") != settings["seed"] for record in matches):
                    raise ValueError("Saved media provenance does not match its transform settings and μ.")
            if row.question_mu and row.distorted_question and not any(isinstance(record, dict) and record.get("name") == "question_rewrite" and record.get("mu") == row.question_mu for record in provenance):
                if not allow_incomplete:
                    raise ValueError("Question rewrites need generator provenance at the correct μ.")
                # A caller repairing a previously empty slot supplied this text.
                # Do not attribute it to the model that failed to generate it.
                provenance = [record for record in provenance
                              if not isinstance(record, dict) or record.get("name") != "question_rewrite"]
                provenance.append({"name": "question_rewrite", "version": "chameleon-question-edit-v1",
                                   "mu": float(row.question_mu), "method": "edited_input"})
                data.at[index, "provenance_json"] = json.dumps(provenance, sort_keys=True)
                data.at[index, "question_origin"] = "edited_input"
            if not row.question_mu and row.distorted_question != row.question_text:
                raise ValueError("Question μ=0 must retain the original wording.")
            if asset_missing:
                continue
            # Decode metadata to reject substituted formats, truncated samples, or unreadable files.
            if row.asset_sha256 not in metadata_cache:
                metadata_cache[row.asset_sha256] = validate_asset(asset, self.module_id, settings["parameters"])
            if row.original_asset_sha256 not in metadata_cache:
                original_asset = project_asset(project, row.original_asset_path, row.original_asset_sha256)
                metadata_cache[row.original_asset_sha256] = validate_asset(original_asset, self.module_id, settings["parameters"])
            before, after = metadata_cache[row.original_asset_sha256], metadata_cache[row.asset_sha256]
            if self.module_id == "video":
                if any(before[key] != after[key] for key in ("width", "height", "frames", "audio_streams", "audio_sha256")):
                    raise ValueError("Video variants must preserve dimensions, every frame, and audio streams.")
                if row.media_mu and before["video_sha256"] == after["video_sha256"]:
                    raise ValueError("Nonzero video μ must change decoded video pixels.")
                if abs(before["duration"] - after["duration"]) > .01 or any(abs((a - before["timestamps"][0]) - (b - after["timestamps"][0])) > .001 for a, b in zip(before["timestamps"], after["timestamps"])):
                    raise ValueError("Video variants must preserve original frame timing.")
            elif before != after:
                raise ValueError("Media variants must preserve dimensions, sample layout, and the numeric time/index column.")
        return data

    def generate_variants(self, project, *, model, api_key=None, provider="openai", base_url=None, progress_callback=None):
        from chameleon.core.design import ensure_trial_indices
        from chameleon.distortion.generator import _checkpoint_version, _rewrite, _write_checkpoint
        from chameleon.models.providers import create_target_adapter, normalize_provider, PROVIDER_SPECS
        originals = self._originals(project)
        settings = self._settings(project)
        path = project.distorted_data_dir / "distortions_complete.csv"
        version = _checkpoint_version(path)
        expected = self._new_rows(project, originals, settings)
        data = expected
        if path.exists():
            data = read_variants(path)
            for col in ("miu", "question_mu", "media_mu"):
                data[col] = data[col].map(float)
            data = self._validate_anchors(project, data)
            # Keep earlier checkpoints resumable when their six-significant-
            # digit IDs were unambiguous. New slots always use exact float IDs.
            legacy_ids = {
                f"{row.distortion_id.rsplit('_m', 1)[0]}_m{row.miu:g}"
                for row in expected.itertuples(index=False)
            }
            if (set(data.distortion_id) not in (set(expected.distortion_id), legacy_ids)
                    or data.distortion_id.duplicated().any()):
                raise ValueError("Saved variant slots differ from this experiment. Import a reviewed table or reset variants before regenerating.")
            for row in data.itertuples(index=False):
                if row.asset_path:
                    project_asset(project, row.asset_path, row.asset_sha256)
        data = ensure_trial_indices(data, variants=project.config.distortion_config.distortions_per_question)
        questions_needed = data.question_mu.gt(0) & data.distorted_question.astype(str).str.strip().eq("")
        if questions_needed.any():
            if provider == "mistral":
                raise ValueError("Media question rewriting uses a shared provider adapter. Choose OpenAI, Claude, Gemini, Grok, OpenRouter, or an OpenAI-compatible server.")
            provider = normalize_provider(provider, base_url)
            connection = create_target_adapter(model=model, provider=provider, base_url=base_url, api_key=api_key)
        else:
            connection = nullcontext(None)
        total = int(data.miu.ne(0).sum())
        done, errors = 0, {}
        suffix = {"image": ".png", "audio": ".wav", "video": ".mp4", "time_series": ".csv", "sensor": ".csv"}[self.module_id]
        version = _write_checkpoint(path, data, version)
        with connection as adapter:
            for qid, group in data.groupby("question_id", sort=False):
                for level, level_rows in group.groupby("miu", sort=False):
                    if not level:
                        continue
                    used_words = set(level_rows.distorted_question.astype(str).str.strip().str.casefold()) - {""}
                    used_media = set(level_rows.asset_sha256.astype(str)) - {""}
                    for index in level_rows.index:
                        record = data.loc[index]
                        slot = int(record.trial_index) - 1
                        provenance = json.loads(record.provenance_json)
                        row_errors = []
                        try:
                            # Local transformations must not depend on whether a
                            # small generator can produce a valid paraphrase.
                            # Keep a successful asset available for inspection
                            # and wording repair even when rewriting fails.
                            if record.media_mu and not record.asset_path:
                                source = project_asset(project, record.original_asset_path, record.original_asset_sha256)
                                filename = hashlib.sha256(record.distortion_id.encode()).hexdigest()[:24] + suffix
                                for attempt in range(MAX_MEDIA_ATTEMPTS):
                                    seed_text = f"{settings['seed']}:{qid}:{slot}"
                                    if attempt:
                                        seed_text += f":retry:{attempt}"
                                    seed = int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:4], "big")
                                    destination = project.project_dir / "media_assets" / (uuid4().hex + "-" + filename)
                                    try:
                                        detail = transform_asset(source, destination, self.module_id, settings["transform"], float(level), seed, settings["parameters"])
                                    except ValueError as exc:
                                        # Quantized pixels/samples can collapse
                                        # a valid strength to a no-op. Try a
                                        # different reproducible seed, bounded.
                                        if attempt + 1 < MAX_MEDIA_ATTEMPTS and any(
                                                reason in str(exc) for reason in ("did not change", "unchanged bytes")):
                                            continue
                                        raise
                                    detail["experiment_seed"] = settings["seed"]
                                    detail["variant_attempt"] = attempt + 1
                                    digest = sha256_file(destination)
                                    if digest in used_media and settings["axis"] != "joint":
                                        destination.unlink(missing_ok=True)
                                        if attempt + 1 < MAX_MEDIA_ATTEMPTS:
                                            continue
                                        raise ValueError(f"Duplicate media variants at one μ after {MAX_MEDIA_ATTEMPTS} attempts. Reduce variant count or choose another transform.")
                                    break
                                immutable = destination.parent / (digest + suffix)
                                if immutable.exists():
                                    destination.unlink()
                                else:
                                    destination.replace(immutable)
                                destination = immutable
                                data.at[index, "asset_path"] = destination.relative_to(project.project_dir).as_posix()
                                data.at[index, "asset_sha256"] = digest
                                provenance.append(detail)
                            if data.at[index, "asset_sha256"]:
                                used_media.add(data.at[index, "asset_sha256"])
                        except (ValueError, OSError, ImportError, subprocess.SubprocessError) as exc:
                            row_errors.append(str(exc))
                            errors[type(exc).__name__] = errors.get(type(exc).__name__, 0) + 1
                        try:
                            if record.question_mu and not record.distorted_question.strip():
                                rewritten, reason = _rewrite(adapter, record.question_text, level, slot + 1, used_words)
                                if not rewritten:
                                    raise ValueError("Question rewrite failed validation: " + reason)
                                data.at[index, "distorted_question"] = rewritten
                                data.at[index, "question_origin"] = "generated"
                                used_words.add(rewritten.casefold())
                                # A draft may previously have had edited wording
                                # cleared for regeneration. Attribute this new
                                # stem only to the generator that produced it.
                                provenance = [item for item in provenance
                                              if not isinstance(item, dict) or item.get("name") != "question_rewrite"]
                                provenance.append({"name": "question_rewrite", "version": "chameleon-question-v1", "mu": float(level), "provider": provider, "model": model})
                        except (ValueError, OSError, ImportError, subprocess.SubprocessError) as exc:
                            row_errors.append(str(exc))
                            errors[type(exc).__name__] = errors.get(type(exc).__name__, 0) + 1
                        data.at[index, "generation_error"] = "; ".join(row_errors)[:300]
                        data.at[index, "provenance_json"] = json.dumps(provenance, sort_keys=True)
                        done += 1
                        if progress_callback is not None:
                            progress_callback(done, total)
                version = _write_checkpoint(path, data, version)
        if questions_needed.any():
            env_name = PROVIDER_SPECS[provider]["api_key_env"]
            project.update_user_config({"distortion": {"engine": {"vendor": provider, "provider": provider, "model_name": model,
                                                                 "api_base_url": base_url, "base_url": base_url, "api_key_env_var": env_name, "api_key_env": env_name}}})
        incomplete = int((data.distorted_question.astype(str).str.strip().eq("") | data.asset_path.astype(str).str.strip().eq("") | data.generation_error.astype(str).str.strip().ne("")).sum())
        if not incomplete:
            self.validate_variants(project, data)
        return {"status": "incomplete" if incomplete else "complete", "incomplete": incomplete, "output_file": str(path), "errors": errors}

    def evaluate(self, project, *, data=None, model=None, provider=None, base_url=None, api_key=None,
                 answer_fn=None, progress_callback=None, require_review=True):
        from chameleon.benchmark import write_benchmark_report
        from chameleon.models.answers import ANSWER_PARSER_VERSION, parse_choice
        from chameleon.models.multimodal import create_multimodal_adapter
        from chameleon.core.experiment import validate_review_bindings
        from chameleon.core.experiment import get_experiment_settings

        target = project.get_user_config().get("target_model", {})
        answer_policy = get_experiment_settings(project).get("scoring", {}).get("answer_policy", "strict")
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
            path = project.distorted_data_dir / "distortions_complete.csv"
            if not path.is_file():
                raise ValueError("Generate and review variants before evaluating the media benchmark.")
            data = read_variants(path)
        result = self.validate_variants(project, data)
        result = validate_review_bindings(result, strict=require_review)
        if result.semantic_review.eq("rejected").any() or (require_review and not result.semantic_review.isin(["approved", "baseline"]).all()):
            raise ValueError("Approve every media variant against its task invariants before running.")
        adapter = create_multimodal_adapter(model, provider=provider, modality=self.module_id, base_url=base_url, api_key=api_key, answer_fn=answer_fn,
                                           settings=project.get_user_config().get("transport"))
        records = []
        with adapter:
            # Refuse unsupported formats, oversized assets and changed bytes
            # before sending any request from this experiment.
            for asset_row in result.drop_duplicates(["asset_path", "asset_sha256"]).itertuples(index=False):
                asset = project_asset(project, asset_row.asset_path, asset_row.asset_sha256)
                adapter.validate_assets([{"path": str(asset), "sha256": asset_row.asset_sha256}])
            for index, row in result.iterrows():
                options = json.loads(row.options_json)
                asset = project_asset(project, row.asset_path, row.asset_sha256)
                record = {"target_model_name": model, "target_model_answer": "", "raw_model_answer": "", "is_correct": None,
                          "evaluation_status": "api_error", "evaluation_error": "", "answer_format_valid": None,
                          "answer_parse_status": "not_evaluated"}
                try:
                    raw = adapter(row.distorted_question, options, [{"path": str(asset), "sha256": row.asset_sha256}])
                    if not isinstance(raw, str):
                        raise TypeError("Target adapter must return a string.")
                    parsed = parse_choice(raw, options, answer_policy)
                    answer = parsed.label
                    record.update(raw_model_answer=raw, target_model_answer=answer, is_correct=answer == row.answer,
                                  evaluation_status="completed" if answer else "invalid_answer",
                                  answer_format_valid=parsed.format_compliant, answer_parse_status=parsed.status)
                except Exception as exc:
                    record["evaluation_error"] = type(exc).__name__
                records.append(record)
                if progress_callback is not None:
                    progress_callback(index + 1, len(result))
        for column in records[0]:
            result[column] = [record[column] for record in records]
        result["is_correct"] = pd.array(result.is_correct, dtype="boolean")
        result["answer_format_valid"] = pd.array(result.answer_format_valid, dtype="boolean")
        result["answer_policy"] = answer_policy
        result["answer_parser_version"] = ANSWER_PARSER_VERSION
        result["target_provider"] = adapter.metadata.get("provider", provider)
        result["adapter"] = adapter.metadata.get("adapter", "multimodal")
        result["routed_model"] = adapter.metadata.get("routed_model", model)
        result["prompt_version"] = adapter.metadata.get("prompt_version", "chameleon-multimodal-v1")
        result["generation_settings"] = adapter.metadata.get("generation_settings", "Independent multimodal requests")
        result["evaluated_at"] = datetime.now(timezone.utc).isoformat()
        result["response_source"] = "target_evaluation"
        result.attrs["run_metadata"] = {**adapter.metadata, "experiment": self._settings(project), "modality": self.module_id,
                                        "answer_policy": answer_policy, "answer_parser_version": ANSWER_PARSER_VERSION}
        from chameleon.core.experiment import get_experiment_settings
        result.attrs["experiment_settings"] = get_experiment_settings(project)
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
        return write_benchmark_report(result, project.results_dir / "direct" / run_id)
