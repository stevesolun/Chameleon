"""Offline setup commands for the standard Chameleon workflow."""

import json
import os
import re
import shlex
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from shutil import rmtree
from typing import Optional

import yaml
from dotenv import dotenv_values

from chameleon import __version__
from chameleon.cli.validators import (
    ValidationError,
    validate_integer,
    validate_miu_values,
    validate_model_name,
    validate_project_name,
)
from chameleon.core.project import Project
from chameleon.core.design import DEFAULT_VARIANTS, benchmark_plan, mu_generation_config, parse_mu_levels
from chameleon.core.schemas import BackendType, DistortionEngineConfig, Modality


DEFAULT_PROJECTS_DIR = "Projects"


def project_command(command: str, project_name: Optional[str], projects_dir: Path) -> str:
    """Format a next-step command using the same projects directory."""
    parts = ["chameleon", command]
    if project_name is not None:
        parts.extend(["--project", project_name])
    if Path(projects_dir) != Path(DEFAULT_PROJECTS_DIR):
        parts.extend(["--projects-dir", str(projects_dir)])
    return subprocess.list2cmdline(parts) if os.name == "nt" else shlex.join(parts)


def distortion_preset(name: Optional[str], *, media_server=False) -> tuple[list[float], int]:
    if name == "quick":
        return [0.0, 0.3, 0.6, 1.0], 1
    return parse_mu_levels(), 1 if media_server and name is None else DEFAULT_VARIANTS


def write_user_config(
    project: Project, vendor: str, engine: dict, *, base_url=None, mode=None,
    provider=None, api_key_env=None,
) -> None:
    """Write the configuration consumed by the live stages."""
    config = project.config
    target_model = {
        "vendor": vendor,
        "name": config.model_name,
        "backend": config.backend_type,
    }
    if mode is not None:
        target_model["mode"] = mode
    if base_url is not None:
        target_model["base_url"] = base_url
    if provider is not None:
        target_model["provider"] = provider
    if api_key_env is not None:
        target_model["api_key_env"] = api_key_env

    project.create_user_config({
        "project": {
            "name": config.project_name,
            "description": config.description,
            "modality": config.modality,
        },
        "target_model": target_model,
        "distortion": {
            "miu_values": config.distortion_config.miu_values,
            "distortions_per_question": config.distortion_config.distortions_per_question,
            "engine": engine,
        },
        "data": {f"{directory}_path": directory for directory in Project.SUBDIRS},
    })


def direct_target_settings(target, *, provider=None, base_url=None, api_key_env=None):
    """Resolve the selected destination and the name of its credential variable."""
    from chameleon.evaluation.direct import validate_endpoint
    from chameleon.models.providers import PROVIDER_SPECS, normalize_provider

    configured_url = target.get("base_url")
    try:
        configured_url = validate_endpoint(configured_url)
        configured_provider = normalize_provider(target.get("provider", "openai"), configured_url)
    except ValueError:
        if provider is None and base_url is None:
            raise
        configured_provider = None
    if base_url is None and provider in (None, configured_provider, "openai-compatible"):
        base_url = configured_url
    base_url = validate_endpoint(base_url)
    if provider is None:
        provider = "openai-compatible" if base_url is not None else configured_provider
    provider = normalize_provider(provider, base_url)
    if provider == "python":
        raise ValidationError("Use a Python answer function through the Python API.")

    # An explicit URL can repeat the saved endpoint, including a trailing slash.
    # Reuse the configured credential name only for the same normalized destination.
    if api_key_env is None and (provider, base_url) == (configured_provider, configured_url):
        api_key_env = target.get("api_key_env")
    validate_credential_variable(api_key_env)
    return provider, base_url, api_key_env or PROVIDER_SPECS[provider]["api_key_env"]


def validate_credential_variable(api_key_env):
    if api_key_env is not None and (
        not isinstance(api_key_env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", api_key_env)
    ):
        raise ValidationError("Use an environment variable name for --api-key-env.")


def project_api_key(project_path: Path, key_name: Optional[str], *, provider=None, base_url=None, vault=False) -> Optional[str]:
    env_path = project_path / Project.ENV_FILE
    api_key = (os.getenv(key_name) or "").strip() if key_name else None
    if key_name and not api_key and env_path.is_file():
        api_key = (dotenv_values(env_path).get(key_name) or "").strip()
    if api_key:
        return api_key
    if provider is not None:
        from chameleon.cli.credentials import resolve_vault_key
        api_key = resolve_vault_key(project_path.parent, provider, base_url, required=vault)
    if api_key or key_name is None:
        return api_key
    if not api_key:
        raise ValidationError(f"Set {key_name} in your environment or in {env_path}, or save the exact provider destination with chameleon keys set and use --vault.")
    return api_key


def generator_target_settings(engine, *, provider=None, base_url=None, api_key_env=None):
    """Resolve a generation connection, including native Mistral credentials."""
    configured_provider = engine.get("vendor", "mistral")
    configured_url = engine.get("api_base_url") or engine.get("base_url")
    configured_key = engine.get("api_key_env_var")
    if provider == "mistral" or (provider is None and base_url is None and configured_provider == "mistral"):
        if base_url is not None or (configured_provider == "mistral" and configured_url):
            raise ValidationError("Use --provider openai-compatible with --base-url for a custom endpoint.")
        key_name = api_key_env if api_key_env is not None else (
            configured_key if configured_provider == "mistral" else None
        )
        validate_credential_variable(key_name)
        return "mistral", None, key_name or "MISTRAL_API_KEY"

    target = {}
    if configured_provider != "mistral":
        target = {"provider": configured_provider, "base_url": configured_url, "api_key_env": configured_key}
    return direct_target_settings(target, provider=provider, base_url=base_url, api_key_env=api_key_env)


def cmd_init_noninteractive(args):
    """Validate input and create a project without prompting or calling a provider."""
    from chameleon.core.datasets import load_original_files
    from chameleon.preflight import media_preset_model, validate_media_connection

    try:
        modality = args.modality or Modality.TEXT.value
        media_server = getattr(args, "local_server", None) == "media"
        if media_server:
            args.model = media_preset_model(modality, args.model, args.base_url)
            args.axis = getattr(args, "axis", None) or "media"
            if modality == "image" and not getattr(args, "transform", None):
                args.transform = "brightness"
        required = {"--name": args.name, "--model": args.model, "--data": args.data}
        missing = [flag for flag, value in required.items() if not value]
        if missing:
            raise ValidationError(f"Provide {', '.join(missing)} with --yes. See chameleon init --help.")
        name = validate_project_name(args.name)
        model = validate_model_name(args.model)
        mode = args.evaluation_mode or "direct"
        from chameleon.cli.journeys import apply_local_preset
        args.provider, args.base_url = apply_local_preset(args.provider, args.base_url, getattr(args, "local_server", None))
        generator_preset = getattr(args, "generator_local_server", None)
        if generator_preset is not None:
            args.generator_provider, args.generator_base_url = apply_local_preset(
                getattr(args, "generator_provider", None), getattr(args, "generator_base_url", None), generator_preset)
        if mode == "batch" and modality != "text":
            raise ValidationError("Media modalities require --evaluation-mode direct. The legacy Batch path supports text only.")
        if args.backend not in (None, BackendType.OPENAI.value):
            raise ValidationError("Use --provider to select the model provider in scripted setup.")
        if mode == "batch" and (args.base_url is not None or args.provider not in (None, "openai") or args.api_key_env is not None):
            raise ValidationError("Use --evaluation-mode direct with custom providers, URLs, or key variables.")
        provider, base_url, _ = direct_target_settings(
            {}, provider=args.provider, base_url=args.base_url, api_key_env=args.api_key_env
        )
        backend_type = {
            "anthropic": BackendType.ANTHROPIC,
            "gemini": BackendType.GOOGLE,
        }.get(provider, BackendType.OPENAI)

        levels, variants = distortion_preset(args.preset, media_server=media_server)
        if args.miu is not None:
            levels = validate_miu_values(args.miu, seed=getattr(args, "mu_seed", 42))
        generation = mu_generation_config(args.miu, seed=getattr(args, "mu_seed", 42))
        if mode == "direct" and len(levels) < 2:
            raise ValidationError("Direct evaluation requires at least one nonzero μ level as well as the baseline.")
        if args.distortions_per_question is not None:
            variants = validate_integer(args.distortions_per_question, min_val=1)

        projects_dir = Path(args.projects_dir).expanduser()
        project_path = projects_dir / name
        if project_path.exists():
            raise FileExistsError(f"Project already exists at {project_path}. Choose another --name.")
        if modality == "text":
            data = load_original_files(args.data)
        else:
            from chameleon.media.assets import load_media_original_files
            data = load_media_original_files(args.data)
        if mode == "batch":
            _validate_batch_answers(data)
        if mode == "direct":
            from chameleon.kernel import BenchmarkKernel
            from chameleon.models.providers import PROVIDER_SPECS
            _validate_direct_answers(data)
            validate_media_connection({"provider": provider, "model": model, "base_url": base_url}, modality, data.question_type)
            parameters = getattr(args, "parameters", None)
            if parameters is not None:
                try:
                    parameters = json.loads(parameters)
                except (TypeError, ValueError) as exc:
                    raise ValidationError("--parameters must be a JSON object.") from exc
                if not isinstance(parameters, dict):
                    raise ValidationError("--parameters must be a JSON object.")
            experiment = {key: value for key, value in {
                "axis": getattr(args, "axis", None), "transform": getattr(args, "transform", None),
                "seed": getattr(args, "seed", None), "parameters": parameters,
            }.items() if value is not None}
            kernel = BenchmarkKernel(projects_dir)
            project = kernel.create_project(
                data, name, model, levels, variants, modality=modality,
                provider=provider, base_url=base_url, experiment=experiment, mu_generation=generation,
                scoring={key: value for key, flag in (("aggregation", "aggregation"), ("weighting", "mu_weighting"), ("answer_policy", "answer_format"))
                         if (value := getattr(args, flag, None)) is not None} or None,
            )
            try:
                target = {"provider": provider, "model": model, "base_url": base_url,
                          "api_key_env": args.api_key_env or PROVIDER_SPECS[provider]["api_key_env"]}
                generator = dict(target)
                for field in ("provider", "model", "base_url", "api_key_env"):
                    value = getattr(args, "generator_" + field, None)
                    if value is not None:
                        generator[field] = value
                if getattr(args, "generator_base_url", None) not in (None, base_url):
                    generator["api_key_env"] = getattr(args, "generator_api_key_env", None)
                if getattr(args, "generator_provider", None) not in (None, provider):
                    generator["base_url"] = getattr(args, "generator_base_url", None)
                    generator["api_key_env"] = getattr(args, "generator_api_key_env", None)
                    if getattr(args, "generator_model", None) is None:
                        raise ValidationError("Supply --generator-model when choosing a different generator provider.")
                kernel.configure(project, target=target, generator=generator)
                if args.description:
                    project.config.description = args.description
                    project._save_config()
                project = kernel.load_project(name)
            except (Exception, KeyboardInterrupt):
                rmtree(project.project_dir)
                raise
        else:
            distortion_engine = DistortionEngineConfig(api_key_env_var="MISTRAL_API_KEY")
            project = Project.create(
                name=name, modality=Modality.TEXT, model_name=model,
                backend_type=backend_type, base_dir=projects_dir, description=args.description,
                distortion_levels=levels, distortions_per_question=variants,
                distortion_engine=distortion_engine,
            )
            try:
                engine = distortion_engine.model_dump(
                    mode="json", include={"engine_type", "vendor", "model_name", "api_key_env_var"}
                )
                write_user_config(project, provider, engine, base_url=base_url, mode=mode,
                                  provider=provider, api_key_env=args.api_key_env)
                project.update_user_config({"distortion": {"miu_generation": generation}})
                data.to_csv(project.original_data_dir / "questions.csv", index=False, encoding="utf-8")
            except (Exception, KeyboardInterrupt):
                rmtree(project.project_dir)
                raise
    except (ImportError, OSError, ValueError, TypeError, subprocess.TimeoutExpired, NotImplementedError, ValidationError) as error:
        print(f"Could not create project. {error}", file=sys.stderr)
        return 1

    print(f"Created {project.project_dir}")
    print(f"Imported {len(data):,} questions into original_data/questions.csv")
    print("μ=0.0 baseline included once per question.")
    plan = benchmark_plan(len(data), levels, variants)
    planned_rows = plan["target_requests"]
    print(f"μ levels {', '.join(map(str, levels))} with N={variants} variant(s) per question per nonzero level")
    print(f"Request plan: {len(data):,} questions × (1 baseline + {len(levels) - 1:,} nonzero μ levels × N={variants:,})")
    print(f"Planned evaluation rows {planned_rows:,} (including one baseline per question)")
    if media_server:
        from chameleon.preflight import media_server_command
        print(f"Local multiple-choice target {model} at {base_url}")
        print("Start it separately with " + media_server_command(modality, base_url))
    print("\nNext steps")
    for command in ("validate", "doctor", "settings", "distort", "review"):
        print(f"  {project_command(command, name, projects_dir)}")
    print("Check that each variant preserves the correct answer. Record approval in the dashboard")
    print("or use review --approve with selected IDs, --reviewer and --reason.")
    print(f"  {project_command('ui', None, projects_dir)}")
    print("After review")
    print(f"  {project_command('evaluate', name, projects_dir)}")
    if mode == "batch":
        print(f"  {project_command('analyze', name, projects_dir)}")
    else:
        print(f"  {project_command('report', name, projects_dir)}")
    return 0


def _validate_direct_answers(data):
    multiple = data["correct_answer"].str.contains(",", regex=False)
    if "question_type" in data:
        multiple &= data["question_type"].eq("multiple_choice")
    if multiple.any():
        question_id = data.loc[multiple, "question_id"].iloc[0]
        raise ValueError(f"Question {question_id} has multiple correct choices. Direct evaluation requires one correct choice per question.")


def _validate_batch_answers(data):
    from chameleon.modules.text import validate_text_assets
    validate_text_assets(data)
    if "question_type" in data and data["question_type"].eq("reference_answer").any():
        raise ValueError("Reference-answer questions require direct evaluation. Legacy OpenAI Batch supports multiple-choice text questions only.")


def _project_input_files(project_path: Path) -> list[Path]:
    if not project_path.is_dir():
        raise FileNotFoundError(f"Project directory {project_path} does not exist. Check --project and --projects-dir.")
    original_dir = project_path / "original_data"
    canonical = original_dir / "questions.json"
    files = [canonical] if canonical.exists() else sorted(original_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"Add a canonical questions.json or questions CSV to {original_dir}.")
    return files


def cmd_validate(args):
    """Check original inputs through the registered modality module."""
    from chameleon.core.datasets import load_original_files
    from chameleon.kernel import BenchmarkKernel
    try:
        files = args.data
        modality = getattr(args, "modality", None) or "text"
        asset_root = None
        time_column = getattr(args, "time_column", None)
        if args.project is not None:
            if time_column is not None:
                raise ValueError("Use --time-column only with --data. A project uses its saved time column.")
            project_name = validate_project_name(args.project)
            kernel = BenchmarkKernel(args.projects_dir)
            project = kernel.load_project(project_name)
            files = _project_input_files(project.project_dir)
            modality = getattr(project.config.modality, "value", project.config.modality)
            asset_root = project.project_dir
        else:
            kernel = BenchmarkKernel(args.projects_dir)
        if time_column is not None and modality not in ("time_series", "sensor"):
            raise ValueError("--time-column applies only to time_series and sensor inputs.")
        if modality == "text":
            from chameleon.modules.text import validate_text_assets
            data = load_original_files(files)
            # Legacy text imports may have multiple answer labels for Batch.
            validate_text_assets(data)
        else:
            from chameleon.media.assets import load_media_original_files
            from chameleon.media.transforms import validate_asset
            data = load_media_original_files(files, asset_root=asset_root)
            parameters = {"time_column": time_column} if time_column is not None else {}
            if asset_root is not None:
                from chameleon.media.assets import project_asset
                parameters = kernel.get_settings(project)["parameters"]
                for _, row in data.iterrows():
                    project_asset(project, row.asset_path, row.get("asset_sha256"))
            data = kernel.validate_input(data, modality=modality)
            for path in data.asset_path.unique():
                validate_asset(path, modality, parameters)
    except (ImportError, OSError, ValueError, TypeError, subprocess.TimeoutExpired, NotImplementedError, ValidationError) as error:
        print(f"Input validation failed. {error}", file=sys.stderr)
        return 1
    print(f"Valid {modality} input structure for {len(data):,} questions across {len(files):,} file(s).")
    return 0


def cmd_doctor(args):
    """Report local setup and credential presence without connecting to providers."""
    from chameleon.core.datasets import load_original_files
    from chameleon.models.providers import PROVIDER_SPECS

    projects_dir = Path(args.projects_dir).expanduser().absolute()
    print(f"Chameleon {__version__} on Python {sys.version.split()[0]}")
    print(f"Projects directory {projects_dir}")

    project_env = {}
    is_demo = False
    media_only = False
    provider = "openai"
    target_key = PROVIDER_SPECS[provider]["api_key_env"]
    generator = "mistral"
    generator_key = "MISTRAL_API_KEY"
    try:
        if args.project is None:
            ancestor = next(path for path in (projects_dir, *projects_dir.parents) if path.exists())
            if not ancestor.is_dir() or not os.access(ancestor, os.W_OK | os.X_OK):
                raise ValueError(f"Choose a writable projects directory with --projects-dir. Check {ancestor}.")
            if ancestor != projects_dir:
                print("The directory will be created when you initialize a project.")
        else:
            project_name = validate_project_name(args.project)
            project_path = projects_dir / project_name
            files = _project_input_files(project_path)
            project = Project.load(project_path)
            is_demo = project.config.backend_type == BackendType.DUMMY
            user_config_path = project_path / Project.USER_CONFIG_FILE
            if not is_demo and not user_config_path.is_file():
                raise FileNotFoundError(f"Restore {Project.USER_CONFIG_FILE} in {project_path}.")
            user_config = project.get_user_config()
            if not isinstance(user_config, dict):
                raise ValueError(f"{user_config_path} must contain a YAML mapping.")
            for section in ("target_model", "distortion", "experiment"):
                if not isinstance(user_config.get(section, {}), dict):
                    raise ValueError(f"The {section} section in {user_config_path} must contain a YAML mapping.")
            target = user_config.get("target_model", {})
            engine = user_config.get("distortion", {}).get("engine", {})
            if not is_demo:
                if not isinstance(engine, dict):
                    raise ValueError(f"The distortion.engine section in {user_config_path} must contain a YAML mapping.")
                generator, _, generator_key = generator_target_settings(engine)
            modality = getattr(project.config.modality, "value", project.config.modality)
            if modality == "text":
                from chameleon.modules.text import validate_text_assets
                data = load_original_files(files)
                validate_text_assets(data)
            else:
                from chameleon.media.assets import load_media_original_files
                from chameleon.kernel import BenchmarkKernel
                media_only = user_config.get("experiment", {}).get("axis") == "media"
                data = load_media_original_files(files, asset_root=project.project_dir)
                from chameleon.media.assets import project_asset
                for _, row in data.iterrows():
                    project_asset(project, row.asset_path, row.get("asset_sha256"))
                data = BenchmarkKernel(projects_dir).validate_input(data, modality=modality)
                print(f"Modality: {modality}")
                if modality == "video":
                    from shutil import which
                    print("FFmpeg: " + ("available" if which("ffmpeg") else "missing; required for video transforms"))
            if target.get("mode") == "direct":
                _validate_direct_answers(data)
                provider, _, target_key = direct_target_settings(target)
            elif not is_demo and (target.get("provider") or target.get("vendor", "openai")) != "openai":
                raise ValueError("OpenAI Batch uses the OpenAI provider. Set target_model.mode to direct and choose a provider in config.yaml.")
            elif not is_demo:
                _validate_batch_answers(data)
            print(f"Project {project_name} has valid input structure for {len(data):,} questions.")
            env_path = project_path / Project.ENV_FILE
            if env_path.is_file():
                project_env = dotenv_values(env_path)
    except yaml.YAMLError:
        print("Local setup needs attention. Check the project's YAML files for syntax errors.", file=sys.stderr)
        return 1
    except (OSError, ValueError, TypeError, ValidationError) as error:
        print(f"Local setup needs attention. {error}", file=sys.stderr)
        return 1

    keys = []
    if not is_demo:
        generator_label = "Mistral" if generator == "mistral" else PROVIDER_SPECS[generator]["label"]
        if media_only:
            print("Asset transformations run locally. No generator credentials are needed.")
        else:
            print(f"Paraphrase provider {generator_label}")
        print(f"Target provider {PROVIDER_SPECS[provider]['label']}")
        keys = list(dict.fromkeys(key for key in (None if media_only else generator_key, target_key) if key))
        if not target_key:
            print("For a custom evaluation endpoint that requires a key, pass --api-key-env to evaluate.")
        if not media_only and not generator_key:
            print("For a custom paraphrase endpoint that requires a key, pass --api-key-env to distort.")
    for key in keys:
        configured = (os.getenv(key) or "").strip() or (project_env.get(key) or "").strip()
        print(f"{key} {'set' if configured else 'missing for live runs'}")
    from chameleon.storage import CredentialVault
    try:
        if CredentialVault(args.projects_dir).exists():
            print("Encrypted credential vault present (locked). Use --vault on live commands to unlock the exact provider destination; checks above describe environment/.env keys.")
    except (ValueError, OSError):
        print("Encrypted credential vault could not be inspected. Run keys status for details.")

    dependencies = [
        ("Analysis", ("matplotlib", "seaborn", "statsmodels", "sklearn"), "analysis"),
        ("Local interface", ("streamlit",), "ui"),
    ]
    if not is_demo:
        roles = [("Model evaluation", provider)]
        if not media_only:
            roles.append(("Paraphrase generation", generator))
        for role, selected in roles:
            if PROVIDER_SPECS[selected]["adapter"] == "litellm":
                module, extra = "litellm", "providers"
            else:
                module, extra = "openai", "openai"
            dependencies.append((role, (module,), extra))
    for label, modules, extra in dependencies:
        missing = [module for module in modules if find_spec(module) is None]
        if missing:
            print(f"{label} dependencies missing ({', '.join(missing)}). Install chameleon-eval[{extra}].")
        else:
            print(f"{label} dependencies found")

    print("Local checks passed. Provider access and model availability are checked during live runs.")
    return 0


def cmd_demo(args):
    """Run the synthetic benchmark with prewritten answers."""
    try:
        from chameleon.demo import run_demo

        report = run_demo(args.name, Path(args.projects_dir).expanduser())
    except FileExistsError as error:
        print(f"Could not create demo. {error} Choose another --name.", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Could not run demo. {error}", file=sys.stderr)
        return 1
    except ImportError:
        print("Install chameleon-eval[analysis] to run the demo.", file=sys.stderr)
        return 1

    print(f"\nDemo report {report}")
    print("The demo uses synthetic questions and prewritten answers. It requires no API keys or model downloads.")
    return 0


def cmd_ui(args):
    """Launch the local setup and review interface."""
    if not 1 <= args.port <= 65535:
        print("Choose a --port between 1 and 65535.", file=sys.stderr)
        return 1
    try:
        from chameleon.ui import launch

        return launch(args.projects_dir, port=args.port)
    except ImportError as error:
        print(f"Could not start the interface. Install chameleon-eval[ui]. {error}", file=sys.stderr)
        return 1
