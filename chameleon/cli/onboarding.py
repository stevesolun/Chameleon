"""Offline setup commands for the standard Chameleon workflow."""

import os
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
from chameleon.core.schemas import BackendType, DistortionConfig, DistortionEngineConfig, Modality


DEFAULT_PROJECTS_DIR = "Projects"


def project_command(command: str, project_name: Optional[str], projects_dir: Path) -> str:
    """Format a next-step command using the same projects directory."""
    parts = ["chameleon", command]
    if project_name is not None:
        parts.extend(["--project", project_name])
    if Path(projects_dir) != Path(DEFAULT_PROJECTS_DIR):
        parts.extend(["--projects-dir", str(projects_dir)])
    return subprocess.list2cmdline(parts) if os.name == "nt" else shlex.join(parts)


def distortion_preset(name: str) -> tuple[list[float], int]:
    if name == "quick":
        return [0.0, 0.3, 0.6, 1.0], 1
    defaults = DistortionConfig()
    return sorted({*defaults.miu_values, 1.0}), defaults.distortions_per_question


def write_user_config(project: Project, vendor: str, engine: dict, *, base_url=None, mode=None) -> None:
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


def cmd_init_noninteractive(args):
    """Validate input and create a project without prompting or calling a provider."""
    from chameleon.core.datasets import load_original_files

    try:
        required = {"--name": args.name, "--model": args.model, "--data": args.data}
        missing = [flag for flag, value in required.items() if not value]
        if missing:
            raise ValidationError(f"Provide {', '.join(missing)} with --yes. See chameleon init --help.")
        name = validate_project_name(args.name)
        model = validate_model_name(args.model.strip())
        if args.modality not in (None, Modality.TEXT.value):
            raise ValidationError("Scripted setup supports --modality text for multiple-choice data.")
        if args.backend not in (None, BackendType.OPENAI.value):
            raise ValidationError("Use --backend openai for scripted setup with OpenAI-compatible models.")
        mode = args.evaluation_mode or "direct"
        base_url = None
        if args.base_url is not None:
            if mode != "direct":
                raise ValidationError("Use --evaluation-mode direct with --base-url.")
            from chameleon.evaluation.direct import validate_endpoint

            base_url = validate_endpoint(args.base_url)

        levels, variants = distortion_preset(args.preset or "quick")
        if args.miu is not None:
            levels = validate_miu_values(args.miu)
        baseline_added = 0.0 not in levels
        if baseline_added:
            levels.insert(0, 0.0)
        if mode == "direct" and len(levels) < 2:
            raise ValidationError("Direct evaluation requires at least one nonzero μ level as well as the baseline.")
        if args.distortions_per_question is not None:
            variants = validate_integer(args.distortions_per_question, min_val=1, max_val=100)

        projects_dir = Path(args.projects_dir).expanduser()
        project_path = projects_dir / name
        if project_path.exists():
            raise FileExistsError(f"Project already exists at {project_path}. Choose another --name.")
        data = load_original_files(args.data)
        if mode == "direct":
            _validate_direct_answers(data)
        distortion_engine = DistortionEngineConfig(api_key_env_var="MISTRAL_API_KEY")
        project = Project.create(
            name=name,
            modality=Modality.TEXT,
            model_name=model,
            backend_type=BackendType.OPENAI,
            base_dir=projects_dir,
            description=args.description,
            distortion_levels=levels,
            distortions_per_question=variants,
            distortion_engine=distortion_engine,
        )
        try:
            engine = distortion_engine.model_dump(
                mode="json", include={"engine_type", "vendor", "model_name", "api_key_env_var"}
            )
            write_user_config(project, "openai", engine, base_url=base_url, mode=mode)
            data.to_csv(project.original_data_dir / "questions.csv", index=False, encoding="utf-8")
        except (Exception, KeyboardInterrupt):
            rmtree(project.project_dir)
            raise
    except (OSError, ValueError, ValidationError) as error:
        print(f"Could not create project. {error}", file=sys.stderr)
        return 1

    print(f"Created {project.project_dir}")
    print(f"Imported {len(data):,} questions into original_data/questions.csv")
    if baseline_added:
        print("Added μ=0.0 for the original-question baseline.")
    planned_rows = len(data) * (1 + (len(levels) - 1) * variants)
    print(f"μ levels {', '.join(map(str, levels))} with {variants} variant(s) per nonzero level")
    print(f"Planned evaluation rows {planned_rows:,} (including one baseline per question)")
    print("\nNext steps")
    for command in ("validate", "doctor", "distort"):
        print(f"  {project_command(command, name, projects_dir)}")
    print(f"  {project_command('ui', None, projects_dir)}")
    print(f"  {project_command('evaluate', name, projects_dir)}")
    if mode == "batch":
        print(f"  {project_command('analyze', name, projects_dir)}")
    print("Review the paraphrases in the interface before evaluating the model.")
    return 0


def _validate_direct_answers(data):
    multiple = data["correct_answer"].str.contains(",", regex=False)
    if multiple.any():
        question_id = data.loc[multiple, "question_id"].iloc[0]
        raise ValueError(f"Question {question_id} has multiple correct choices. Direct evaluation requires one correct choice per question.")


def _project_input_files(project_path: Path) -> list[Path]:
    if not project_path.is_dir():
        raise FileNotFoundError(f"Project directory {project_path} does not exist. Check --project and --projects-dir.")
    original_dir = project_path / "original_data"
    files = sorted(original_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"Add a CSV of multiple-choice questions to {original_dir}.")
    return files


def cmd_validate(args):
    """Check original inputs with the same loader used to create projects."""
    from chameleon.core.datasets import load_original_files

    try:
        files = args.data
        if args.project is not None:
            project_name = validate_project_name(args.project)
            project_path = Path(args.projects_dir).expanduser() / project_name
            files = _project_input_files(project_path)
        data = load_original_files(files)
    except (OSError, ValueError, ValidationError) as error:
        print(f"Input validation failed. {error}", file=sys.stderr)
        return 1

    print(f"Valid input structure for {len(data):,} questions across {len(files):,} file(s).")
    return 0


def cmd_doctor(args):
    """Report local setup and credential presence without connecting to providers."""
    from chameleon.core.datasets import load_original_files

    projects_dir = Path(args.projects_dir).expanduser().absolute()
    print(f"Chameleon {__version__} on Python {sys.version.split()[0]}")
    print(f"Projects directory {projects_dir}")

    project_env = {}
    target = {}
    is_demo = False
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
            for section in ("target_model", "distortion"):
                if not isinstance(user_config.get(section, {}), dict):
                    raise ValueError(f"The {section} section in {user_config_path} must contain a YAML mapping.")
            target = user_config.get("target_model", {})
            data = load_original_files(files)
            if target.get("mode") == "direct":
                _validate_direct_answers(data)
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

    keys = [] if is_demo else ["MISTRAL_API_KEY", "OPENAI_API_KEY"]
    if not is_demo and target.get("base_url"):
        keys.remove("OPENAI_API_KEY")
        print("For a custom evaluation endpoint that requires a key, pass --api-key-env to evaluate.")
    for key in keys:
        configured = (os.getenv(key) or "").strip() or (project_env.get(key) or "").strip()
        print(f"{key} {'set' if configured else 'missing for live runs'}")

    dependencies = [
        ("Analysis", ("matplotlib", "seaborn", "statsmodels", "sklearn"), "analysis"),
        ("Local interface", ("streamlit",), "ui"),
    ]
    if not is_demo:
        dependencies.extend([
            ("Model evaluation", ("openai",), "openai"),
            ("Mistral batch distortion", ("mistralai",), "mistral"),
        ])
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
