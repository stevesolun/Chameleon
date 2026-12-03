"""
Project management for Chameleon.

Handles project creation, loading, and file management.
"""

import yaml
import json
import os
import re
import shutil
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any
import pandas as pd
from uuid import uuid4
from types import SimpleNamespace

from chameleon.core.schemas import (
    ProjectConfig, 
    Modality, 
    BackendType, 
    DistortionConfig,
    DistortionEngineConfig,
    DataSchema,
    ProjectMetadata,
)


class Project:
    """Represents a Chameleon evaluation project."""
    
    CONFIG_FILE = "project_config.yaml"
    USER_CONFIG_FILE = "config.yaml"
    ENV_FILE = ".env"
    README_FILE = "README.md"
    GITIGNORE_FILE = ".gitignore"
    
    SUBDIRS = ["config", "original_data", "distorted_data", "results", "analysis"]
    
    def __init__(self, config: ProjectConfig):
        """Initialize project from config."""
        self.config = config
        self.project_dir = Path(config.project_dir)
        self.config_dir = self.project_dir / "config"
        self.original_data_dir = Path(config.original_data_dir)
        self.distorted_data_dir = Path(config.distorted_data_dir)
        self.results_dir = Path(config.results_dir)
        self.analysis_dir = Path(config.analysis_dir)
    
    @classmethod
    def create(
        cls,
        name: str,
        modality: Modality,
        model_name: str,
        backend_type: BackendType,
        base_dir: Path = Path("Projects"),
        description: Optional[str] = None,
        distortion_levels: Optional[List[float]] = None,
        distortions_per_question: int = 10,
        distortion_engine: Optional[DistortionEngineConfig] = None,
    ) -> "Project":
        """
        Create a new project with directory structure.
        
        Args:
            name: Project name
            modality: Input modality (text, image, etc.)
            model_name: Target model name
            backend_type: Backend type for model
            base_dir: Base directory for projects
            description: Optional project description
            distortion_levels: List of miu values
            distortions_per_question: Number of distortions per question per miu
            distortion_engine: Distortion engine metadata for the project
        
        Returns:
            Created Project instance
        """
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
            raise ValueError("Project name must contain only letters, numbers, underscores, or hyphens, starting with a letter or number.")
        base_dir = Path(base_dir).expanduser().resolve()
        project_dir = base_dir / name
        
        if project_dir.exists():
            raise FileExistsError(f"Project already exists: {project_dir}")
        
        # Create distortion config
        from chameleon.core.design import parse_mu_levels
        distortion_config = DistortionConfig(
            miu_values=parse_mu_levels(distortion_levels),
            distortions_per_question=distortions_per_question,
            engine=distortion_engine or DistortionEngineConfig(),
        )
        
        # Create project config
        config = ProjectConfig(
            project_name=name,
            modality=modality,
            model_name=model_name,
            backend_type=backend_type,
            description=description,
            project_dir=str(project_dir),
            original_data_dir=str(project_dir / "original_data"),
            distorted_data_dir=str(project_dir / "distorted_data"),
            results_dir=str(project_dir / "results"),
            analysis_dir=str(project_dir / "analysis"),
            distortion_config=distortion_config,
        )
        
        project = cls(config)
        # Reserve the name atomically. A competing creator must never be overwritten.
        project_dir.mkdir(parents=True, exist_ok=False)
        try:
            project._create_structure()
            project._save_config()
            project._create_readme()
            project._create_gitignore()
        except Exception:
            shutil.rmtree(project_dir)
            raise
        
        return project
    
    def _create_structure(self):
        """Create project directory structure."""
        self.project_dir.mkdir(parents=True, exist_ok=True)
        
        for subdir in self.SUBDIRS:
            (self.project_dir / subdir).mkdir(exist_ok=True)
            # Create .gitkeep to track empty directories
            gitkeep = self.project_dir / subdir / ".gitkeep"
            gitkeep.touch()
    
    def _save_config(self):
        """Save project configuration to YAML."""
        config_path = self.project_dir / self.CONFIG_FILE
        
        # Use model_dump with mode='json' to get plain dict without Python objects
        config_dict = self.config.model_dump(mode='json')
        
        content = yaml.safe_dump(config_dict, default_flow_style=False, allow_unicode=True, sort_keys=False)
        self._publish_configuration_files({config_path: content, **self._configuration_export_files()})

    def configuration_document(self, user_config=None):
        """Build a portable export from recognized settings, never credentials.

        The root YAML files remain authoritative. This helper reads their known
        effective settings; arbitrary user-config fields and .env are excluded.
        It does not write files, so UI and CLI downloads can use fresh settings.
        """
        from chameleon.core.experiment import get_experiment_settings
        user_config = self.get_user_config() if user_config is None else user_config
        proxy = SimpleNamespace(config=self.config, get_user_config=lambda: user_config)
        try:
            settings = get_experiment_settings(proxy)
            status = "ready"
        except (ValueError, TypeError, KeyError, AttributeError):
            # Low-level legacy projects/plugins can precede a complete benchmark
            # configuration. Export no unvalidated fields or exception text.
            settings, status = None, "requires_configuration"
        return {
            "schema_version": "chameleon-project-config-v1",
            "project": {"name": self.config.project_name,
                        "modality": getattr(self.config.modality, "value", self.config.modality)},
            "authority": {"project": "project_config.yaml", "settings": "config.yaml",
                          "export": "snapshot_only"},
            "paths": {name: name + "/" for name in self.SUBDIRS},
            "configuration_status": status,
            "settings": settings,
        }

    def _configuration_export_files(self, user_config=None):
        document = self.configuration_document(user_config)
        names = set()
        for role in ("generator", "target"):
            name = (document["settings"] or {}).get(role, {}).get("api_key_env")
            if name and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                names.add(name)
        environment = (
            "# Optional environment variable names for this project's connections.\n"
            "# No key values are exported. Keep actual credentials in the encrypted\n"
            "# vault or your process environment. An existing root .env is manually managed.\n"
        ) + "".join(name + "=\n" for name in sorted(names))
        readme = """# Project configuration exports

`current.json` is a portable, secret-free snapshot for download and inspection.
Chameleon refreshes it when project settings are saved. It contains the effective
μ grid, variants per μ, target and generator connections, modality/transform,
transport, and scoring settings. API key environment-variable **names** may be
included; key values, the encrypted vault, and `.env` contents are never copied.

The root `project_config.yaml` is the project metadata source. The root
`config.yaml` overrides its recognized experiment settings and remains the
editable run configuration. **These root YAML files are authoritative.** Editing
`config/current.json` has no effect. After editing root YAML by hand, save settings
in Chameleon or call `project.export_configuration()` to refresh this snapshot;
`project.configuration_document()` always builds a fresh download in memory.

`.env.example` contains empty placeholders only. It does not configure credentials
automatically. Existing manually managed root `.env` files remain supported.
The project can be moved with its original_data/, distorted_data/, and results/
directories; exported paths are relative to the project root.
"""
        return {
            self.config_dir / "current.json": json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            self.config_dir / "README.md": readme,
            self.config_dir / ".env.example": environment,
        }

    def _publish_configuration_files(self, contents):
        """Stage all outputs first and restore old files on publication failure."""
        staged, previous, published = {}, {}, []
        try:
            for path, content in contents.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                previous[path] = path.read_bytes() if path.is_file() else None
                temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
                staged[path] = temporary
                temporary.write_text(content, encoding="utf-8")
            for path, temporary in staged.items():
                temporary.replace(path)
                published.append(path)
        except Exception:
            for path in reversed(published):
                if previous[path] is None:
                    path.unlink(missing_ok=True)
                else:
                    path.write_bytes(previous[path])
            raise
        finally:
            for temporary in staged.values():
                temporary.unlink(missing_ok=True)

    def export_configuration(self):
        """Refresh the public configuration folder and return current.json."""
        self._publish_configuration_files(self._configuration_export_files())
        return self.config_dir / "current.json"
    
    def _create_readme(self):
        """Create project README."""
        readme_path = self.project_dir / self.README_FILE
        
        content = f"""# {self.config.project_name}

{self.config.description or 'Chameleon evaluation project.'}

## Initial configuration

Current effective settings are exported in [config/current.json](config/current.json).
The values below describe project creation.

- **Modality:** {self.config.modality}
- **Model:** {self.config.model_name}
- **Backend:** {self.config.backend_type}
- **Created:** {self.config.metadata.created_at}

## Initial distortion settings

- **Miu Values:** {self.config.distortion_config.miu_values}
- **Distortions per Question:** {self.config.distortion_config.distortions_per_question}
- **Engine:** {self.config.distortion_config.engine}

## Directory Structure

| Path | Contents |
| --- | --- |
| `config/` | Portable current.json snapshot, README, and empty .env.example |
| `original_data/` | Canonical questions.json, CSV compatibility mirror, and source assets |
| `distorted_data/` | Generated questions and transformed assets |
| `results/` | Independent evaluation/generation runs, logs, and reports |
| `analysis/` | Additional analysis outputs |
| `config.yaml` | Authoritative editable experiment settings |
| `project_config.yaml` | Authoritative project metadata and legacy defaults |

`config/current.json` is an export, never a second configuration source.
Credentials stay in the encrypted vault or environment. A manually managed root
`.env` remains optional and is excluded from configuration exports.

## Usage

1. Inspect the canonical questions in `original_data/questions.json`.
2. Generate distortions: `chameleon distort --project {self.config.project_name}`.
3. Review each nonzero variant for unchanged meaning and ground truth in the dashboard or CLI.
4. Evaluate: `chameleon evaluate --project {self.config.project_name}`.
5. Display the saved report: `chameleon report --project {self.config.project_name}`.

## Files

See `project_config.yaml` for full configuration details.
"""
        
        with open(readme_path, 'w', encoding='utf-8') as f:
            f.write(content)
    
    def _create_gitignore(self):
        """Create .gitignore for project."""
        gitignore_path = self.project_dir / self.GITIGNORE_FILE
        
        content = """# Sensitive files
.env
*.key
*_secret*

# Python
__pycache__/
*.py[cod]
*$py.class

# Logs
*.log

# Large data files (optional - uncomment if needed)
# *.csv
# *.jsonl

# IDE
.vscode/
.idea/
"""
        
        with open(gitignore_path, 'w', encoding='utf-8') as f:
            f.write(content)
    
    def create_env_file(self, api_keys: Dict[str, str]):
        """Create .env file with API keys."""
        env_path = self.project_dir / self.ENV_FILE
        
        with open(env_path, 'w', encoding='utf-8') as f:
            f.write(f"# API Keys for {self.config.project_name}\n")
            f.write(f"# Created: {datetime.now().isoformat()}\n\n")
            
            for key, value in api_keys.items():
                f.write(f"{key}={value}\n")
    
    def create_user_config(self, config: Dict[str, Any]):
        """Create user config.yaml file."""
        config_path = self.project_dir / self.USER_CONFIG_FILE
        
        content = yaml.safe_dump(config, default_flow_style=False, allow_unicode=True, sort_keys=False)
        self._publish_configuration_files({config_path: content, **self._configuration_export_files(config)})
    
    @classmethod
    def load(cls, project_path: Path) -> "Project":
        """
        Load an existing project from disk.
        
        Args:
            project_path: Path to project directory
        
        Returns:
            Loaded Project instance
        """
        project_path = Path(project_path).expanduser().resolve()
        config_path = project_path / cls.CONFIG_FILE
        
        if not config_path.exists():
            raise FileNotFoundError(f"Project config not found: {config_path}")
        
        with open(config_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
        
        # A project remains usable after being moved or opened from another directory.
        config_dict.update(
            project_dir=str(project_path),
            original_data_dir=str(project_path / "original_data"),
            distorted_data_dir=str(project_path / "distorted_data"),
            results_dir=str(project_path / "results"),
            analysis_dir=str(project_path / "analysis"),
        )
        # config.yaml is the editable run configuration. Apply its known settings
        # so CLI edits, the dashboard, and the kernel use the same experiment.
        user_path = project_path / cls.USER_CONFIG_FILE
        if user_path.is_file():
            with user_path.open(encoding="utf-8") as handle:
                user_config = yaml.safe_load(handle) or {}
            if not isinstance(user_config, dict):
                raise ValueError("config.yaml must contain a YAML mapping.")
            distortion = user_config.get("distortion", {})
            target = user_config.get("target_model", {})
            if not isinstance(distortion, dict) or not isinstance(target, dict):
                raise ValueError("distortion and target_model must be YAML mappings.")
            effective = dict(config_dict.get("distortion_config", {}))
            for key in ("miu_values", "distortions_per_question"):
                if key in distortion:
                    effective[key] = distortion[key]
            if "engine" in distortion:
                if not isinstance(distortion["engine"], dict):
                    raise ValueError("distortion.engine must be a YAML mapping.")
                effective["engine"] = {**effective.get("engine", {}), **distortion["engine"]}
            config_dict["distortion_config"] = effective
            if "name" in target:
                config_dict["model_name"] = target["name"]
        config = ProjectConfig(**config_dict)
        return cls(config)
    
    def load_original_data(self, filename: Optional[str] = None) -> pd.DataFrame:
        """Read canonical questions once, with legacy source-file fallback."""
        from chameleon.core.datasets import load_original_files, load_project_questions
        if filename:
            path = self.original_data_dir / filename
            if not path.is_file():
                raise FileNotFoundError(f"File not found: {path}")
            return load_original_files([path])
        if not any(path.is_file() and path.suffix.lower() in {".csv", ".tsv", ".json", ".jsonl", ".xlsx", ".xlsm"}
                   for path in self.original_data_dir.iterdir()):
            raise FileNotFoundError(f"No data files found in {self.original_data_dir}")
        return load_project_questions(self)
    
    def load_distorted_data(self, filename: Optional[str] = None) -> pd.DataFrame:
        """Load distorted data from project."""
        return self._load_data_from_dir(self.distorted_data_dir, filename)
    
    def load_results(self, filename: Optional[str] = None) -> pd.DataFrame:
        """Load results data from project."""
        return self._load_data_from_dir(self.results_dir, filename)
    
    def _load_data_from_dir(self, dir_path: Path, filename: Optional[str] = None) -> pd.DataFrame:
        """Load data from a directory."""
        if filename:
            file_path = dir_path / filename
            if not file_path.exists():
                raise FileNotFoundError(f"File not found: {file_path}")
            return self._load_file(file_path)
        
        # Find first CSV or JSON file
        for ext in ['*.csv', '*.jsonl', '*.json']:
            files = list(dir_path.glob(ext))
            if files:
                # Use most recently modified
                latest = max(files, key=lambda p: p.stat().st_mtime)
                return self._load_file(latest)
        
        raise FileNotFoundError(f"No data files found in {dir_path}")
    
    def _load_file(self, file_path: Path) -> pd.DataFrame:
        """Load a single data file."""
        ext = file_path.suffix.lower()
        
        if ext == '.csv':
            return pd.read_csv(file_path, encoding='utf-8')
        elif ext == '.jsonl':
            return pd.read_json(file_path, lines=True)
        elif ext == '.json':
            return pd.read_json(file_path)
        else:
            raise ValueError(f"Unsupported file format: {ext}")
    
    def save_results(self, df: pd.DataFrame, filename: str):
        """Save results to project."""
        output_path = self.results_dir / filename
        
        if filename.endswith('.csv'):
            df.to_csv(output_path, index=False, encoding='utf-8')
        elif filename.endswith('.jsonl'):
            df.to_json(output_path, orient='records', lines=True)
        elif filename.endswith('.json'):
            df.to_json(output_path, orient='records')
        else:
            # Default to CSV
            output_path = output_path.with_suffix('.csv')
            df.to_csv(output_path, index=False, encoding='utf-8')
        
        return output_path
    
    def get_status(self) -> Dict[str, Any]:
        """Get project status information."""
        status = {
            "name": self.config.project_name,
            "exists": self.project_dir.exists(),
            "config": self.config.model_dump(),
            "files": {},
        }
        
        for subdir in self.SUBDIRS:
            subdir_path = self.project_dir / subdir
            if subdir_path.exists():
                files_by_ext = {}
                for f in subdir_path.iterdir():
                    if f.is_file() and not f.name.startswith('.'):
                        ext = f.suffix.lower() or 'no_ext'
                        files_by_ext[ext] = files_by_ext.get(ext, 0) + 1
                status["files"][subdir] = files_by_ext
            else:
                status["files"][subdir] = {}
        
        return status
    
    def get_user_config(self) -> Dict[str, Any]:
        """Load user config.yaml if exists."""
        config_path = self.project_dir / self.USER_CONFIG_FILE
        
        if config_path.exists():
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f) or {}
        return {}
    
    def update_user_config(self, updates: Dict[str, Any]):
        """Update user config.yaml."""
        current = self.get_user_config()
        
        def deep_update(d, u):
            for k, v in u.items():
                if isinstance(v, dict):
                    d[k] = deep_update(d.get(k, {}), v)
                else:
                    d[k] = v
            return d
        
        updated = deep_update(current, updates)
        self.create_user_config(updated)
        return updated


def list_projects(base_dir: Path = Path("Projects")) -> List[Dict[str, Any]]:
    """
    List all projects in the base directory.
    
    Args:
        base_dir: Base projects directory
    
    Returns:
        List of project info dictionaries
    """
    base_dir = Path(base_dir)
    projects = []
    
    if not base_dir.exists():
        return projects
    
    for item in base_dir.iterdir():
        if item.is_dir() and not item.name.startswith('.'):
            config_path = item / Project.CONFIG_FILE
            
            project_info = {
                "name": item.name,
                "path": str(item),
                "exists": True,
            }
            
            if config_path.exists():
                try:
                    with open(config_path, 'r', encoding='utf-8') as f:
                        config_dict = yaml.safe_load(f)
                    project_info["config"] = config_dict
                    
                    # Get file counts
                    files = {}
                    for subdir in Project.SUBDIRS:
                        subdir_path = item / subdir
                        if subdir_path.exists():
                            count = sum(1 for f in subdir_path.iterdir() 
                                       if f.is_file() and not f.name.startswith('.'))
                            files[subdir] = {"total": count}
                    project_info["files"] = files
                    
                except Exception as e:
                    project_info["error"] = str(e)
            else:
                project_info["error"] = "No project_config.yaml found"
            
            projects.append(project_info)
    
    return sorted(projects, key=lambda p: p["name"])
