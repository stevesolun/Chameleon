"""The orchestration kernel shared by the dashboard, CLI and Python API.

The kernel dispatches lifecycle operations to registered modality modules. A
module owns its input representation, generation, review checks and evaluation.
Provider credentials are passed to a single operation, never retained here.
"""

import re
from pathlib import Path
from typing import Any, Iterable, Optional, Protocol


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

    `modules=None` installs the working text module. An explicit iterable supplies
    a custom registry, useful for independent plugins and isolated tests. Planned
    modalities are never registered as though they were implemented.
    """

    def __init__(self, projects_dir="Projects", modules: Optional[Iterable[BenchmarkModule]] = None):
        self.projects_dir = Path(projects_dir).expanduser().resolve()
        self._modules = {}
        if modules is None:
            from chameleon.modules.text import TextModule
            modules = [TextModule()]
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
        self, data, name, model, levels, variants=1, *, modality="text", provider="openai", base_url=None
    ):
        return self._module(modality).create_project(
            data, name=name, model=model, projects_dir=self.projects_dir,
            levels=levels, variants=variants, provider=provider, base_url=base_url,
        )

    def validate_variants(self, project, data, question_ids=None):
        return self._module(project.config.modality).validate_variants(project, data, question_ids)

    def generate_variants(
        self, project, model="mistral-small-latest", api_key=None, *, provider="mistral", base_url=None,
        progress_callback=None,
    ):
        return self._module(project.config.modality).generate_variants(
            project, model=model, api_key=api_key, provider=provider, base_url=base_url,
            progress_callback=progress_callback,
        )

    def evaluate(
        self, project, data=None, model=None, *, provider=None, base_url=None,
        api_key=None, answer_fn=None, progress_callback=None, require_review=True,
    ):
        """Evaluate one registered module and save an auditable, isolated run.

        The dashboard requires approved variants. Explicit programmatic callers
        may set `require_review=False` for exploratory work; the score report still
        exposes the review coverage and its interpretation limits.
        """
        return self._module(project.config.modality).evaluate(
            project, data=data, model=model, provider=provider, base_url=base_url,
            api_key=api_key, answer_fn=answer_fn, progress_callback=progress_callback,
            require_review=require_review,
        )
