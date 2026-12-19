"""Resolve local asset manifests without silently fetching remote media."""

import hashlib
from pathlib import Path

import pandas as pd

from chameleon.core.datasets import load_original_files
from chameleon.core.experiment import INPUT_FIELDS, REVIEW_FIELDS

MAX_ASSET_BYTES = 512 * 1024 * 1024


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def local_asset(path, root=None):
    text = str(path).strip()
    if not text or "://" in text:
        raise ValueError("asset_path must name a local file, not a URL.")
    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        candidate = Path(root or Path.cwd()) / candidate
    candidate = candidate.resolve()
    if not candidate.is_file():
        raise ValueError(f"Asset file does not exist: {candidate}")
    size = candidate.stat().st_size
    if not 0 < size <= MAX_ASSET_BYTES:
        raise ValueError("Each asset must contain between 1 byte and 512 MiB.")
    return candidate


def project_asset(project, path, expected_hash=None):
    """Resolve only files inside the project; copied manifests stay portable."""
    root = project.project_dir.resolve()
    candidate = local_asset(path, root)
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("Saved assets must remain inside their project directory.") from exc
    if expected_hash is not None and sha256_file(candidate) != str(expected_hash):
        raise ValueError("Asset content changed after import or review; restore or regenerate the asset.")
    return candidate


def load_media_original_files(paths, asset_root=None):
    """Resolve each manifest's relative paths, or a saved project's explicit root."""
    paths = [Path(path) for path in paths]
    data = load_original_files(paths)
    if "asset_path" not in data:
        raise ValueError("Media questions need an asset_path column.")
    parents = []
    for path in paths:
        count = len(load_original_files([path]))
        parents.extend([Path(asset_root) if asset_root is not None else path.resolve().parent] * count)
    data["asset_path"] = [str(local_asset(value, parent)) for value, parent in zip(data.asset_path, parents)]
    return data


def atomic_csv(path, data):
    from tempfile import NamedTemporaryFile
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", newline="", delete=False) as stream:
            temporary = Path(stream.name)
            data.to_csv(stream, index=False)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_variants(path):
    """Read a checkpoint or review export without reinterpreting literal inputs."""
    # A reference like "001" or "1e3" can be the only answer in the file.
    # Preserve all review-bound strings, but keep the grid and trial indices numeric.
    fields = (*INPUT_FIELDS, *REVIEW_FIELDS, "generator_provider", "generator_model",
              "question_origin", "raw_model_answer", "target_model_answer")
    literals = {key: str for key in fields if key not in ("miu", "question_mu", "media_mu", "trial_index")}
    return pd.read_csv(path, dtype=literals, keep_default_na=False, float_precision="round_trip")
