"""Verify the exact installed wheel and required release tests, including skips."""

import argparse
import hashlib
from importlib import metadata
import json
import os
import tarfile
import zipfile
from email.parser import BytesParser
from pathlib import Path
import xml.etree.ElementTree as ET


REQUIRED = {
    "browser": {
        "test_text_upload_generation_review_real_inference_and_downloads",
        "test_image_upload_transform_preview_review_and_archive",
        "test_real_model_failure_history_and_resume_preserve_completed_requests",
        "test_uploaded_wizard_and_encrypted_keys_survive_server_restart",
        "test_manual_reference_launch_pause_continue",
    },
    "recovery": {"test_recover_10100_responses"},
    "media-browser": {"test_media_benchmark_inference"},
}


def check_junit(suite, path):
    cases = ET.parse(path).findall(".//testcase")
    names = {case.get("name", "") for case in cases}
    missing = REQUIRED[suite] - names
    failed = [case.get("name") for case in cases
              if any(child.tag in ("skipped", "error", "failure") for child in case)]
    if missing or failed:
        raise ValueError(f"{suite}: missing {sorted(missing)}, skipped or failed {failed}")
    return {"suite": suite, "passed": len(cases), "tests": sorted(names)}


def check_wheel(path):
    import chameleon

    package = metadata.distribution("chameleon-eval")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    # pip records the archive digest for direct wheel installs (PEP 610).
    source = json.loads(package.read_text("direct_url.json") or "{}")
    if source.get("archive_info", {}).get("hashes", {}).get("sha256") != digest:
        raise ValueError("Installed distribution does not match the built wheel")
    installed = package.locate_file("chameleon/__init__.py").resolve()
    if installed != Path(chameleon.__file__).resolve() or package.version != chameleon.__version__:
        raise ValueError("Imported code does not match the installed distribution")
    return {"wheel": path.name, "version": package.version, "sha256": digest,
            "commit": os.getenv("GITHUB_SHA")}


def check_distribution(directory):
    """Allow only the package and this checkout's intended public sources."""
    import chameleon

    version = chameleon.__version__
    stem = "chameleon_eval-" + version
    files = {path.name for path in directory.iterdir()}
    if files != {stem + "-py3-none-any.whl", stem + ".tar.gz"}:
        raise ValueError("Expected one wheel and source archive for " + version)
    with tarfile.open(directory / (stem + ".tar.gz")) as archive:
        names = set()
        for member in archive:
            path = Path(member.name)
            if (not (member.isfile() or member.isdir()) or not path.parts or path.parts[0] != stem
                    or ".." in path.parts or any(part.startswith(".") for part in path.parts)
                    or "Projects" in path.parts or "__pycache__" in path.parts):
                raise ValueError("Unexpected source archive member")
            if member.isfile():
                names.add(path.relative_to(stem).as_posix())
        if not {"LICENSE", "README.md", "pyproject.toml", "start.py", "scripts/release_media.py",
                "docs/general-availability.md", "chameleon/media/server.py"} <= names:
            raise ValueError("Incomplete source distribution")
        source = archive.extractfile(stem + "/PKG-INFO").read()
    with zipfile.ZipFile(directory / (stem + "-py3-none-any.whl")) as wheel:
        dist = stem + ".dist-info/"
        payload = set(wheel.namelist())
        if any(not name.startswith(dist) and name not in names for name in payload):
            raise ValueError("Wheel contains files missing from the source archive")
        if {name for name in names if name.startswith("chameleon/")} != {name for name in payload if not name.startswith(dist)}:
            raise ValueError("Wheel contents differ from source package")
        binary = wheel.read(dist + "METADATA")
    for raw in (source, binary):
        meta = BytesParser().parsebytes(raw)
        if meta["Name"] != "chameleon-eval" or meta["Version"] != version or "local-media" not in meta.get_all("Provides-Extra", []):
            raise ValueError("Expected matching project, version and media extra")
    return {"version": version, "files": sorted(files)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["wheel", "distribution", *REQUIRED])
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    check = {"wheel": check_wheel, "distribution": check_distribution}.get(args.kind)
    result = check(args.path) if check else check_junit(args.kind, args.path)
    print(json.dumps(result, indent=2))
