"""Verify the exact installed wheel and required release tests, including skips."""

import argparse
import hashlib
from importlib import metadata
import json
import os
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["wheel", *REQUIRED])
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    result = check_wheel(args.path) if args.kind == "wheel" else check_junit(args.kind, args.path)
    print(json.dumps(result, indent=2))
