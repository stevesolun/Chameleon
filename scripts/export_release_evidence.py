"""Export only public release-fixture screenshots and reports through CI logs.

This permits a connected reviewer to retrieve exact artifact bytes without a
local network client. Never point this command at private benchmark projects.
No logs, credentials, arbitrary filenames or user-selected paths are exported.
"""

import argparse
import base64
import hashlib
import json
from pathlib import Path


MARKER = "CHAMELEON_PUBLIC_EVIDENCE="
CHUNK_CHARS = 6000
MAX_FILE_BYTES = 2_000_000
REPORTS = {
    "evidence/reviewed-report/REPORT.md": "example-report.md",
    "evidence/reviewed-report/score.json": "example-score.json",
    "evidence/reviewed-report/final_report/REPORT.pdf": "example-report.pdf",
    "evidence/reviewed-report/results.csv": "example-results.csv",
}
SCREENSHOTS = {
    "launch-review.png": "images/launch-review.png",
    "ui-setup-wizard.png": "images/setup-wizard.png",
    "ui-results.png": "images/dashboard-results.png",
    "ui-settings.png": "images/dashboard-settings.png",
    "cli-report.png": "images/cli-report.png",
}


def public_files(root):
    root = Path(root).resolve()
    found = []
    for relative, name in REPORTS.items():
        path = root / relative
        if path.is_file():
            found.append((path, name))
    browser = root / "browser"
    if browser.is_dir():
        for filename, name in SCREENSHOTS.items():
            matches = sorted(browser.rglob(filename))
            if len(matches) > 1:
                raise ValueError(f"More than one public screenshot named {filename}; choose one in the browser test.")
            if matches:
                found.append((matches[0], name))
    for path, name in found:
        path.resolve().relative_to(root)
        if not 0 < path.stat().st_size <= MAX_FILE_BYTES:
            raise ValueError(f"Public evidence file outside size limit: {name}")
        if path.suffix == ".png" and path.read_bytes()[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Expected an actual PNG screenshot: {name}")
        if path.suffix == ".pdf" and not path.read_bytes().startswith(b"%PDF-"):
            raise ValueError(f"Expected a rendered PDF report: {name}")
    return found


def export(root):
    for path, name in public_files(root):
        raw = path.read_bytes()
        encoded = base64.b64encode(raw).decode("ascii")
        count = (len(encoded) + CHUNK_CHARS - 1) // CHUNK_CHARS
        digest = hashlib.sha256(raw).hexdigest()
        for index in range(count):
            print(MARKER + json.dumps({
                "version": 1, "name": name, "sha256": digest, "bytes": len(raw),
                "index": index, "count": count,
                "base64": encoded[index * CHUNK_CHARS:(index + 1) * CHUNK_CHARS],
            }, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".release-test"))
    export(parser.parse_args().root)
