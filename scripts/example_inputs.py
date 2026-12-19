"""Build the six small public question sets used for the Chameleon walkthrough."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from scripts import release_media, release_model, release_numeric


def _manifest(folder, rows):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "questions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build(destination):
    """Collect only public inputs. Never include projects, approvals or model replies."""
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        _manifest(root / "text", [
            dict(question_id=qid, subject=subject, question=question,
                 answer_options=json.dumps(options), correct_answer=answer)
            for qid, subject, question, options, answer in release_model.QUESTIONS
        ])
        for kind in release_media.FIXTURES:
            rows = release_media.fixture_rows(root / kind, kind)
            for row in rows:
                row["asset_path"] = Path(row["asset_path"]).name
            _manifest(root / kind, rows)
        for kind, fixture in release_numeric.FIXTURES.items():
            _manifest(root / kind, [dict(
                question_id="readings", subject="Measurements", question=fixture["question"],
                answer_options=json.dumps(fixture["choices"]), correct_answer=fixture["answer"],
                asset_path="measurements.csv", invariants=fixture["invariant"],
            )])
            (root / kind / "measurements.csv").write_bytes(fixture["csv"].encode())
        with ZipFile(destination, "x") as archive:
            for path in sorted(root.glob("*/*")):
                info = ZipInfo(path.relative_to(root).as_posix())
                info.external_attr = 0o100644 << 16
                archive.writestr(info, path.read_bytes(), compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New ZIP file. Video generation requires FFmpeg.")
    build(parser.parse_args().output)
