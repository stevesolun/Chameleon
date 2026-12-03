"""Canonical fixed-ground-truth questions and backward-compatible imports."""

import json
import re
from pathlib import Path
from typing import Iterable
from uuid import uuid4

import pandas as pd

QUESTION_TYPES = {"multiple_choice", "reference_answer"}
QUESTIONS_SCHEMA_VERSION = "chameleon-questions-v1"

ALIASES = {
    "q_id": "question_id", "id": "question_id", "qid": "question_id",
    "question_number": "question_id", "question_text": "question",
    "questiontext": "question", "original_q": "question", "original_question": "question",
    "text": "question", "options_json": "answer_options", "ans_options": "answer_options",
    "options": "answer_options", "choices": "answer_options", "answer": "correct_answer",
    "correct_ans": "correct_answer", "correct": "correct_answer", "solution": "correct_answer",
    "reference_answer": "correct_answer",
    "category": "subject", "domain": "subject", "specialty": "subject",
}


def _missing(value):
    if value is None or value is pd.NA:
        return True
    try:
        return bool(pd.isna(value)) if pd.api.types.is_scalar(value) else False
    except (TypeError, ValueError):
        return False


def _text(value):
    if _missing(value):
        return ""
    return str(value).strip()


def _columns(df, source):
    renamed = df.copy()
    names = [str(c).strip().lower().replace(" ", "_").replace("-", "_") for c in df.columns]
    names = [ALIASES.get(c, c) for c in names]
    # A JSON array may use an alias on one row and its canonical name on
    # another. Merge disjoint values, but never guess between two populated
    # fields on the same row (even when their text happens to agree).
    columns = {}
    for index, name in enumerate(names):
        values = renamed.iloc[:, index]
        if name in columns:
            prior = columns[name]
            old_present = prior.map(lambda value: bool(_text(value)))
            new_present = values.map(lambda value: bool(_text(value)))
            if (old_present & new_present).any():
                raise ValueError(f"{source}: ambiguous duplicate columns: {name}")
            columns[name] = prior.where(old_present, values)
        else:
            columns[name] = values
    renamed = pd.DataFrame(columns, index=renamed.index)
    missing = {"question", "correct_answer"} - set(renamed.columns)
    if missing:
        raise ValueError(f"{source}: missing required columns: {', '.join(sorted(missing))}")
    return renamed


def normalize_original_data(df: pd.DataFrame, source: str = "data") -> pd.DataFrame:
    """Return canonical data or raise a row-specific, actionable ValueError.

    MC options use A-H labels. Reference answers are literal nonblank strings;
    their case, punctuation and whitespace are retained. Missing question_type
    is inferred as reference_answer only when options are empty or absent.
    """
    data = _columns(df, source).reset_index(drop=True)
    if data.empty:
        raise ValueError(f"{source}: no questions found; add at least one data row.")
    raw_ids = data.get("question_id", pd.Series([""] * len(data)))
    for index, value in enumerate(raw_ids, 2):
        if not pd.api.types.is_scalar(value):
            raise ValueError(f"{source}: row {index}: question_id must be a scalar identifier.")
    ids = [_text(x) for x in raw_ids]
    seen = set()
    for number, value in enumerate(ids, 2):
        if value and value in seen:
            raise ValueError(f"{source}: row {number}: duplicate question_id '{value}'. Use unique IDs.")
        if value:
            seen.add(value)
    records = []
    for index, row in data.iterrows():
        location = f"{source}: row {index + 2}"
        if not pd.api.types.is_scalar(row["question"]):
            raise ValueError(f"{location}: question must contain text, not an array or object.")
        question = _text(row["question"])
        if not question:
            raise ValueError(f"{location}: question must not be blank.")
        options = row.get("answer_options")
        try:
            if _missing(options) or (isinstance(options, str) and not options.strip()):
                options = {}
            elif isinstance(options, str):
                options = json.loads(options)
        except (ValueError, TypeError) as exc:
            raise ValueError(f'{location}: answer_options must be a JSON object, e.g. {{"A":"Yes","B":"No"}}.') from exc
        question_type = _text(row.get("question_type"))
        if not question_type:
            question_type = "reference_answer" if isinstance(options, dict) and not options else "multiple_choice"
        if question_type not in QUESTION_TYPES:
            raise ValueError(f"{location}: question_type must be multiple_choice or reference_answer.")
        if question_type == "reference_answer":
            if not isinstance(options, dict) or options:
                raise ValueError(f"{location}: reference_answer questions require empty answer_options ({{}}).")
            value = row["correct_answer"]
            if _missing(value) or not pd.api.types.is_scalar(value) or not str(value).strip():
                raise ValueError(f"{location}: a reference answer must be a nonblank literal answer.")
            answer = value if isinstance(value, str) else str(value)
            cleaned = {}
        elif not isinstance(options, dict) or not 2 <= len(options) <= 8:
            raise ValueError(f"{location}: answer_options must contain 2 to 8 labeled choices (A-H).")
        else:
            cleaned = {}
            for key, value in options.items():
                label = _text(key).upper()
                if not re.fullmatch(r"[A-H]", label) or label in cleaned:
                    raise ValueError(f"{location}: option labels must be unique letters A-H.")
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{location}: option {label} must contain nonblank text.")
                cleaned[label] = value
            answer = _text(row["correct_answer"]).upper()
            if not re.fullmatch(r"[A-H](?:\s*,\s*[A-H])*", answer):
                raise ValueError(f"{location}: correct_answer must be a choice label such as B (or A, D).")
            labels = {x.strip() for x in answer.split(",")}
            if not labels <= cleaned.keys():
                raise ValueError(f"{location}: correct_answer refers to a missing choice: {', '.join(sorted(labels - cleaned.keys()))}.")
            answer = ", ".join(sorted(labels))
        question_id = ids[index]
        if not question_id:
            number = index + 1
            question_id = f"q_{number:06d}"
            while question_id in seen:
                number += 1
                question_id = f"q_{number:06d}"
            seen.add(question_id)
        record = row.to_dict()
        record.update(question_id=question_id, question=question, question_type=question_type,
                      answer_options=json.dumps(cleaned, ensure_ascii=False),
                      correct_answer=answer, subject=_text(row.get("subject")) or "General")
        records.append(record)
    return pd.DataFrame(records)


def load_original_files(paths: Iterable[Path]) -> pd.DataFrame:
    """Read CSV/TSV/JSON/JSONL/XLSX without modifying the user's source files."""
    frames = []
    for raw_path in paths:
        path = Path(raw_path).expanduser()
        if not path.is_file():
            raise ValueError(f"Data file not found: {path}")
        try:
            suffix = path.suffix.lower()
            if suffix in {".csv", ".tsv"}:
                frame = pd.read_csv(path, sep="\t" if suffix == ".tsv" else ",",
                                    dtype=str, keep_default_na=False, encoding="utf-8-sig")
            elif suffix in {".json", ".jsonl"}:
                content = path.read_text(encoding="utf-8-sig")
                value = [json.loads(line) for line in content.splitlines() if line.strip()] if suffix == ".jsonl" else json.loads(content)
                if isinstance(value, dict) and "questions" in value:
                    if value.get("schema_version") != QUESTIONS_SCHEMA_VERSION or not isinstance(value["questions"], list):
                        raise ValueError("Unsupported structured question document; use schema_version chameleon-questions-v1 and a questions array.")
                    value = value["questions"]
                if isinstance(value, list) and any(not isinstance(row, dict) for row in value):
                    raise ValueError("Each JSON question must be an object.")
                if isinstance(value, dict) and any(ALIASES.get(str(key), key) == "question" and pd.api.types.is_scalar(item)
                                                   for key, item in value.items()):
                    value = [value]
                frame = pd.DataFrame(value)
            elif suffix in {".xlsx", ".xlsm"}:
                frame = pd.read_excel(path, dtype=str, keep_default_na=False)
            else:
                raise ValueError("Use CSV, TSV, JSON, JSONL, or XLSX.")
            frame = _columns(frame, str(path))
            if frame.empty:
                raise ValueError("No questions found.")
            frames.append(frame)
        except (ValueError, OSError, ImportError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    if not frames:
        raise ValueError("No data files found. Provide --data questions.csv or import data first.")
    return normalize_original_data(pd.concat(frames, ignore_index=True), source="Input data")


def _json_value(value):
    if _missing(value):
        return None
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if hasattr(value, "tolist"):
        return _json_value(value.tolist())
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def questions_document(data: pd.DataFrame) -> dict:
    """Return the portable versioned JSON document shared by UI and CLI."""
    normalized = normalize_original_data(data)
    rows = []
    standard = {"question_id", "question_type", "question", "answer_options", "correct_answer", "subject"}
    for _, row in normalized.iterrows():
        record = {"question_id": row.question_id, "question_type": row.question_type,
                  "question_text": row.question, "answer_options": json.loads(row.answer_options),
                  "correct_answer": row.correct_answer, "subject": row.subject}
        record.update({key: _json_value(value) for key, value in row.items() if key not in standard})
        rows.append(record)
    document = {"schema_version": QUESTIONS_SCHEMA_VERSION, "questions": rows}
    # Reject nonfinite extra data rather than emit non-standard JSON.
    json.dumps(document, ensure_ascii=False, allow_nan=False)
    return document


def save_project_questions(project, data: pd.DataFrame) -> None:
    """Write the compatibility CSV, then atomically publish canonical JSON.

    Callers own project locking and any variant/review invalidation. A project
    with questions.json always reads that document; questions.csv is a mirror.
    """
    normalized = normalize_original_data(data)
    document = questions_document(normalized)
    directory = Path(project.original_data_dir)
    directory.mkdir(parents=True, exist_ok=True)
    staged_csv = directory / (".questions-" + uuid4().hex + ".csv.tmp")
    staged_json = directory / (".questions-" + uuid4().hex + ".json.tmp")
    try:
        normalized.to_csv(staged_csv, index=False, encoding="utf-8")
        staged_json.write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged_csv.replace(directory / "questions.csv")
        staged_json.replace(directory / "questions.json")
    finally:
        staged_csv.unlink(missing_ok=True)
        staged_json.unlink(missing_ok=True)


def load_project_questions(project) -> pd.DataFrame:
    """Read authoritative JSON once, or supported originals for legacy projects."""
    directory = Path(project.original_data_dir)
    canonical = directory / "questions.json"
    extensions = {".csv", ".tsv", ".json", ".jsonl", ".xlsx", ".xlsm"}
    paths = [canonical] if canonical.is_file() else sorted(path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in extensions)
    return load_original_files(paths)
