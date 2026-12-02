"""Validate multiple-choice inputs before generating any paid API requests."""

import json
import re
from pathlib import Path
from typing import Iterable

import pandas as pd


ALIASES = {
    "q_id": "question_id", "id": "question_id", "qid": "question_id",
    "question_number": "question_id", "question_text": "question",
    "questiontext": "question", "original_q": "question", "original_question": "question",
    "text": "question", "options_json": "answer_options", "ans_options": "answer_options",
    "options": "answer_options", "choices": "answer_options", "answer": "correct_answer",
    "correct_ans": "correct_answer", "correct": "correct_answer", "solution": "correct_answer",
    "category": "subject", "domain": "subject", "specialty": "subject",
}


def _text(value):
    if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)):
        return ""
    return str(value).strip()


def _columns(df, source):
    renamed = df.copy()
    names = [str(c).strip().lower().replace(" ", "_").replace("-", "_") for c in df.columns]
    renamed.columns = [ALIASES.get(c, c) for c in names]
    duplicates = renamed.columns[renamed.columns.duplicated()].tolist()
    if duplicates:
        raise ValueError(f"{source}: ambiguous duplicate columns: {', '.join(duplicates)}")
    missing = {"question", "answer_options", "correct_answer"} - set(renamed.columns)
    if missing:
        raise ValueError(f"{source}: missing required columns: {', '.join(sorted(missing))}")
    return renamed


def normalize_original_data(df: pd.DataFrame, source: str = "data") -> pd.DataFrame:
    """Return canonical data or raise a row-specific, actionable ValueError.

    Options use the A-H labels understood by the evaluator. Existing multiple-answer
    datasets remain supported; the normal single-answer benchmark uses one label.
    Meaning preservation is a separate review step and is not inferred here.
    """
    data = _columns(df, source).reset_index(drop=True)
    if data.empty:
        raise ValueError(f"{source}: no questions found; add at least one data row.")
    ids = [_text(x) for x in data.get("question_id", pd.Series([""] * len(data)))]
    seen = set()
    for number, value in enumerate(ids, 2):
        if value and value in seen:
            raise ValueError(f"{source}: row {number}: duplicate question_id '{value}'. Use unique IDs.")
        if value:
            seen.add(value)
    records = []
    for index, row in data.iterrows():
        location = f"{source}: row {index + 2}"
        question = _text(row["question"])
        if not question:
            raise ValueError(f"{location}: question must not be blank.")
        options = row["answer_options"]
        try:
            if isinstance(options, str):
                options = json.loads(options)
        except (ValueError, TypeError) as exc:
            raise ValueError(f'{location}: answer_options must be a JSON object, e.g. {{"A":"Yes","B":"No"}}.') from exc
        if not isinstance(options, dict) or not 2 <= len(options) <= 8:
            raise ValueError(f"{location}: answer_options must contain 2 to 8 labeled choices (A-H).")
        cleaned = {}
        for key, value in options.items():
            label = _text(key).upper()
            if not re.fullmatch(r"[A-H]", label) or label in cleaned:
                raise ValueError(f"{location}: option labels must be unique letters A-H.")
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{location}: option {label} must contain nonblank text.")
            cleaned[label] = value.strip()
        answer = _text(row["correct_answer"]).upper()
        if not re.fullmatch(r"[A-H](?:\s*,\s*[A-H])*", answer):
            raise ValueError(f"{location}: correct_answer must be a choice label such as B (or A, D).")
        labels = {x.strip() for x in answer.split(",")}
        if not labels <= cleaned.keys():
            raise ValueError(f"{location}: correct_answer refers to a missing choice: {', '.join(sorted(labels - cleaned.keys()))}.")
        question_id = ids[index]
        if not question_id:
            number = index + 1
            question_id = f"q_{number:06d}"
            while question_id in seen:
                number += 1
                question_id = f"q_{number:06d}"
            seen.add(question_id)
        record = row.to_dict()
        record.update(question_id=question_id, question=question,
                      answer_options=json.dumps(cleaned, ensure_ascii=False),
                      correct_answer=", ".join(sorted(labels)), subject=_text(row.get("subject")) or "General")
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
                frame = pd.read_json(path, lines=suffix == ".jsonl", dtype=False)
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
