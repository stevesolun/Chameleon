"""Deterministic choice parsing and normalized exact reference matching.

Parsing never sees the answer key. Reference comparison occurs after inference;
it does not perform semantic grading. Label-format compliance is MC-only.
"""

import re
import unicodedata
from dataclasses import dataclass
from typing import Mapping, Optional


ANSWER_PARSER_VERSION = "chameleon-answer-parser-v2"
ANSWER_POLICIES = ("strict", "choice")
QUESTION_TYPES = ("multiple_choice", "reference_answer")
REFERENCE_MATCH_RULE = "Unicode NFC normalization, case folding, and collapsed surrounding/internal whitespace; punctuation, mathematical notation and units remain significant. No semantic or LLM grading."


@dataclass(frozen=True)
class ParsedChoice:
    label: str
    format_compliant: bool
    status: str


@dataclass(frozen=True)
class ParsedAnswer:
    value: str
    format_compliant: Optional[bool]
    status: str
    valid: bool


def normalize_reference_answer(value: str) -> str:
    """Canonical text equality, deliberately preserving math and punctuation."""
    if not isinstance(value, str):
        raise TypeError("A reference answer must be a string.")
    return unicodedata.normalize("NFC", " ".join(unicodedata.normalize("NFC", value).split()).casefold())


def parse_answer(raw: str, options: Mapping[str, str], question_type: str = "multiple_choice", policy: str = "strict") -> ParsedAnswer:
    """Parse an answer without seeing the ground truth."""
    if question_type not in QUESTION_TYPES:
        raise ValueError("question_type must be multiple_choice or reference_answer.")
    if policy not in ANSWER_POLICIES:
        raise ValueError("answer_policy must be strict or choice.")
    if question_type == "multiple_choice":
        parsed = parse_choice(raw, options, policy)
        return ParsedAnswer(parsed.label, parsed.format_compliant, parsed.status, bool(parsed.label))
    if options:
        raise ValueError("Reference-answer questions must not contain answer choices.")
    value = normalize_reference_answer(raw)
    return ParsedAnswer(value, None, "normalized_reference_answer" if value else "empty_reference_response", bool(value))


def answer_is_correct(parsed: ParsedAnswer, expected_answer: str, question_type: str = "multiple_choice") -> bool:
    """Compare only after inference; never pass the reference to an adapter."""
    if question_type not in QUESTION_TYPES:
        raise ValueError("question_type must be multiple_choice or reference_answer.")
    expected = normalize_reference_answer(expected_answer) if question_type == "reference_answer" else expected_answer.strip().upper()
    return parsed.valid and parsed.value == expected


def _normalized(value: str) -> str:
    return " ".join(value.split()).casefold()


def parse_choice(raw: str, options: Mapping[str, str], policy: str = "strict") -> ParsedChoice:
    """Parse only a label, matching label/text pair, or unique exact choice text.

    Strict preserves the historical label-only contract, including harmless
    surrounding punctuation. Choice additionally accepts ``A: Paris`` when A's
    option is Paris, or Paris alone when exactly one supplied option matches.
    Text comparisons ignore only case and whitespace. Contradictory label/text,
    explanations and ambiguous choice text are rejected. No answer key enters
    this function, so parsing cannot favor the correct choice.
    """
    if policy not in ANSWER_POLICIES:
        raise ValueError("answer_policy must be strict or choice.")
    if not isinstance(raw, str):
        raise TypeError("The model answer must be a string.")
    candidate = raw.strip()
    strict = re.fullmatch(r"[\s`*\[\(]*([A-H])[\s`*\]\)\.:]*", candidate.upper())
    if strict and strict.group(1) in options:
        return ParsedChoice(strict.group(1), True, "label_only")
    if policy == "strict":
        return ParsedChoice("", False, "invalid_strict_format")
    labeled = re.fullmatch(r"([A-H])(?:\s*[:.)]\s*|\s+-\s+)(.+)", candidate, re.IGNORECASE | re.DOTALL)
    if labeled:
        label, text = labeled.group(1).upper(), labeled.group(2)
        if label in options and _normalized(text) == _normalized(options[label]):
            return ParsedChoice(label, False, "label_and_exact_option")
        return ParsedChoice("", False, "contradictory_or_unknown_label_text")
    matches = [label for label, text in options.items() if _normalized(candidate) == _normalized(text)]
    if len(matches) == 1:
        return ParsedChoice(matches[0], False, "unique_exact_option_text")
    return ParsedChoice("", False, "ambiguous_option_text" if len(matches) > 1 else "unrecognized_response")
