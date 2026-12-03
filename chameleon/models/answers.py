"""Deterministic multiple-choice parsing without access to the answer key.

The choice policy recognizes an unambiguous supplied choice, not free-form
reasoning. Raw model text and strict output-format compliance remain separate.
"""

import re
from dataclasses import dataclass
from typing import Mapping


ANSWER_PARSER_VERSION = "chameleon-choice-parser-v1"
ANSWER_POLICIES = ("strict", "choice")


@dataclass(frozen=True)
class ParsedChoice:
    label: str
    format_compliant: bool
    status: str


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
