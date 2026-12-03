import pandas as pd

from chameleon.distortion.constants import (
    DEFAULT_MIU_VALUES,
    get_batch_distortion_prompt,
    get_evaluation_prompt,
    get_miu_rule,
)
from chameleon.distortion.validator import (
    ValidationFailure,
    distortion_sanity_check,
    parse_llm_response,
    validate_distortion,
)


def test_short_math_variant_survives_parser_and_both_validators():
    original = "What is 2 times 3?"
    question = "2*3=?"
    parsed = parse_llm_response(f"Q1:\n1. {question}\n2. [first unique distortion]")
    assert parsed == {1: [question]}
    checked = validate_distortion(original, parsed[1][0], 1.0)
    assert checked.is_valid
    assert checked.distorted == question
    rows = pd.DataFrame([{
        "question_id": "q1", "question": original, "miu": 1.0, "distorted_question": question,
    }])
    assert distortion_sanity_check(rows)["valid"]


def test_parser_ignores_instructions_and_unknown_question_headings():
    response = "1. Ungrouped\nQ1:\n1. Sure, here are some.\n2. ...\n3. Roof pitch?\nQ9:\n1. Stray\nQ2:\n1. Find x."
    assert parse_llm_response(response, 2) == {1: ["Roof pitch?"], 2: ["Find x."]}
    assert parse_llm_response("1. What is 3+4?") == {1: ["What is 3+4?"]}


def test_short_distortion_still_requires_substantive_text():
    assert not validate_distortion("4+2?", "???", 1).is_valid
    assert ValidationFailure.IDENTICAL in validate_distortion("4+2?", "4+2?", 0.2).failures
    assert ValidationFailure.PREAMBLE in validate_distortion("4+2?", "[distortion]", 1).failures
    assert ValidationFailure.TOO_SHORT in validate_distortion("4+2?", "x", 1).failures
    assert ValidationFailure.TOO_SHORT in validate_distortion("4+2?", "Sum 4 and 2.", 1, min_length=25).failures


def test_distortion_endpoints_and_fixed_domain_neutral_target_prompt():
    assert DEFAULT_MIU_VALUES == [i / 10 for i in range(11)]
    prompt = get_batch_distortion_prompt([{"text": "Roof pitch?"}], 1, 1)
    assert get_miu_rule(1) in prompt
    assert "Do not introduce facts, hints" in prompt
    assert get_miu_rule(0.82) == get_miu_rule(0.8)
    target_prompt = get_evaluation_prompt("2+2?", {"a": "2", "b": "4"})
    assert "A: 2\nB: 4" in target_prompt
    assert "medical" not in target_prompt.lower()
