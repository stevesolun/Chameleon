"""
Distortion Constants - Single Source of Truth

All distortion-related constants, formulas, and rules are defined here.
This eliminates duplication across multiple files.
"""

import math
from typing import Dict, List

# ============================================================================
# MIU (μ) Distortion Rules
# ============================================================================

MIU_RULES: Dict[float, str] = {
    0.0: "NONE: Keep question exactly as is. No changes allowed.",
    0.1: "MINIMAL: Change only 1-2 words using simple synonyms. Keep EXACT sentence structure.",
    0.2: "LIGHT: Change 2-3 words with synonym replacements. Maintain sentence flow.",
    0.3: "MODERATE: Change 3-4 words. Some phrase restructuring allowed.",
    0.4: "HEAVY LEXICAL: Extensive vocabulary changes. Moderate restructuring.",
    0.5: "LIGHT MIXED: Combine lexical and structural changes.",
    0.6: "MODERATE MIXED: Significant changes. Different constructions allowed.",
    0.7: "HEAVY MIXED: Major restructuring. Can change voice.",
    0.8: "NEAR PARAPHRASE: Extensive restructuring. Different patterns.",
    0.9: "FULL PARAPHRASE: Reconstruct the stem with substantially different wording and syntax.",
    1.0: (
        "MAXIMUM: Rewrite the stem with the greatest readable change in wording and syntax. "
        "You may add a minor, unambiguous typo to an ordinary word. Preserve every "
        "technical term, entity, number, unit, negation and other answer-determining detail."
    ),
}

# Default miu values for distortion levels
DEFAULT_MIU_VALUES: List[float] = list(MIU_RULES)

# Default number of distortions per question per miu level
DEFAULT_DISTORTIONS_PER_QUESTION: int = 10

# ============================================================================
# Temperature Calculation Formula
# ============================================================================

def calculate_temperature(miu: float) -> float:
    """
    Calculate optimal temperature for distortion based on miu value.
    
    The formula combines three components:
    1. Exponential base: Higher miu = more temperature
    2. Sigmoid activation: Sharper increase around miu=0.5
    3. Paraphrase boost: Extra temperature for high miu (>=0.7)
    
    Args:
        miu: Distortion intensity (0.0 to 1.0)
    
    Returns:
        Temperature value (clamped to 0.1-1.5 for API compatibility)
    """
    if miu == 0.0:
        return 0.1
    
    # Component 1: Exponential base
    exp_component = 0.3 + (miu ** 1.5) * 1.2
    
    # Component 2: Sigmoid activation around miu=0.5
    sig_component = 0.3 * (1 / (1 + math.exp(-10 * (miu - 0.5))))
    
    # Component 3: Paraphrase boost for high miu
    para_component = 0.2 * ((miu - 0.7) / 0.3) ** 2 if miu >= 0.7 else 0
    
    # Combine and clamp
    temperature = exp_component + sig_component + para_component
    return round(max(0.1, min(1.5, temperature)), 2)


# ============================================================================
# Prompt Templates
# ============================================================================

DISTORTION_SYSTEM_PROMPT = """Rewrite only the question stem at the requested intensity.
Keep the task, meaning and correct answer set fixed. Preserve quantities, units, time frames,
negation, entities and qualifiers that determine the answer. Do not introduce facts, hints,
answer choices or explanations. Generate readable variants in the original language.
Use standard spelling unless the specified intensity explicitly permits a minor typo."""


def get_miu_rule(miu: float) -> str:
    """Use the nearest nonzero paraphrasing anchor for intermediate intensities."""
    if not 0.0 <= miu <= 1.0:
        raise ValueError("Distortion intensity must be between 0.0 and 1.0.")
    if miu in MIU_RULES:
        return MIU_RULES[miu]
    # The exact endpoints have distinct baseline and spelling policies.
    nearest = min((level for level in MIU_RULES if 0.0 < level < 1.0),
                  key=lambda level: abs(level - miu))
    return MIU_RULES[nearest]


def get_distortion_prompt(question: str, miu: float, n_distortions: int) -> str:
    """Request numbered rewrites for a single question."""
    return f"""{DISTORTION_SYSTEM_PROMPT}

Distortion rule for μ={miu}: {get_miu_rule(miu)}
Question: {question}

Return exactly {n_distortions} distinct variants as numbered lines.
Output only the numbered questions."""


def get_batch_distortion_prompt(questions: List[Dict[str, str]], miu: float, n_distortions: int) -> str:
    """Request numbered rewrites grouped by the question headings used by the batch parser."""
    question_block = "\n".join(f"Q{i}: {q['text']}" for i, q in enumerate(questions, 1))
    return f"""{DISTORTION_SYSTEM_PROMPT}

Distortion rule for μ={miu}: {get_miu_rule(miu)}
For each question, return exactly {n_distortions} distinct rewrites following that rule.
Keep the input order. Write the question heading (Q1:, Q2:, etc.) on a separate line.
Under each heading, write one numbered variant per line starting at 1.
Output only these headings and numbered questions.

Questions:
{question_block}"""


def get_retry_distortion_prompt(question: Dict, miu: float, needed: int) -> str:
    """Request only the missing variants for a question, excluding prior responses."""
    existing = "\n".join(f"- {variant}" for variant in question.get("existing", [])) or "(none)"
    return f"""{DISTORTION_SYSTEM_PROMPT}

Distortion rule for μ={miu}: {get_miu_rule(miu)}
Question: {question['text']}

Previously generated rewrites:
{existing}

Generate exactly {needed} additional distinct variants. Follow the distortion rule and
avoid repeating any prior rewrite. Output only numbered questions, one per line."""


# ============================================================================
# Evaluation Prompt (for target model)
# ============================================================================

EVALUATION_SYSTEM_PROMPT = """Select the correct answer or answers from the choices provided.
Respond with only the option letter for a single answer or a comma-separated list of letters
for multiple answers."""


def get_evaluation_prompt(question: str, choices: Dict[str, str]) -> str:
    """
    Generate a prompt for evaluating a question with the target model.
    
    The same domain-neutral instructions apply to the original and all rewrites.
    Handles both single (A, B, C, D) and multiple answer questions (A, D).
    
    Args:
        question: The (possibly distorted) question text
        choices: Dict mapping letters to choice text, e.g. {"A": "...", "B": "..."}
                 Keys can be lowercase or uppercase (treated the same)
    
    Returns:
        Formatted prompt string
    """
    # Normalize keys to uppercase for consistent display
    normalized_choices = {}
    for k, v in choices.items():
        key = k.strip().upper() if isinstance(k, str) else str(k).upper()
        # Handle keys like "A:" or "a:" - extract just the letter
        if key.endswith(':'):
            key = key[:-1]
        if len(key) == 1 and key in 'ABCDEFGH':
            normalized_choices[key] = v
    
    # Sort and format choices
    choices_text = "\n".join([f"{k}: {v}" for k, v in sorted(normalized_choices.items())])
    
    return f"""{EVALUATION_SYSTEM_PROMPT}

Question:
{question}

Options:
{choices_text}

Answer:"""


# ============================================================================
# API Configuration Defaults
# ============================================================================

API_DEFAULTS = {
    "mistral": {
        "base_url": "https://api.mistral.ai/v1/chat/completions",
        "default_model": "mistral-large-latest",
        "max_tokens": 8000,  # Increased default for longer responses
        "timeout": 120,
    },
    "openai": {
        "default_model": "gpt-5.1",
        "max_tokens": 4000,
        "timeout": 120,
    },
}

# Batch processing defaults
BATCH_DEFAULTS = {
    "questions_per_batch": 5,  # Questions per API call for distortion
    "workers_per_miu": 2,      # Parallel workers per miu level
    "max_retries": 3,          # Retry attempts for failed API calls
    "save_interval": 30,       # Seconds between auto-saves
}


def calculate_max_tokens(questions: list, n_distortions: int, miu: float = 0.5, buffer_pct: float = 0.20) -> int:
    """
    Calculate max_tokens dynamically based on question length and miu.
    
    Higher miu = more paraphrasing = potentially longer output.
    
    Length multiplier by miu:
    - miu 0.0-0.3: 1.2x (minimal changes, similar length)
    - miu 0.4-0.6: 1.4x (moderate changes)
    - miu 0.7-1.0: 1.6x (heavy paraphrasing, can be longer)
    
    Args:
        questions: List of question dicts with 'text' key
        n_distortions: Number of distortions per question
        miu: Distortion intensity (0.0-1.0)
        buffer_pct: Additional buffer percentage (default 20%)
    
    Returns:
        Recommended max_tokens for the API call
    """
    # Length multiplier based on miu (higher miu = more expansion allowed)
    if miu <= 0.3:
        length_multiplier = 1.2
    elif miu <= 0.6:
        length_multiplier = 1.4
    else:
        length_multiplier = 1.6
    
    # Estimate tokens (roughly 1.5 tokens per word for English)
    total_words = sum(len(q.get('text', '').split()) for q in questions)
    
    # Each question needs N distortions, each distortion ~multiplier * original length
    # Plus formatting overhead (~20 tokens per distortion for "Q1:", "1.", "2.", newlines etc.)
    estimated_output_words = total_words * length_multiplier * n_distortions
    formatting_overhead = len(questions) * n_distortions * 20  # Q markers + numbering + newlines
    
    # Convert words to tokens (1.5x for safety) and add buffer
    estimated_tokens = int((estimated_output_words * 1.5 + formatting_overhead) * (1 + buffer_pct))
    
    # Clamp between reasonable bounds
    min_tokens = 2000  # Minimum for any reasonable response
    max_tokens = 16000  # Mistral large supports up to 32k context
    
    return max(min_tokens, min(estimated_tokens, max_tokens))

