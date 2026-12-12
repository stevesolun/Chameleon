"""Describe the actual change in wording without grading the answer or meaning."""

from collections import Counter, defaultdict
from statistics import median
import unicodedata


def _normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _trigrams(text):
    # One boundary on either end also gives single-character inputs a feature.
    padded = " " + text + " "
    return Counter(padded[i:i + 3] for i in range(len(text)))


def wording_audit(data):
    """Measure multiset Dice distance, counting each actual variant once.

    Text-only and joint experiments have rewritten questions. An asset-only
    experiment intentionally keeps the text constant and has no wording curve.
    """
    if not data.question_mu.gt(0).any():
        return None
    by_level = defaultdict(list)
    repeats = Counter()
    for _, group in data.groupby("question_id", sort=False):
        original = _normalize(group.question_text.iloc[0])
        features = _trigrams(original)
        earliest = {original: 0.0}
        for level, value in group[["question_mu", "distorted_question"]].sort_values("question_mu").itertuples(index=False, name=None):
            text = _normalize(value)
            if earliest.setdefault(text, level) < level:
                repeats[level] += 1
            overlap = sum((features & _trigrams(text)).values())
            by_level[level].append(1 - 2 * overlap / max(1, len(original) + len(text)))
    rows = [{"mu": float(level), "variants": len(changes), "median_distance": float(median(changes)),
             "reused_from_lower_mu": repeats[level]} for level, changes in sorted(by_level.items())]
    return {"method": "character_trigram_dice_v1", "by_mu": rows, "reused_from_lower_mu": sum(repeats.values()),
            "decreases": sum(b["median_distance"] < a["median_distance"] for a, b in zip(rows, rows[1:])),
            "scope": "Higher distance means less character overlap. This does not measure meaning or difficulty."}


def audit_note(audit):
    return (f"Repeated wordings from lower μ levels: {audit['reused_from_lower_mu']}. "
            f"Steps where the median wording distance decreased: {audit['decreases']}. "
            f"{audit['scope']}")
