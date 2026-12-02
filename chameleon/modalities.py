"""Contracts for future modality modules. Only the text pipeline runs today.

These immutable records describe paired experiments; they neither transform media
nor establish semantic equivalence. A task-aware validator must approve each
variant separately. Target adapters receive no answer key.
"""

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Protocol, Tuple


class BenchmarkModality(str, Enum):
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"
    TIME_SERIES = "time_series"
    SENSOR = "sensor"


class PerturbationAxis(str, Enum):
    BASELINE = "baseline"
    QUESTION = "question"
    MEDIA = "media"
    JOINT = "joint"


@dataclass(frozen=True)
class MediaAsset:
    """Reference to immutable content; adapters decide how to read the asset."""

    uri: str
    sha256: str
    media_type: str

    def __post_init__(self):
        if not self.uri.strip() or not self.media_type.strip():
            raise ValueError("Media assets need a location and media type.")
        if not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError("sha256 must be the lowercase SHA-256 hash of the asset bytes.")


@dataclass(frozen=True)
class BenchmarkItem:
    """One ground-truth item. `invariants` state what transformations must preserve."""

    question_id: str
    question: str
    choices: Tuple[Tuple[str, str], ...]
    correct_answer: str
    modality: BenchmarkModality = BenchmarkModality.TEXT
    assets: Tuple[MediaAsset, ...] = ()
    invariants: Tuple[str, ...] = ()

    def __post_init__(self):
        # Freeze caller-provided lists as well as the dataclass itself.
        object.__setattr__(self, "choices", tuple(tuple(pair) for pair in self.choices))
        object.__setattr__(self, "assets", tuple(self.assets))
        object.__setattr__(self, "invariants", tuple(self.invariants))
        object.__setattr__(self, "modality", BenchmarkModality(self.modality))
        if not self.question_id.strip() or not self.question.strip():
            raise ValueError("Question ID and question must be nonblank.")
        if not 2 <= len(self.choices) <= 8:
            raise ValueError("Provide 2 to 8 choices.")
        labels = []
        for pair in self.choices:
            if len(pair) != 2:
                raise ValueError("Each choice must contain its label and text.")
            label, text = pair
            if not isinstance(label, str) or not re.fullmatch(r"[A-H]", label):
                raise ValueError("Choice labels must be unique uppercase letters A-H.")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Choice text must be nonblank.")
            labels.append(label)
        if len(set(labels)) != len(labels) or self.correct_answer not in labels:
            raise ValueError("Use unique choice labels and exactly one correct choice.")
        if any(not isinstance(asset, MediaAsset) for asset in self.assets):
            raise ValueError("Assets must be MediaAsset records.")
        if self.modality == BenchmarkModality.TEXT and self.assets:
            raise ValueError("Text items do not contain media assets.")
        if self.modality != BenchmarkModality.TEXT and not self.assets:
            raise ValueError("A media or sensor item needs at least one asset.")
        if any(not isinstance(rule, str) or not rule.strip() for rule in self.invariants):
            raise ValueError("Task invariants must be nonblank descriptions.")


@dataclass(frozen=True)
class PerturbationPlan:
    """Independent strengths in [0, 1]; zero always means unchanged input."""

    question_mu: float = 0.0
    media_mu: float = 0.0

    def __post_init__(self):
        for value in (self.question_mu, self.media_mu):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("Perturbation strengths must be finite numbers in [0, 1].")
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Perturbation strengths must be finite numbers in [0, 1].")

    @property
    def axis(self) -> PerturbationAxis:
        if self.question_mu and self.media_mu:
            return PerturbationAxis.JOINT
        if self.question_mu:
            return PerturbationAxis.QUESTION
        if self.media_mu:
            return PerturbationAxis.MEDIA
        return PerturbationAxis.BASELINE


@dataclass(frozen=True)
class TransformRecord:
    """Reproducible transform identity and JSON parameters, without credentials."""

    name: str
    version: str
    parameters_json: str = "{}"
    seed: int = 0

    def __post_init__(self):
        if not self.name.strip() or not self.version.strip():
            raise ValueError("Transform provenance needs a name and version.")
        parameters = json.loads(self.parameters_json)
        if not isinstance(parameters, dict):
            raise ValueError("Transform parameters must be a JSON object.")
        object.__setattr__(self, "parameters_json", json.dumps(parameters, sort_keys=True, allow_nan=False))


@dataclass(frozen=True)
class BenchmarkVariant:
    item: BenchmarkItem
    plan: PerturbationPlan
    provenance: Tuple[TransformRecord, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "provenance", tuple(self.provenance))
        if any(not isinstance(record, TransformRecord) for record in self.provenance):
            raise ValueError("Provenance must contain TransformRecord entries.")

    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, ensure_ascii=False, allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ReviewDecision:
    """Approval bound to one exact variant; changing it requires another review."""

    variant_fingerprint: str
    approved: bool
    reviewer: str
    reason: str


def validate_variant_structure(original: BenchmarkItem, variant: BenchmarkVariant) -> None:
    """Reject broken pairings. Passing does not establish semantic equivalence."""
    item, plan = variant.item, variant.plan
    for field in ("question_id", "choices", "correct_answer", "modality", "invariants"):
        if getattr(original, field) != getattr(item, field):
            raise ValueError(f"A variant must preserve {field} exactly.")
    if original.modality == BenchmarkModality.TEXT and plan.media_mu:
        raise ValueError("Media perturbations require a media or sensor modality.")
    question_changed = original.question != item.question
    media_changed = tuple((a.sha256, a.media_type) for a in original.assets) != tuple(
        (a.sha256, a.media_type) for a in item.assets
    )
    if question_changed != bool(plan.question_mu):
        raise ValueError("Question changes must match question_mu; μ=0 means unchanged.")
    if media_changed != bool(plan.media_mu):
        raise ValueError("Media changes must match media_mu; μ=0 means unchanged bytes.")
    if plan.axis != PerturbationAxis.BASELINE and not variant.provenance:
        raise ValueError("A transformed variant needs reproducible provenance.")


def require_approved_variant(
    original: BenchmarkItem, variant: BenchmarkVariant, decision: ReviewDecision
) -> None:
    validate_variant_structure(original, variant)
    if decision.variant_fingerprint != variant.fingerprint():
        raise ValueError("This review belongs to a different version of the variant.")
    if decision.approved is not True or not decision.reviewer.strip() or not decision.reason.strip():
        raise ValueError("A named task-aware reviewer must approve the variant with a reason.")


class VariantGenerator(Protocol):
    def generate(self, original: BenchmarkItem, plan: PerturbationPlan) -> BenchmarkVariant: ...


class SemanticValidator(Protocol):
    def review(self, original: BenchmarkItem, variant: BenchmarkVariant) -> ReviewDecision: ...


class TargetAdapter(Protocol):
    # Deliberately exclude `correct_answer`, invariants, and the reviewer rationale.
    def answer(
        self, question: str, choices: Tuple[Tuple[str, str], ...], assets: Tuple[MediaAsset, ...]
    ) -> str: ...


def available_modalities() -> Tuple[BenchmarkModality, ...]:
    """Executable built-in pipelines, not merely schema-supported values."""
    return (BenchmarkModality.TEXT,)


def require_available_modality(modality: BenchmarkModality) -> None:
    if BenchmarkModality(modality) not in available_modalities():
        raise NotImplementedError(
            f"The {BenchmarkModality(modality).value} module is planned; only text evaluation runs today."
        )
