"""Invariants for modality extension contracts, without media dependencies."""

from dataclasses import replace

import unittest

from chameleon.modalities import (
    BenchmarkItem,
    BenchmarkModality,
    BenchmarkVariant,
    MediaAsset,
    PerturbationAxis,
    PerturbationPlan,
    ReviewDecision,
    TransformRecord,
    available_modalities,
    require_approved_variant,
    require_available_modality,
    validate_variant_structure,
)


def image_item():
    return BenchmarkItem(
        question_id="cats-1",
        question="How many cats are in the image?",
        choices=(("A", "One"), ("B", "Two")),
        correct_answer="B",
        modality=BenchmarkModality.IMAGE,
        assets=(MediaAsset("cats.png", "a" * 64, "image/png"),),
        invariants=("Exactly two distinguishable cats remain visible.",),
    )


class TestModalityContracts(unittest.TestCase):
    def test_rejects_invalid_strength(self):
        for value in [-0.1, 1.1, float("nan"), float("inf"), True, "0.3"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                PerturbationPlan(question_mu=value)

    def test_independent_axes(self):
        assert PerturbationPlan().axis == PerturbationAxis.BASELINE
        assert PerturbationPlan(1, 0).axis == PerturbationAxis.QUESTION
        assert PerturbationPlan(0, 0.4).axis == PerturbationAxis.MEDIA
        assert PerturbationPlan(0.2, 0.8).axis == PerturbationAxis.JOINT


    def test_baseline_cannot_change_question_or_media(self):
        original = image_item()
        validate_variant_structure(original, BenchmarkVariant(original, PerturbationPlan()))
        with self.assertRaisesRegex(ValueError, "Question changes"):
            validate_variant_structure(original, BenchmarkVariant(
                replace(original, question="Count the cats."), PerturbationPlan()))
        with self.assertRaisesRegex(ValueError, "Media changes"):
            validate_variant_structure(original, BenchmarkVariant(
                replace(original, assets=(MediaAsset("flip.png", "b" * 64, "image/png"),)),
                PerturbationPlan()))


    def test_question_only_variant_preserves_assets_and_ground_truth(self):
        original = image_item()
        variant = BenchmarkVariant(
            replace(original, question="What is the number of cats pictured?"),
            PerturbationPlan(question_mu=0.5),
            (TransformRecord("paraphrase", "v1", '{"temperature": 0.2}', seed=2),),
        )
        validate_variant_structure(original, variant)
        with self.assertRaisesRegex(ValueError, "correct_answer"):
            validate_variant_structure(original, replace(variant, item=replace(variant.item, correct_answer="A")))
        with self.assertRaisesRegex(ValueError, "choices"):
            validate_variant_structure(original, replace(variant, item=replace(
                variant.item, choices=(("A", "Two"), ("B", "One")))))


    def test_joint_variant_requires_both_channels_to_change(self):
        original = image_item()
        variant = BenchmarkVariant(
            replace(original, question="Count the cats shown."),
            PerturbationPlan(0.5, 0.5),
            (TransformRecord("joint", "v1"),),
        )
        with self.assertRaisesRegex(ValueError, "Media changes"):
            validate_variant_structure(original, variant)
        variant = replace(variant, item=replace(
            variant.item, assets=(MediaAsset("flip.png", "b" * 64, "image/png"),)))
        validate_variant_structure(original, variant)


    def test_review_is_bound_to_exact_variant_and_has_named_rationale(self):
        original = image_item()
        variant = BenchmarkVariant(
            replace(original, question="How many cats are shown?"), PerturbationPlan(0.4),
            (TransformRecord("paraphrase", "v1"),))
        decision = ReviewDecision(variant.fingerprint(), True, "human:reviewer-1", "Both cats remain countable.")
        require_approved_variant(original, variant, decision)
        changed = replace(variant, item=replace(variant.item, question="How many animals are shown?"))
        with self.assertRaisesRegex(ValueError, "different version"):
            require_approved_variant(original, changed, decision)
        with self.assertRaisesRegex(ValueError, "reviewer"):
            require_approved_variant(original, variant, replace(decision, approved=False))


    def test_text_pipeline_has_no_media_axis(self):
        original = BenchmarkItem("q1", "What is two plus two?", (("A", "3"), ("B", "4")), "B")
        variant = BenchmarkVariant(original, PerturbationPlan(media_mu=0.2), (TransformRecord("blur", "v1"),))
        with self.assertRaisesRegex(ValueError, "require a media"):
            validate_variant_structure(original, variant)


    def test_only_text_is_advertised_as_executable(self):
        assert available_modalities() == (BenchmarkModality.TEXT,)
        require_available_modality(BenchmarkModality.TEXT)
        for modality in (BenchmarkModality.IMAGE, BenchmarkModality.AUDIO, BenchmarkModality.VIDEO, BenchmarkModality.TIME_SERIES, BenchmarkModality.SENSOR):
            with self.assertRaisesRegex(NotImplementedError, "planned"):
                require_available_modality(modality)


    def test_nested_input_containers_are_immutable(self):
        choices = [["A", "3"], ["B", "4"]]
        original = BenchmarkItem("q1", "Two plus two?", choices, "B")
        choices[1][1] = "5"
        assert original.choices[1][1] == "4"
