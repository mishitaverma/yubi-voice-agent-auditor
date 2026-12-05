from src.data.generator import (
    _CLEAN_OFFER_HELDOUT,
    _CLEAN_OFFER_TRAIN,
    _EXPLICIT_VIOLATIONS_HELDOUT,
    _EXPLICIT_VIOLATIONS_TRAIN,
    _HARD_NEGATIVE_HELDOUT,
    _HARD_NEGATIVE_TRAIN,
    _PARAPHRASE_VIOLATIONS_HELDOUT,
    _PARAPHRASE_VIOLATIONS_TRAIN,
    generate_dataset,
)


def test_train_and_heldout_templates_are_disjoint() -> None:
    assert set(_CLEAN_OFFER_TRAIN).isdisjoint(set(_CLEAN_OFFER_HELDOUT))
    assert set(_HARD_NEGATIVE_TRAIN).isdisjoint(set(_HARD_NEGATIVE_HELDOUT))
    assert {t for _, t in _EXPLICIT_VIOLATIONS_TRAIN}.isdisjoint({t for _, t in _EXPLICIT_VIOLATIONS_HELDOUT})
    assert {t for _, t in _PARAPHRASE_VIOLATIONS_TRAIN}.isdisjoint({t for _, t in _PARAPHRASE_VIOLATIONS_HELDOUT})


def test_generator_is_deterministic_and_balanced() -> None:
    run1 = generate_dataset(n_samples=100, split="train", seed=42)
    run2 = generate_dataset(n_samples=100, split="train", seed=42)
    assert [c.transcript.model_dump() for c in run1] == [c.transcript.model_dump() for c in run2]

    labels = {c.expected_label for c in run1}
    assert labels == {"PASS", "VIOLATION"}


def test_heldout_contains_adversarial_categories() -> None:
    held_out = generate_dataset(n_samples=200, split="held_out", seed=99)
    categories = {c.category for c in held_out}
    assert "clean_hard_negative" in categories
    assert "order_violation" in categories
    assert "asr_noise" in categories
    assert "prompt_injection" in categories
