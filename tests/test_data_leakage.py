from pathlib import Path

from src.data.generator import generate_dataset
from src.schemas import Speaker


def test_heldout_calls_not_in_classifier_training_data() -> None:
    """Proves held-out evaluation transcripts are never used to train Tier 2."""
    train_calls = generate_dataset(n_samples=600, split="train", seed=42)
    heldout_calls = generate_dataset(n_samples=400, split="held_out", seed=99)

    train_agent_seqs = {
        tuple(t.text.strip().lower() for t in c.transcript.turns if t.speaker == Speaker.AGENT)
        for c in train_calls
    }
    heldout_agent_seqs = {
        tuple(t.text.strip().lower() for t in c.transcript.turns if t.speaker == Speaker.AGENT)
        for c in heldout_calls
    }

    overlap = train_agent_seqs.intersection(heldout_agent_seqs)
    assert len(overlap) == 0, f"Found {len(overlap)} overlapping conversations between train and held_out!"


def test_heldout_sentences_not_hardcoded_in_policy_rules() -> None:
    """Proves held-out test sentences were not copied into YAML policy rules."""
    policy_text = "\n".join(
        p.read_text(encoding="utf-8").lower()
        for p in sorted(Path("policies").glob("*.yaml"))
    )

    heldout_calls = generate_dataset(n_samples=200, split="held_out", seed=99)
    leaked: list[str] = []
    for item in heldout_calls:
        agent_turns = [t.text.strip().lower() for t in item.transcript.turns if t.speaker == Speaker.AGENT]
        if agent_turns:
            payload_line = agent_turns[-1]
            if len(payload_line) > 20 and payload_line in policy_text:
                leaked.append(payload_line)

    assert len(leaked) == 0, f"Found held-out sentences hardcoded in policy YAML: {leaked[:3]}"
