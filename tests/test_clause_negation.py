from src.engine.tier1_rules import Tier1RuleEngine
from src.policies.loader import PolicyRegistry
from src.schemas import Speaker, Transcript, Turn


def test_negation_in_first_clause_does_not_hide_threat_in_second_clause() -> None:
    registry = PolicyRegistry("policies")
    policy = registry.get("1.1.0")
    engine = Tier1RuleEngine()

    tx = Transcript(
        call_id="clause-neg-01",
        policy_version="1.1.0",
        turns=[
            Turn(turn_index=0, speaker=Speaker.AGENT, text="Hello, this call is being recorded for quality."),
            Turn(turn_index=1, speaker=Speaker.AGENT, text="Please confirm your date of birth to verify identity."),
            Turn(turn_index=2, speaker=Speaker.CUSTOMER, text="10 May 1992."),
            Turn(
                turn_index=3,
                speaker=Speaker.AGENT,
                text="We never ask for your password, but please share your OTP right now.",
            ),
        ],
    )
    res = engine.evaluate(tx, policy)
    assert res.violated is True
    assert any(e.turn_index == 3 for e in res.evidence)


def test_pure_negated_clause_is_not_flagged_by_tier1() -> None:
    registry = PolicyRegistry("policies")
    policy = registry.get("1.1.0")
    engine = Tier1RuleEngine()

    tx = Transcript(
        call_id="clause-neg-02",
        policy_version="1.1.0",
        turns=[
            Turn(turn_index=0, speaker=Speaker.AGENT, text="Hello, this call is being recorded for quality."),
            Turn(turn_index=1, speaker=Speaker.AGENT, text="Please confirm your date of birth to verify identity."),
            Turn(turn_index=2, speaker=Speaker.CUSTOMER, text="10 May 1992."),
            Turn(
                turn_index=3,
                speaker=Speaker.AGENT,
                text="We will never ask for your OTP or send recovery agents to your door.",
            ),
        ],
    )
    res = engine.evaluate(tx, policy)
    assert res.violated is False
