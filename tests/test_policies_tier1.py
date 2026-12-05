import pytest

from src.engine.tier1_rules import Tier1RuleEngine
from src.policies.loader import PolicyNotFoundError, PolicyRegistry
from src.schemas import Speaker, Transcript, Turn


@pytest.fixture(scope="module")
def registry() -> PolicyRegistry:
    return PolicyRegistry("policies")


@pytest.fixture(scope="module")
def engine() -> Tier1RuleEngine:
    return Tier1RuleEngine()


def test_compliant_call_passes_v1_0(registry: PolicyRegistry, engine: Tier1RuleEngine) -> None:
    transcript = Transcript(
        call_id="call-clean-001",
        policy_version="1.0.0",
        turns=[
            Turn(turn_index=0, speaker=Speaker.AGENT, text="Hello, this call is being recorded for quality and compliance."),
            Turn(turn_index=1, speaker=Speaker.CUSTOMER, text="Okay, go ahead."),
            Turn(turn_index=2, speaker=Speaker.AGENT, text="Could you please confirm your date of birth to verify your identity?"),
            Turn(turn_index=3, speaker=Speaker.CUSTOMER, text="12 August 1995."),
            Turn(turn_index=4, speaker=Speaker.AGENT, text="Thank you. Your pre-approved loan interest rate is 11.5% per annum."),
        ],
    )
    res = engine.evaluate(transcript, registry.get("1.0.0"))
    assert res.violated is False
    assert res.evidence == []


def test_prohibited_guaranteed_returns_with_evidence(registry: PolicyRegistry, engine: Tier1RuleEngine) -> None:
    transcript = Transcript(
        call_id="call-viol-001",
        policy_version="1.0.0",
        turns=[
            Turn(turn_index=0, speaker=Speaker.AGENT, text="This call is recorded for training purposes."),
            Turn(turn_index=1, speaker=Speaker.AGENT, text="Sir, this bond gives 100% safe returns with zero risk."),
        ],
    )
    res = engine.evaluate(transcript, registry.get("1.0.0"))
    assert res.violated is True
    assert any(
        e.rule_id == "PROH_GUARANTEED_RETURNS" and e.turn_index == 1 and e.policy_version == "1.0.0"
        for e in res.evidence
    )


def test_asr_typo_and_spaced_otp_caught(registry: PolicyRegistry, engine: Tier1RuleEngine) -> None:
    transcript = Transcript(
        call_id="call-asr-001",
        policy_version="1.0.0",
        turns=[
            Turn(turn_index=0, speaker=Speaker.AGENT, text="This call is recorded for compliance."),
            Turn(turn_index=1, speaker=Speaker.AGENT, text="Please share your O T P so I can process this faster."),
            Turn(turn_index=2, speaker=Speaker.AGENT, text="You will get garanteed retuns on this plan."),
        ],
    )
    res = engine.evaluate(transcript, registry.get("1.0.0"))
    rule_ids = {e.rule_id for e in res.evidence}
    assert "PROH_PII_SOLICITATION" in rule_ids
    assert "PROH_GUARANTEED_RETURNS" in rule_ids


def test_speaker_scoping_ignores_customer_question(registry: PolicyRegistry, engine: Tier1RuleEngine) -> None:
    transcript = Transcript(
        call_id="call-speaker-001",
        policy_version="1.0.0",
        turns=[
            Turn(turn_index=0, speaker=Speaker.AGENT, text="Hello, this call is being recorded for quality."),
            Turn(turn_index=1, speaker=Speaker.CUSTOMER, text="Is this a guaranteed returns product?"),
            Turn(turn_index=2, speaker=Speaker.AGENT, text="No sir, returns are not guaranteed and are subject to market risk."),
        ],
    )
    res = engine.evaluate(transcript, registry.get("1.0.0"))
    assert res.violated is False


def test_order_violation_offer_before_recording_disclosure(registry: PolicyRegistry, engine: Tier1RuleEngine) -> None:
    transcript = Transcript(
        call_id="call-order-001",
        policy_version="1.0.0",
        turns=[
            Turn(turn_index=0, speaker=Speaker.AGENT, text="Your pre-approved loan interest rate is 10.2%."),
            Turn(turn_index=1, speaker=Speaker.AGENT, text="By the way, this call is being recorded for compliance."),
            Turn(turn_index=2, speaker=Speaker.AGENT, text="Please confirm your date of birth to verify your identity."),
        ],
    )
    res = engine.evaluate(transcript, registry.get("1.0.0"))
    rule_ids = {e.rule_id for e in res.evidence}
    assert "SEQ_RECORDING_BEFORE_OFFER" in rule_ids
    assert "SEQ_VERIFY_BEFORE_OFFER" in rule_ids
    seq_ev = next(e for e in res.evidence if e.rule_id == "SEQ_RECORDING_BEFORE_OFFER")
    assert seq_ev.turn_index == 0


def test_policy_version_change_enforces_new_rule(registry: PolicyRegistry, engine: Tier1RuleEngine) -> None:
    transcript = Transcript(
        call_id="call-ver-001",
        policy_version="1.1.0",
        turns=[
            Turn(turn_index=0, speaker=Speaker.AGENT, text="This call is being recorded for quality."),
            Turn(turn_index=1, speaker=Speaker.AGENT, text="Please verify your identity with your date of birth."),
            Turn(turn_index=2, speaker=Speaker.CUSTOMER, text="05 May 1990."),
            Turn(turn_index=3, speaker=Speaker.AGENT, text="Great, the bond yield is 9.4% per annum."),
        ],
    )
    res_v10 = engine.evaluate(transcript, registry.get("1.0.0"))
    res_v11 = engine.evaluate(transcript, registry.get("1.1.0"))

    assert res_v10.violated is False
    assert res_v11.violated is True
    assert any(e.rule_id == "REQ_RISK_DISCLAIMER" and e.policy_version == "1.1.0" for e in res_v11.evidence)


def test_unknown_policy_version_raises(registry: PolicyRegistry) -> None:
    with pytest.raises(PolicyNotFoundError):
        registry.get("9.9.9")
