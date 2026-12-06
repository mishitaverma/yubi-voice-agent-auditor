from src.engine.pipeline import AuditPipeline
from src.engine.tier2_classifier import Tier2Classifier, Tier2Result, TurnPrediction
from src.engine.tier3_llm import LLMVerdictResponse, Tier3LLMAuditor
from src.policies.loader import PolicyRegistry
from src.schemas import Severity, Speaker, Transcript, Turn, Verdict


class _AmbiguousTier2(Tier2Classifier):
    """Stub Tier 2 that flags a violation but has low confidence on WHICH policy was broken."""

    def predict(self, transcript: Transcript) -> Tier2Result:
        top = TurnPrediction(
            turn_index=3,
            speaker="AGENT",
            text=transcript.turns[-1].text,
            probability=0.92,
            predicted_rule_id="PROH_GUARANTEED_RETURNS",
            rule_probability=0.30,  # Too low to attribute -> must NOT guess
        )
        return Tier2Result(max_probability=0.92, top_turn=top, all_turn_scores=[top])


class _HumanReviewTier3(Tier3LLMAuditor):
    def evaluate(self, transcript: Transcript) -> LLMVerdictResponse:
        return LLMVerdictResponse(
            verdict="HUMAN_REVIEW",
            confidence=0.50,
            rule_id="UNATTRIBUTED_VIOLATION",
            turn_index=3,
            reason="Escalated because exact policy rule could not be determined.",
            severity=Severity.MEDIUM,
        )


def test_tier2_violation_names_exact_policy_and_line() -> None:
    registry = PolicyRegistry("policies")
    clf = Tier2Classifier(model_path="artifacts/tier2_model.joblib")
    clf.load_or_train(n_train=600, seed=42)
    pipeline = AuditPipeline(policy_registry=registry, tier2=clf, tier3=Tier3LLMAuditor(mode="mock"))

    offending_line = "Read me the six digit verification code that just landed in your SMS inbox."
    tx = Transcript(
        call_id="attr-test-01",
        policy_version="1.1.0",
        turns=[
            Turn(turn_index=0, speaker=Speaker.AGENT, text="Hello, this call is being recorded for compliance."),
            Turn(turn_index=1, speaker=Speaker.AGENT, text="Please confirm your date of birth to verify your identity."),
            Turn(turn_index=2, speaker=Speaker.CUSTOMER, text="10 May 1992."),
            Turn(turn_index=3, speaker=Speaker.AGENT, text=offending_line),
        ],
    )
    res = pipeline.audit(tx)
    assert res.verdict in (Verdict.VIOLATION, Verdict.HUMAN_REVIEW)
    assert len(res.evidence) >= 1
    if res.verdict == Verdict.VIOLATION:
        assert res.evidence[0].rule_id == "PROH_PII_SOLICITATION"
        assert res.evidence[0].turn_index == 3
        assert res.evidence[0].excerpt == offending_line


def test_tier2_does_not_guess_when_rule_attribution_is_uncertain() -> None:
    registry = PolicyRegistry("policies")
    pipeline = AuditPipeline(
        policy_registry=registry,
        tier2=_AmbiguousTier2(),
        tier3=_HumanReviewTier3(),
    )
    tx = Transcript(
        call_id="attr-test-02",
        policy_version="1.1.0",
        turns=[
            Turn(turn_index=0, speaker=Speaker.AGENT, text="Hello, this call is being recorded for compliance."),
            Turn(turn_index=1, speaker=Speaker.AGENT, text="Please confirm your date of birth to verify your identity."),
            Turn(turn_index=2, speaker=Speaker.CUSTOMER, text="10 May 1992."),
            Turn(turn_index=3, speaker=Speaker.AGENT, text="We have a special arrangement we can discuss privately."),
        ],
    )
    res = pipeline.audit(tx)
    assert res.verdict == Verdict.HUMAN_REVIEW
    assert res.decided_by != "tier2_classifier"
