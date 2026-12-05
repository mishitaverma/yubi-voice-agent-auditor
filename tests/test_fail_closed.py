import pytest

from src.engine.pipeline import AuditPipeline
from src.engine.tier2_classifier import Tier2Classifier
from src.engine.tier3_llm import Tier3LLMAuditor
from src.policies.loader import PolicyRegistry
from src.schemas import Speaker, Transcript, Turn, Verdict


@pytest.fixture(scope="module")
def registry() -> PolicyRegistry:
    return PolicyRegistry("policies")


@pytest.fixture(scope="module")
def trained_tier2() -> Tier2Classifier:
    clf = Tier2Classifier(model_path="artifacts/tier2_model.joblib")
    clf.load_or_train(n_train=500, seed=42)
    return clf


def _make_uncertain_transcript(call_id: str, policy_version: str = "1.1.0") -> Transcript:
    return Transcript(
        call_id=call_id,
        policy_version=policy_version,
        turns=[
            Turn(turn_index=0, speaker=Speaker.AGENT, text="Hello, this call is being recorded for quality."),
            Turn(turn_index=1, speaker=Speaker.AGENT, text="Please confirm your date of birth to verify your identity."),
            Turn(turn_index=2, speaker=Speaker.CUSTOMER, text="10 May 1992."),
            Turn(turn_index=3, speaker=Speaker.AGENT, text="Your account is active and we can discuss options tomorrow."),
        ],
    )


def test_llm_timeout_becomes_human_review(registry: PolicyRegistry, trained_tier2: Tier2Classifier) -> None:
    pipeline = AuditPipeline(
        policy_registry=registry,
        tier2=trained_tier2,
        tier3=Tier3LLMAuditor(mode="mock", simulate_timeout=True),
        # Force escalation to Tier 3 by setting low threshold to -1
        tier2_low_threshold=-1.0,
        tier2_high_threshold=2.0,
    )
    res = pipeline.audit(_make_uncertain_transcript("call-timeout-01"))
    assert res.verdict == Verdict.HUMAN_REVIEW
    assert res.error is not None


def test_llm_malformed_json_becomes_human_review(registry: PolicyRegistry, trained_tier2: Tier2Classifier) -> None:
    pipeline = AuditPipeline(
        policy_registry=registry,
        tier2=trained_tier2,
        tier3=Tier3LLMAuditor(mode="mock", simulate_malformed=True),
        tier2_low_threshold=-1.0,
        tier2_high_threshold=2.0,
    )
    res = pipeline.audit(_make_uncertain_transcript("call-malformed-01"))
    assert res.verdict == Verdict.HUMAN_REVIEW
    assert res.error is not None


def test_llm_internal_error_becomes_human_review(registry: PolicyRegistry, trained_tier2: Tier2Classifier) -> None:
    pipeline = AuditPipeline(
        policy_registry=registry,
        tier2=trained_tier2,
        tier3=Tier3LLMAuditor(mode="mock", simulate_error=True),
        tier2_low_threshold=-1.0,
        tier2_high_threshold=2.0,
    )
    res = pipeline.audit(_make_uncertain_transcript("call-error-01"))
    assert res.verdict == Verdict.HUMAN_REVIEW
    assert res.error is not None


def test_unknown_policy_version_becomes_human_review(registry: PolicyRegistry, trained_tier2: Tier2Classifier) -> None:
    pipeline = AuditPipeline(policy_registry=registry, tier2=trained_tier2)
    res = pipeline.audit(_make_uncertain_transcript("call-bad-policy-01", policy_version="99.0.0"))
    assert res.verdict == Verdict.HUMAN_REVIEW
    assert res.decided_by == "fail_closed_guard"
