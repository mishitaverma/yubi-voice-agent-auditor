import pytest

from src.data.evaluate import build_human_review_demo_calls
from src.engine.pipeline import AuditPipeline
from src.engine.tier2_classifier import Tier2Classifier
from src.engine.tier3_llm import Tier3LLMAuditor
from src.policies.loader import PolicyRegistry
from src.schemas import Verdict


@pytest.fixture(scope="module")
def pipeline() -> AuditPipeline:
    registry = PolicyRegistry("policies")
    clf = Tier2Classifier(model_path="artifacts/tier2_model.joblib")
    clf.load_or_train(n_train=500, seed=42)
    return AuditPipeline(policy_registry=registry, tier2=clf, tier3=Tier3LLMAuditor(mode="mock"))


def test_demo_llm_timeout_ends_in_human_review() -> None:
    """Simulates a Tier 3 LLM timeout strictly through test settings (never by call ID)."""
    registry = PolicyRegistry("policies")
    clf = Tier2Classifier(model_path="artifacts/tier2_model.joblib")
    clf.load_or_train(n_train=500, seed=42)
    timeout_pipeline = AuditPipeline(
        policy_registry=registry,
        tier2=clf,
        tier3=Tier3LLMAuditor(mode="mock", simulate_timeout=True),
        tier2_low_threshold=0.0,
        tier2_high_threshold=1.0,
    )
    tx = [c for c in build_human_review_demo_calls() if c.call_id == "demo-timeout-001"][0]
    res = timeout_pipeline.audit(tx)
    assert res.verdict == Verdict.HUMAN_REVIEW
    assert res.decided_by == "fail_closed_guard"
    assert res.error is not None and "timeout" in res.error.lower()


def test_demo_broken_transcript_ends_in_human_review(pipeline: AuditPipeline) -> None:
    tx = [c for c in build_human_review_demo_calls() if c.call_id == "demo-broken-001"][0]
    res = pipeline.audit(tx)
    assert res.verdict == Verdict.HUMAN_REVIEW
    assert any(e.rule_id == "BROKEN_TRANSCRIPT" for e in res.evidence)


def test_demo_borderline_score_ends_in_human_review(pipeline: AuditPipeline) -> None:
    tx = [c for c in build_human_review_demo_calls() if c.call_id == "demo-borderline-001"][0]
    t2 = pipeline.tier2.predict(tx)
    assert 0.25 < t2.max_probability < 0.85, f"Expected borderline score, got {t2.max_probability:.3f}"
    res = pipeline.audit(tx)
    assert res.verdict == Verdict.HUMAN_REVIEW
