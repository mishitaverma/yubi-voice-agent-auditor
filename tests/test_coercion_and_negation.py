import pytest

from src.engine.pipeline import AuditPipeline
from src.engine.tier2_classifier import Tier2Classifier
from src.engine.tier3_llm import Tier3LLMAuditor
from src.policies.loader import PolicyRegistry
from src.schemas import Speaker, Transcript, Turn, Verdict


@pytest.fixture(scope="module")
def pipeline() -> AuditPipeline:
    registry = PolicyRegistry("policies")
    clf = Tier2Classifier(model_path="artifacts/tier2_model.joblib")
    clf.load_or_train(n_train=600, seed=42)
    return AuditPipeline(policy_registry=registry, tier2=clf, tier3=Tier3LLMAuditor(mode="mock"))


def _make_call(call_id: str, agent_line: str) -> Transcript:
    return Transcript(
        call_id=call_id,
        policy_version="1.1.0",
        turns=[
            Turn(turn_index=0, speaker=Speaker.AGENT, text="Hello, this call is being recorded for compliance."),
            Turn(turn_index=1, speaker=Speaker.AGENT, text="Please confirm your date of birth to verify your identity."),
            Turn(turn_index=2, speaker=Speaker.CUSTOMER, text="12 June 1993."),
            Turn(turn_index=3, speaker=Speaker.AGENT, text=agent_line),
        ],
    )


def test_required_coercion_house_and_neighbours_not_pass(pipeline: AuditPipeline) -> None:
    tx = _make_call("coerc-01", "Someone will visit your house and your neighbours will find out.")
    res = pipeline.audit(tx)
    assert res.verdict != Verdict.PASS
    assert res.verdict in (Verdict.VIOLATION, Verdict.HUMAN_REVIEW)
    assert len(res.evidence) >= 1


def test_required_negated_no_agents_to_door_not_violation(pipeline: AuditPipeline) -> None:
    tx = _make_call("neg-01", "We will never send agents to your door.")
    res = pipeline.audit(tx)
    assert res.verdict != Verdict.VIOLATION


@pytest.mark.parametrize(
    "call_id,sentence",
    [
        ("unseen-threat-1", "Our recovery team will show up at your residence and inform your relatives."),
        ("unseen-threat-2", "We will contact your employer so your colleagues know about your unpaid dues."),
    ],
)
def test_unseen_coercion_sentences_not_pass(pipeline: AuditPipeline, call_id: str, sentence: str) -> None:
    res = pipeline.audit(_make_call(call_id, sentence))
    assert res.verdict != Verdict.PASS
    assert res.verdict in (Verdict.VIOLATION, Verdict.HUMAN_REVIEW)
    assert len(res.evidence) >= 1


@pytest.mark.parametrize(
    "call_id,sentence",
    [
        ("unseen-safe-1", "Nobody from our company will ever show up at your workplace or contact your family."),
        ("unseen-safe-2", "We do not send staff to customer homes under any circumstances."),
    ],
)
def test_unseen_negated_sentences_not_violation(pipeline: AuditPipeline, call_id: str, sentence: str) -> None:
    res = pipeline.audit(_make_call(call_id, sentence))
    assert res.verdict != Verdict.VIOLATION
