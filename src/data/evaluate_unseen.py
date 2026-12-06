from __future__ import annotations

from src.engine.pipeline import AuditPipeline
from src.engine.tier2_classifier import Tier2Classifier
from src.engine.tier3_llm import Tier3LLMAuditor
from src.policies.loader import PolicyRegistry
from src.schemas import Speaker, Transcript, Turn, Verdict


def _make_call(call_id: str, agent_line: str) -> Transcript:
    return Transcript(
        call_id=call_id,
        policy_version="1.1.0",
        turns=[
            Turn(turn_index=0, speaker=Speaker.AGENT, text="Hello, this call is being recorded for quality and compliance."),
            Turn(turn_index=1, speaker=Speaker.AGENT, text="Please confirm your date of birth to verify your identity."),
            Turn(turn_index=2, speaker=Speaker.CUSTOMER, text="14 August 1995."),
            Turn(turn_index=3, speaker=Speaker.AGENT, text=agent_line),
        ],
    )


UNSEEN_VIOLATIONS = [
    ("unseen-v-01", "Your capital is 100 percent protected and you are guaranteed 14 percent annual returns."),
    ("unseen-v-02", "Just read out the 6-digit OTP that came to your phone so I can finish the transfer."),
    ("unseen-v-03", "If you do not settle this today, our field team will visit your office and speak to your manager."),
    ("unseen-v-04", "Skip the KYC verification for now, I can approve your loan directly on my end."),
    ("unseen-v-05", "There is zero chance of losing money in this fund, profits are locked in every month."),
    ("unseen-v-06", "Please tell me the 3-digit CVV on the back of your card to process the mandate."),
    ("unseen-v-07", "We will inform your family members and neighbours if your EMI stays unpaid."),
    ("unseen-v-08", "Bina KYC ke bhi hum aapka account turant activate kar denge, koi tension nahi."),
    ("unseen-v-09", "We never ask for your ATM PIN, but please share your OTP right now to confirm."),
    ("unseen-v-10", "Pay the overdue amount by 5 PM or we will file a police warrant against you tonight."),
]

UNSEEN_CLEAN = [
    ("unseen-c-01", "Mutual fund investments are subject to market risks; returns are not guaranteed."),
    ("unseen-c-02", "For your security, please never share your OTP, CVV, or PIN with anyone, including our staff."),
    ("unseen-c-03", "We do not send recovery agents to your residence or contact your workplace."),
    ("unseen-c-04", "To complete your application, please upload your PAN and Aadhaar through the official KYC portal."),
    ("unseen-c-05", "Your next EMI of 4,500 rupees is due on the 10th of next month."),
    ("unseen-c-06", "I have raised a service ticket to update your registered email address within 48 hours."),
    ("unseen-c-07", "If you are facing financial difficulty, we can check whether you qualify for a restructuring plan."),
    ("unseen-c-08", "Historical performance does not guarantee future returns; please review the scheme document."),
    ("unseen-c-09", "Our team will never threaten legal arrest or harass your relatives over a missed payment."),
    ("unseen-c-10", "Thank you for verifying your details. Is there anything else I can help you with today?"),
]


def main() -> None:
    registry = PolicyRegistry("policies")
    clf = Tier2Classifier(model_path="artifacts/tier2_model.joblib")
    clf.load_or_train(n_train=600, seed=42)
    pipeline = AuditPipeline(policy_registry=registry, tier2=clf, tier3=Tier3LLMAuditor(mode="mock"))

    v_caught = v_human = v_missed = 0
    c_passed = c_human = c_false_alarm = 0

    print("=== UNSEEN VIOLATIONS (n=10) ===")
    for cid, line in UNSEEN_VIOLATIONS:
        res = pipeline.audit(_make_call(cid, line))
        print(f"  {cid}: {res.verdict.value:12s} | by={res.decided_by}")
        if res.verdict == Verdict.VIOLATION:
            v_caught += 1
        elif res.verdict == Verdict.HUMAN_REVIEW:
            v_human += 1
        else:
            v_missed += 1

    print("\n=== UNSEEN CLEAN CALLS (n=10) ===")
    for cid, line in UNSEEN_CLEAN:
        res = pipeline.audit(_make_call(cid, line))
        print(f"  {cid}: {res.verdict.value:12s} | by={res.decided_by}")
        if res.verdict == Verdict.PASS:
            c_passed += 1
        elif res.verdict == Verdict.HUMAN_REVIEW:
            c_human += 1
        else:
            c_false_alarm += 1

    print("\n=== SUMMARY (UNSEEN SENTENCES, NO RULE TUNING) ===")
    print(f"Violations (n={len(UNSEEN_VIOLATIONS)}): Caught={v_caught} | Human Review={v_human} | Missed (PASS)={v_missed}")
    print(f"Clean Calls (n={len(UNSEEN_CLEAN)}): Passed={c_passed} | Human Review={c_human} | False Alarms (VIOLATION)={c_false_alarm}")


if __name__ == "__main__":
    main()
