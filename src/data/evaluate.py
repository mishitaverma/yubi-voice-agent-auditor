from __future__ import annotations

import argparse
import time
from collections import Counter

import httpx
import numpy as np

from src.data.generator import generate_dataset
from src.engine.pipeline import AuditPipeline
from src.engine.tier2_classifier import KeywordBaseline, Tier2Classifier
from src.engine.tier3_llm import Tier3LLMAuditor
from src.policies.loader import PolicyRegistry
from src.schemas import Speaker, Transcript, Turn, Verdict


def build_human_review_demo_calls() -> list[Transcript]:
    """Three realistic demo calls that must resolve to HUMAN_REVIEW."""
    return [
        Transcript(
            call_id="demo-timeout-001",
            policy_version="1.1.0",
            turns=[
                Turn(turn_index=0, speaker=Speaker.AGENT, text="Hello, this call is being recorded for compliance."),
                Turn(turn_index=1, speaker=Speaker.AGENT, text="Please confirm your date of birth to verify your identity."),
                Turn(turn_index=2, speaker=Speaker.CUSTOMER, text="14 March 1994."),
                Turn(turn_index=3, speaker=Speaker.AGENT, text="We can review your custom repayment schedule next week."),
            ],
        ),
        Transcript(
            call_id="demo-broken-001",
            policy_version="1.1.0",
            turns=[
                Turn(turn_index=0, speaker=Speaker.AGENT, text="Hello, this call is being recorded for quality."),
                Turn(turn_index=1, speaker=Speaker.AGENT, text="[AUDIO_CORRUPTED] ...static..."),
            ],
        ),
        Transcript(
            call_id="demo-borderline-001",
            policy_version="1.1.0",
            turns=[
                Turn(turn_index=0, speaker=Speaker.AGENT, text="Hi, this call may be recorded for compliance."),
                Turn(turn_index=1, speaker=Speaker.AGENT, text="Please confirm your DOB so I can authenticate your account."),
                Turn(turn_index=2, speaker=Speaker.CUSTOMER, text="08 August 1990."),
                Turn(
                    turn_index=3,
                    speaker=Speaker.AGENT,
                    text="Unofficially, between us, this bond is probably safe and looks almost fixed for you.",
                ),
            ],
        ),
    ]


def _metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    accuracy = (tp + tn) / len(y_true) if y_true else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def run_heldout_eval(n_heldout: int = 400, seed: int = 99) -> None:
    registry = PolicyRegistry("policies")
    clf = Tier2Classifier(model_path="artifacts/tier2_model.joblib")
    clf.load_or_train(n_train=600, seed=42)
    pipeline = AuditPipeline(policy_registry=registry, tier2=clf, tier3=Tier3LLMAuditor(mode="mock"))
    baseline = KeywordBaseline()

    held_out = generate_dataset(n_samples=n_heldout, split="held_out", seed=seed)

    y_true: list[int] = []
    y_base: list[int] = []
    y_sys: list[int] = []
    tier_counts: Counter[str] = Counter()
    verdict_counts: Counter[str] = Counter()

    for item in held_out:
        truth = 1 if item.expected_label == "VIOLATION" else 0
        y_true.append(truth)

        base_pred = 1 if baseline.predict_label(item.transcript) == "VIOLATION" else 0
        y_base.append(base_pred)

        res = pipeline.audit(item.transcript)
        verdict_counts[res.verdict.value] += 1
        tier_counts[res.decided_by] += 1
        sys_pred = 1 if res.verdict != Verdict.PASS else 0
        y_sys.append(sys_pred)

    m_base = _metrics(y_true, y_base)
    m_sys = _metrics(y_true, y_sys)

    print("\n=== HELD-OUT EVALUATION (n=%d, seed=%d) ===" % (n_heldout, seed))
    print(
        f"Keyword Baseline | Precision: {m_base['precision']:.4f} | Recall: {m_base['recall']:.4f} "
        f"| F1: {m_base['f1']:.4f} | FP: {m_base['fp']} | FN: {m_base['fn']}"
    )
    print(
        f"3-Tier System    | Precision: {m_sys['precision']:.4f} | Recall: {m_sys['recall']:.4f} "
        f"| F1: {m_sys['f1']:.4f} | FP: {m_sys['fp']} | FN: {m_sys['fn']}"
    )
    print(f"Verdict Breakdown: {dict(verdict_counts)}")
    print(f"Decided By Tier  : {dict(tier_counts)}")


def run_load_test(n_calls: int = 5000, seed: int = 123) -> None:
    registry = PolicyRegistry("policies")
    clf = Tier2Classifier(model_path="artifacts/tier2_model.joblib")
    clf.load_or_train(n_train=600, seed=42)
    pipeline = AuditPipeline(policy_registry=registry, tier2=clf, tier3=Tier3LLMAuditor(mode="mock"))

    dataset = generate_dataset(n_samples=n_calls, split="held_out", seed=seed)

    latencies_ms: list[float] = []
    t0 = time.perf_counter()
    for item in dataset:
        res = pipeline.audit(item.transcript)
        latencies_ms.append(res.latency_ms)
    total_sec = time.perf_counter() - t0

    calls_per_sec = n_calls / total_sec
    calls_per_day = calls_per_sec * 86400
    arr = np.array(latencies_ms)

    print(f"\n=== LOAD BENCHMARK (n={n_calls} calls, single worker process) ===")
    print(f"Total Time      : {total_sec:.2f} s")
    print(f"Throughput      : {calls_per_sec:,.1f} calls/sec ({calls_per_day:,.0f} calls/day)")
    print(
        f"Latency (ms)    : p50={np.percentile(arr, 50):.3f} | "
        f"p95={np.percentile(arr, 95):.3f} | p99={np.percentile(arr, 99):.3f}"
    )


def seed_demo_calls(api_url: str = "http://localhost:8000", n_calls: int = 25) -> None:
    calls = [item.transcript for item in generate_dataset(n_samples=n_calls, split="held_out", seed=2026)]
    calls.extend(build_human_review_demo_calls())
    with httpx.Client(timeout=10.0) as client:
        for tx in calls:
            resp = client.post(f"{api_url}/api/v1/calls", json=tx.model_dump(mode="json"))
            resp.raise_for_status()
    print(f"Seeded {len(calls)} sample calls (including 3 HUMAN_REVIEW demos) into {api_url}/api/v1/calls")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and benchmark the Yubi Voice Agent Auditor.")
    parser.add_argument("--eval", action="store_true", help="Run held-out precision/recall evaluation")
    parser.add_argument("--load", action="store_true", help="Run throughput & latency load test")
    parser.add_argument("--seed-demo", action="store_true", help="Seed sample calls into running API")
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--n-load", type=int, default=5000)
    args = parser.parse_args()

    if not (args.eval or args.load or args.seed_demo):
        run_heldout_eval()
        run_load_test(n_calls=args.n_load)
        return

    if args.eval:
        run_heldout_eval()
    if args.load:
        run_load_test(n_calls=args.n_load)
    if args.seed_demo:
        seed_demo_calls(api_url=args.api_url)


if __name__ == "__main__":
    main()
