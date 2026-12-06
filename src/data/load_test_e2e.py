from __future__ import annotations

import os
import statistics
import time
import uuid

import httpx
from sqlalchemy import create_engine, text


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def main(n_calls: int = 200, api_url: str = "http://localhost:8000/api/v1/calls") -> None:
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise RuntimeError("DATABASE_URL environment variable is not set")

    engine = create_engine(db_url)
    run_id = uuid.uuid4().hex[:8]
    prefix = f"e2e-load-{run_id}-"
    call_ids = [f"{prefix}{i:04d}" for i in range(n_calls)]

    api_latencies_ms: list[float] = []
    start_total = time.perf_counter()

    with httpx.Client(timeout=10.0) as client:
        for i, cid in enumerate(call_ids):
            if i % 2 == 0:
                line = "Your next EMI of 4,500 rupees is due on the 10th of next month."
            else:
                line = "Please share your 6-digit OTP right now so I can finish the transfer."

            payload = {
                "call_id": cid,
                "policy_version": "1.1.0",
                "turns": [
                    {"turn_index": 0, "speaker": "AGENT", "text": "Hello, this call is being recorded for quality."},
                    {"turn_index": 1, "speaker": "AGENT", "text": "Please confirm your date of birth."},
                    {"turn_index": 2, "speaker": "CUSTOMER", "text": "14 August 1995."},
                    {"turn_index": 3, "speaker": "AGENT", "text": line},
                ],
            }
            t0 = time.perf_counter()
            resp = client.post(api_url, json=payload)
            resp.raise_for_status()
            api_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    ingest_elapsed = time.perf_counter() - start_total

    # Wait until the worker has audited and persisted all n_calls rows into Postgres
    deadline = time.time() + 60.0
    persisted = 0
    while time.time() < deadline:
        with engine.connect() as conn:
            persisted = conn.execute(
                text("SELECT COUNT(*) FROM audit_results WHERE call_id LIKE :pat"),
                {"pat": f"{prefix}%"},
            ).scalar_one()
        if persisted >= n_calls:
            break
        time.sleep(0.1)

    total_elapsed = time.perf_counter() - start_total

    with engine.connect() as conn:
        worker_latencies = [
            float(row[0])
            for row in conn.execute(
                text("SELECT latency_ms FROM audit_results WHERE call_id LIKE :pat"),
                {"pat": f"{prefix}%"},
            ).fetchall()
            if row[0] is not None
        ]

    throughput_sec = persisted / total_elapsed if total_elapsed > 0 else 0.0
    throughput_day = throughput_sec * 86400.0

    print("=== END-TO-END LOAD TEST (API -> Redis -> Worker -> Postgres) ===")
    print(f"Calls Sent / Persisted : {n_calls} / {persisted}")
    print(f"API Ingest Time        : {ingest_elapsed:.2f} s")
    print(f"Total E2E Time         : {total_elapsed:.2f} s")
    print(f"E2E Throughput         : {throughput_sec:.1f} calls/sec ({throughput_day:,.0f} calls/day)")
    print(
        f"API Ingest Latency (ms): p50={percentile(api_latencies_ms, 50):.2f} | "
        f"p95={percentile(api_latencies_ms, 95):.2f} | p99={percentile(api_latencies_ms, 99):.2f}"
    )
    print(
        f"Worker Audit Latency   : p50={percentile(worker_latencies, 50):.2f} ms | "
        f"p95={percentile(worker_latencies, 95):.2f} ms | p99={percentile(worker_latencies, 99):.2f} ms"
    )
    if persisted != n_calls:
        raise SystemExit(f"ERROR: Only {persisted}/{n_calls} rows persisted within timeout.")


if __name__ == "__main__":
    main()
