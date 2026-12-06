from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import uuid

import pytest
import redis

from src.config import settings
from src.data.generator import generate_dataset
from src.db.database import AuditDatabase
from src.engine.pipeline import AuditPipeline
from src.engine.tier2_classifier import Tier2Classifier
from src.engine.tier3_llm import Tier3LLMAuditor
from src.policies.loader import PolicyRegistry
from src.queue.redis_stream import RedisStreamQueue
from src.queue.worker import AuditWorker


def _infra_available() -> bool:
    try:
        r = redis.Redis.from_url(settings.redis_url, socket_connect_timeout=1)
        r.ping()
        db = AuditDatabase(settings.database_url)
        db.init_db()
        return True
    except Exception:
        return False


def test_idempotent_save_prevents_duplicates(tmp_path) -> None:
    """Proves UNIQUE(call_id, policy_version) blocks duplicate rows even on replay."""
    db_file = tmp_path / "test_idempotency.db"
    db = AuditDatabase(f"sqlite:///{db_file}")
    db.init_db()

    registry = PolicyRegistry("policies")
    clf = Tier2Classifier(model_path="artifacts/tier2_model.joblib")
    clf.load_or_train(n_train=300, seed=42)
    pipeline = AuditPipeline(policy_registry=registry, tier2=clf, tier3=Tier3LLMAuditor(mode="mock"))

    sample = generate_dataset(n_samples=1, split="held_out", seed=101)[0].transcript
    result = pipeline.audit(sample)

    first_insert = db.save_audit_result(sample, result)
    second_insert = db.save_audit_result(sample, result)

    assert first_insert is True
    assert second_insert is False
    assert db.get_stats()["TOTAL"] == 1


@pytest.mark.skipif(not _infra_available(), reason="Requires running Postgres and Redis (tested via Docker Compose)")
def test_worker_sigkill_crash_recovery_zero_loss_zero_duplicates() -> None:
    """
    Spawns a real worker subprocess, enqueues 20 calls, sends SIGKILL mid-flight,
    then runs a recovery worker via XAUTOCLAIM and verifies:
      - All 20 calls are persisted in Postgres
      - 0 lost calls, 0 duplicate rows
      - 0 pending messages left in Redis Streams PEL
    """
    run_id = uuid.uuid4().hex[:8]
    stream_key = f"calls:crash_test:{run_id}"
    group_name = f"group:{run_id}"

    db = AuditDatabase(settings.database_url)
    db.init_db()
    queue = RedisStreamQueue(
        redis_url=settings.redis_url,
        stream_key=stream_key,
        consumer_group=group_name,
    )
    queue.ensure_group()

    calls = generate_dataset(n_samples=20, split="held_out", seed=77)
    call_ids: list[str] = []
    for idx, item in enumerate(calls):
        item.transcript.call_id = f"crash-{run_id}-{idx:03d}"
        call_ids.append(item.transcript.call_id)
        queue.enqueue(item.transcript)

    # Start Worker 1 in a real subprocess with a small delay so we can SIGKILL it mid-batch
    env = os.environ.copy()
    env.update(
        {
            "REDIS_STREAM_KEY": stream_key,
            "REDIS_CONSUMER_GROUP": group_name,
            "WORKER_ARTIFICIAL_DELAY_SEC": "0.15",
            "CLAIM_IDLE_MS": "500",
        }
    )
    proc = subprocess.Popen([sys.executable, "-m", "src.queue.worker"], env=env)

    try:
        # Wait until Worker 1 has claimed unfinished (pending) messages, then hard-kill it (SIGKILL)
        wait_deadline = time.time() + 5.0
        pending_before_kill = 0
        while time.time() < wait_deadline:
            pending_before_kill = queue.pending_count()
            if pending_before_kill > 0:
                break
            time.sleep(0.05)
        assert pending_before_kill > 0, "Expected unfinished pending messages before SIGKILL"
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()

    # Wait briefly so unacked messages exceed min_idle_ms (500ms)
    time.sleep(0.7)

    # Start Worker 2 (recovery worker) to reclaim stale PEL entries and finish remaining calls
    registry = PolicyRegistry("policies")
    clf = Tier2Classifier(model_path="artifacts/tier2_model.joblib")
    clf.load_or_train(n_train=300, seed=42)
    pipeline = AuditPipeline(policy_registry=registry, tier2=clf, tier3=Tier3LLMAuditor(mode="mock"))

    recovery_worker = AuditWorker(
        queue=queue,
        db=db,
        pipeline=pipeline,
        consumer_name=f"recovery-{run_id}",
        claim_idle_ms=500,
        batch_size=20,
    )

    deadline = time.time() + 15.0
    while time.time() < deadline:
        processed = recovery_worker.run_once(block_ms=200)
        if processed == 0 and queue.pending_count() == 0:
            break

    # Verify every single call_id exists and there are exactly 20 rows in Postgres
    found = [db.get_audit(cid) for cid in call_ids]
    assert all(rec is not None for rec in found), "One or more calls were lost after SIGKILL!"
    assert len({rec.call_id for rec in found if rec is not None}) == 20
    from sqlalchemy import text as sa_text
    with db.engine.connect() as conn:
        row_count = conn.execute(
            sa_text("SELECT COUNT(*) FROM audit_results WHERE call_id = ANY(:ids)"),
            {"ids": call_ids},
        ).scalar_one()
    assert row_count == 20, f"Expected exactly 20 database rows, got {row_count}"
    assert queue.pending_count() == 0
