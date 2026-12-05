from __future__ import annotations

import logging
import os
import signal
import socket
import time
from typing import Optional

from src.config import settings
from src.db.database import AuditDatabase
from src.engine.pipeline import AuditPipeline
from src.engine.tier2_classifier import Tier2Classifier
from src.engine.tier3_llm import Tier3LLMAuditor
from src.policies.loader import PolicyRegistry
from src.queue.redis_stream import RedisStreamQueue
from src.schemas import Transcript

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("yubi.worker")


class AuditWorker:
    """
    Crash-safe worker:
      1. Claims stale unacknowledged messages from crashed peers (XAUTOCLAIM).
      2. Reads new messages (XREADGROUP).
      3. Runs AuditPipeline -> writes atomically to Postgres -> XACKs only after COMMIT.
    """

    def __init__(
        self,
        queue: RedisStreamQueue,
        db: AuditDatabase,
        pipeline: AuditPipeline,
        consumer_name: Optional[str] = None,
        claim_idle_ms: Optional[int] = None,
        batch_size: Optional[int] = None,
        artificial_delay_sec: float = 0.0,
    ) -> None:
        self.queue = queue
        self.db = db
        self.pipeline = pipeline
        self.consumer_name = consumer_name or f"worker-{socket.gethostname()}-{os.getpid()}"
        self.claim_idle_ms = claim_idle_ms if claim_idle_ms is not None else settings.claim_idle_ms
        self.batch_size = batch_size if batch_size is not None else settings.worker_batch_size
        self.artificial_delay_sec = artificial_delay_sec
        self._running = True

    def stop(self) -> None:
        self._running = False

    def process_message(self, message_id: str, payload_json: str) -> bool:
        """
        Processes a single stream entry.
        Returns True if a new DB row was inserted, False if it was a duplicate.
        """
        if self.artificial_delay_sec > 0:
            time.sleep(self.artificial_delay_sec)

        transcript = Transcript.model_validate_json(payload_json)
        result = self.pipeline.audit(transcript)
        inserted = self.db.save_audit_result(transcript, result)
        # XACK happens strictly AFTER Postgres COMMIT (or idempotent duplicate check)
        self.queue.ack(message_id)
        return inserted

    def run_once(self, block_ms: int = 500) -> int:
        processed = 0

        # 1. Recover stale messages from any crashed worker
        stale = self.queue.claim_stale(
            consumer_name=self.consumer_name,
            min_idle_ms=self.claim_idle_ms,
            count=self.batch_size,
        )
        for msg_id, payload in stale:
            self.process_message(msg_id, payload)
            processed += 1

        # 2. Read fresh messages
        fresh = self.queue.read_batch(
            consumer_name=self.consumer_name,
            count=self.batch_size,
            block_ms=block_ms,
        )
        for msg_id, payload in fresh:
            self.process_message(msg_id, payload)
            processed += 1

        return processed

    def run_forever(self) -> None:
        self.db.init_db()
        self.queue.ensure_group()
        logger.info("Worker %s started on stream '%s'", self.consumer_name, self.queue.stream_key)

        def _handle_signal(_signum: int, _frame: object) -> None:
            logger.info("Worker %s received shutdown signal", self.consumer_name)
            self.stop()

        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

        while self._running:
            try:
                self.run_once(block_ms=1000)
            except Exception as exc:
                logger.exception("Worker loop error: %s", exc)
                time.sleep(1.0)


def main() -> None:
    registry = PolicyRegistry(settings.policies_dir)
    tier2 = Tier2Classifier(model_path=settings.tier2_model_path)
    tier2.load_or_train()
    tier3 = Tier3LLMAuditor(mode=settings.llm_mode, timeout_sec=settings.llm_timeout_sec)

    pipeline = AuditPipeline(policy_registry=registry, tier2=tier2, tier3=tier3)
    db = AuditDatabase(settings.database_url)
    queue = RedisStreamQueue(
        redis_url=settings.redis_url,
        stream_key=settings.redis_stream_key,
        consumer_group=settings.redis_consumer_group,
    )
    delay = float(os.getenv("WORKER_ARTIFICIAL_DELAY_SEC", "0.0"))
    worker = AuditWorker(queue=queue, db=db, pipeline=pipeline, artificial_delay_sec=delay)
    worker.run_forever()


if __name__ == "__main__":
    main()
