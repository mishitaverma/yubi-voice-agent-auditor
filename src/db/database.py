from __future__ import annotations

from typing import Optional

from sqlalchemy import create_engine, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from src.config import settings
from src.db.models import AuditRecord, Base, EvidenceRecord
from src.schemas import AuditResult, Transcript


class AuditDatabase:
    """Manages SQLAlchemy connections and idempotent audit persistence."""

    def __init__(self, database_url: Optional[str] = None) -> None:
        self.database_url = database_url or settings.database_url
        self.engine = create_engine(
            self.database_url,
            pool_pre_ping=True,
            future=True,
        )
        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False)

    def init_db(self) -> None:
        Base.metadata.create_all(bind=self.engine)

    def save_audit_result(self, transcript: Transcript, result: AuditResult) -> bool:
        """
        Atomically persists an audit result and all its evidence rows.
        Returns True if inserted, False if it was already stored (idempotent duplicate).
        """
        with self.SessionLocal() as session:
            record = AuditRecord(
                call_id=result.call_id,
                policy_version=result.policy_version,
                verdict=result.verdict.value,
                confidence=result.confidence,
                decided_by=result.decided_by,
                latency_ms=result.latency_ms,
                error=result.error,
                transcript_json=transcript.model_dump(mode="json"),
                audited_at=result.audited_at,
            )
            for ev in result.evidence:
                record.evidence_items.append(
                    EvidenceRecord(
                        rule_id=ev.rule_id,
                        rule_type=ev.rule_type,
                        policy_version=ev.policy_version,
                        severity=ev.severity.value,
                        turn_index=ev.turn_index,
                        speaker=ev.speaker,
                        excerpt=ev.excerpt,
                        reason=ev.reason,
                        detector=ev.detector,
                    )
                )

            session.add(record)
            try:
                session.commit()
                return True
            except IntegrityError:
                session.rollback()
                return False

    def list_audits(self, verdict: Optional[str] = None, limit: int = 100) -> list[AuditRecord]:
        with self.SessionLocal() as session:
            stmt = select(AuditRecord).order_by(AuditRecord.id.desc()).limit(limit)
            if verdict:
                stmt = stmt.where(AuditRecord.verdict == verdict)
            return list(session.scalars(stmt).all())

    def get_audit(self, call_id: str, policy_version: Optional[str] = None) -> Optional[AuditRecord]:
        with self.SessionLocal() as session:
            stmt = select(AuditRecord).where(AuditRecord.call_id == call_id)
            if policy_version:
                stmt = stmt.where(AuditRecord.policy_version == policy_version)
            stmt = stmt.order_by(AuditRecord.id.desc())
            return session.scalars(stmt).first()

    def get_stats(self) -> dict[str, int]:
        with self.SessionLocal() as session:
            rows = session.execute(
                select(AuditRecord.verdict, func.count(AuditRecord.id)).group_by(AuditRecord.verdict)
            ).all()
            counts = {"PASS": 0, "VIOLATION": 0, "HUMAN_REVIEW": 0}
            for verdict, count in rows:
                counts[verdict] = int(count)
            counts["TOTAL"] = sum(counts.values())
            return counts
