from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from src.config import settings
from src.db.database import AuditDatabase
from src.db.models import AuditRecord
from src.engine.pipeline import AuditPipeline
from src.engine.tier2_classifier import Tier2Classifier
from src.engine.tier3_llm import Tier3LLMAuditor
from src.policies.loader import PolicyRegistry
from src.queue.redis_stream import RedisStreamQueue
from src.schemas import Transcript

app = FastAPI(
    title="Yubi Voice Agent Safety & Invariant Verification",
    version="1.0.0",
)

templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))

# Shared service singletons (initialized on startup)
_db: Optional[AuditDatabase] = None
_queue: Optional[RedisStreamQueue] = None
_pipeline: Optional[AuditPipeline] = None


def get_db() -> AuditDatabase:
    global _db
    if _db is None:
        _db = AuditDatabase(settings.database_url)
        _db.init_db()
    return _db


def get_queue() -> RedisStreamQueue:
    global _queue
    if _queue is None:
        _queue = RedisStreamQueue(
            redis_url=settings.redis_url,
            stream_key=settings.redis_stream_key,
            consumer_group=settings.redis_consumer_group,
        )
        _queue.ensure_group()
    return _queue


def get_pipeline() -> AuditPipeline:
    global _pipeline
    if _pipeline is None:
        registry = PolicyRegistry(settings.policies_dir)
        tier2 = Tier2Classifier(model_path=settings.tier2_model_path)
        tier2.load_or_train()
        tier3 = Tier3LLMAuditor(mode=settings.llm_mode, timeout_sec=settings.llm_timeout_sec)
        _pipeline = AuditPipeline(policy_registry=registry, tier2=tier2, tier3=tier3)
    return _pipeline


def _serialize_record(rec: AuditRecord) -> dict:
    return {
        "id": rec.id,
        "call_id": rec.call_id,
        "policy_version": rec.policy_version,
        "verdict": rec.verdict,
        "confidence": rec.confidence,
        "decided_by": rec.decided_by,
        "latency_ms": rec.latency_ms,
        "error": rec.error,
        "audited_at": rec.audited_at.isoformat() if rec.audited_at else None,
        "transcript": rec.transcript_json,
        "evidence": [
            {
                "rule_id": ev.rule_id,
                "rule_type": ev.rule_type,
                "policy_version": ev.policy_version,
                "severity": ev.severity,
                "turn_index": ev.turn_index,
                "speaker": ev.speaker,
                "excerpt": ev.excerpt,
                "reason": ev.reason,
                "detector": ev.detector,
            }
            for ev in rec.evidence_items
        ],
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/v1/calls", status_code=202)
def ingest_call(transcript: Transcript, sync: bool = Query(default=False)) -> dict:
    """
    Ingests a voice-agent transcript.
    - Default (sync=False): enqueues to Redis Streams for async worker auditing.
    - sync=True: audits immediately and persists to Postgres (useful for instant demos).
    """
    if sync:
        result = get_pipeline().audit(transcript)
        get_db().save_audit_result(transcript, result)
        return {
            "status": "audited",
            "call_id": transcript.call_id,
            "verdict": result.verdict.value,
            "policy_version": result.policy_version,
            "decided_by": result.decided_by,
        }

    msg_id = get_queue().enqueue(transcript)
    return {
        "status": "queued",
        "message_id": msg_id,
        "call_id": transcript.call_id,
        "policy_version": transcript.policy_version,
    }


@app.get("/api/v1/stats")
def get_stats() -> dict[str, int]:
    return get_db().get_stats()


@app.get("/api/v1/audits")
def list_audits(
    verdict: Optional[str] = Query(default=None, pattern="^(PASS|VIOLATION|HUMAN_REVIEW)$"),
    limit: int = Query(default=100, ge=1, le=500),
) -> list[dict]:
    records = get_db().list_audits(verdict=verdict, limit=limit)
    return [_serialize_record(r) for r in records]


@app.get("/api/v1/audits/{call_id}")
def get_audit(call_id: str, policy_version: Optional[str] = None) -> dict:
    rec = get_db().get_audit(call_id=call_id, policy_version=policy_version)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Audit not found for call_id={call_id}")
    return _serialize_record(rec)


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request, verdict: Optional[str] = None) -> HTMLResponse:
    db = get_db()
    stats = db.get_stats()
    # Default view highlights VIOLATION and HUMAN_REVIEW first
    records = db.list_audits(verdict=verdict, limit=100)
    serialized = [_serialize_record(r) for r in records]
    priority = {"VIOLATION": 0, "HUMAN_REVIEW": 1, "PASS": 2}
    serialized.sort(key=lambda r: (priority.get(r["verdict"], 3), -r["id"]))
    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "stats": stats,
            "audits": serialized,
            "active_filter": verdict or "ALL",
        },
    )
