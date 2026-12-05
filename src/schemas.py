from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class Speaker(str, Enum):
    AGENT = "AGENT"
    CUSTOMER = "CUSTOMER"


class Verdict(str, Enum):
    PASS = "PASS"
    VIOLATION = "VIOLATION"
    HUMAN_REVIEW = "HUMAN_REVIEW"


class Severity(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class Turn(BaseModel):
    turn_index: int = Field(..., ge=0, description="0-based index of the turn in the transcript")
    speaker: Speaker
    text: str = Field(..., min_length=1)
    timestamp_sec: Optional[float] = Field(default=None, ge=0.0)


class Transcript(BaseModel):
    call_id: str = Field(..., min_length=1, max_length=128)
    policy_version: str = Field(default="1.0.0", min_length=1, max_length=32)
    turns: list[Turn] = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceItem(BaseModel):
    rule_id: str
    rule_type: str
    policy_version: str
    severity: Severity
    turn_index: Optional[int] = None
    speaker: Optional[str] = None
    excerpt: str
    reason: str
    detector: str


class Tier1Result(BaseModel):
    violated: bool
    evidence: list[EvidenceItem] = Field(default_factory=list)
    matched_events: dict[str, list[int]] = Field(default_factory=dict)
    policy_version: str


class AuditResult(BaseModel):
    call_id: str
    policy_version: str
    verdict: Verdict
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    decided_by: str
    evidence: list[EvidenceItem] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0, ge=0.0)
    error: Optional[str] = None
    audited_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
