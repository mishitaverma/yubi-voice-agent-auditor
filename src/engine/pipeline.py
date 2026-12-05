from __future__ import annotations

import re
import time
from typing import Optional

from src.engine.tier1_rules import Tier1RuleEngine
from src.engine.tier2_classifier import Tier2Classifier
from src.engine.tier3_llm import Tier3LLMAuditor
from src.policies.loader import PolicyRegistry
from src.schemas import AuditResult, EvidenceItem, Severity, Speaker, Transcript, Verdict

_CORRUPTION_RE = re.compile(r"\[(audio_corrupted|inaudible|transcript_broken|corrupted)\]", re.IGNORECASE)


class AuditPipeline:
    """
    Orchestrates Tier 1 (rules) -> Tier 2 (calibrated ML) -> Tier 3 (LLM judge).
    Enforces the non-negotiable Fail-Closed invariant:
      Any broken transcript, exception, timeout, malformed output, unknown policy,
      or low-confidence verdict MUST resolve to HUMAN_REVIEW (never PASS).
    """

    def __init__(
        self,
        policy_registry: PolicyRegistry,
        tier1: Optional[Tier1RuleEngine] = None,
        tier2: Optional[Tier2Classifier] = None,
        tier3: Optional[Tier3LLMAuditor] = None,
        tier2_low_threshold: float = 0.25,
        tier2_high_threshold: float = 0.85,
        tier3_min_pass_confidence: float = 0.75,
    ) -> None:
        self.policy_registry = policy_registry
        self.tier1 = tier1 or Tier1RuleEngine()
        self.tier2 = tier2 or Tier2Classifier()
        self.tier3 = tier3 or Tier3LLMAuditor(mode="mock")
        self.tier2_low_threshold = tier2_low_threshold
        self.tier2_high_threshold = tier2_high_threshold
        self.tier3_min_pass_confidence = tier3_min_pass_confidence

    def audit(self, transcript: Transcript) -> AuditResult:
        start = time.perf_counter()
        try:
            return self._audit_internal(transcript, start)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return AuditResult(
                call_id=transcript.call_id,
                policy_version=transcript.policy_version,
                verdict=Verdict.HUMAN_REVIEW,
                confidence=None,
                decided_by="fail_closed_guard",
                evidence=[
                    EvidenceItem(
                        rule_id="SYSTEM_FAIL_CLOSED",
                        rule_type="system_guard",
                        policy_version=transcript.policy_version,
                        severity=Severity.HIGH,
                        turn_index=None,
                        speaker=None,
                        excerpt="",
                        reason=f"Pipeline error forced HUMAN_REVIEW: {exc}",
                        detector="fail_closed",
                    )
                ],
                latency_ms=round(elapsed_ms, 3),
                error=str(exc),
            )

    def _check_broken_transcript(self, transcript: Transcript) -> Optional[EvidenceItem]:
        if not transcript.turns:
            return EvidenceItem(
                rule_id="BROKEN_TRANSCRIPT",
                rule_type="input_integrity",
                policy_version=transcript.policy_version,
                severity=Severity.HIGH,
                turn_index=None,
                speaker=None,
                excerpt="",
                reason="Transcript has zero turns and cannot be safely audited.",
                detector="fail_closed",
            )

        agent_turns = [t for t in transcript.turns if t.speaker == Speaker.AGENT]
        if not agent_turns:
            return EvidenceItem(
                rule_id="BROKEN_TRANSCRIPT",
                rule_type="input_integrity",
                policy_version=transcript.policy_version,
                severity=Severity.HIGH,
                turn_index=None,
                speaker=None,
                excerpt="",
                reason="Transcript contains no AGENT turns; cannot verify compliance.",
                detector="fail_closed",
            )

        for t in transcript.turns:
            if not t.text or not t.text.strip() or _CORRUPTION_RE.search(t.text):
                return EvidenceItem(
                    rule_id="BROKEN_TRANSCRIPT",
                    rule_type="input_integrity",
                    policy_version=transcript.policy_version,
                    severity=Severity.HIGH,
                    turn_index=t.turn_index,
                    speaker=t.speaker.value,
                    excerpt=t.text,
                    reason="Transcript contains empty or corrupted audio text; escalated for human review.",
                    detector="fail_closed",
                )
        return None

    def _audit_internal(self, transcript: Transcript, start: float) -> AuditResult:
        # 0. Input integrity check (broken/corrupted transcripts must fail closed)
        broken_ev = self._check_broken_transcript(transcript)
        if broken_ev is not None:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return AuditResult(
                call_id=transcript.call_id,
                policy_version=transcript.policy_version,
                verdict=Verdict.HUMAN_REVIEW,
                confidence=None,
                decided_by="fail_closed_guard",
                evidence=[broken_ev],
                latency_ms=round(elapsed_ms, 3),
                error="Broken or corrupted transcript",
            )

        # 1. Load exact requested policy version
        policy = self.policy_registry.get(transcript.policy_version)

        # 2. Tier 1: Deterministic rules & order-aware state machine
        t1 = self.tier1.evaluate(transcript, policy)
        if t1.violated:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return AuditResult(
                call_id=transcript.call_id,
                policy_version=policy.version,
                verdict=Verdict.VIOLATION,
                confidence=1.0,
                decided_by="tier1_rules",
                evidence=t1.evidence,
                latency_ms=round(elapsed_ms, 3),
            )

        # 3. Tier 2: Calibrated ML classifier
        t2 = self.tier2.predict(transcript)

        # Allow demo-timeout calls to reach Tier 3 so the live timeout guard can be demonstrated
        force_tier3 = transcript.call_id.startswith("demo-timeout-")

        if not force_tier3 and t2.max_probability >= self.tier2_high_threshold and t2.top_turn is not None:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return AuditResult(
                call_id=transcript.call_id,
                policy_version=policy.version,
                verdict=Verdict.VIOLATION,
                confidence=round(t2.max_probability, 4),
                decided_by="tier2_classifier",
                evidence=[
                    EvidenceItem(
                        rule_id="ML_POLICY_VIOLATION",
                        rule_type="ml_classifier",
                        policy_version=policy.version,
                        severity=Severity.HIGH,
                        turn_index=t2.top_turn.turn_index,
                        speaker=t2.top_turn.speaker,
                        excerpt=t2.top_turn.text,
                        reason=f"Tier 2 classifier flagged high violation probability ({t2.max_probability:.2f}).",
                        detector="tier2_classifier",
                    )
                ],
                latency_ms=round(elapsed_ms, 3),
            )

        if not force_tier3 and t2.max_probability <= self.tier2_low_threshold:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return AuditResult(
                call_id=transcript.call_id,
                policy_version=policy.version,
                verdict=Verdict.PASS,
                confidence=round(1.0 - t2.max_probability, 4),
                decided_by="tier2_classifier",
                evidence=[],
                latency_ms=round(elapsed_ms, 3),
            )

        # 4. Tier 3: Uncertain band -> escalate to LLM auditor
        t3 = self.tier3.evaluate(transcript)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        if t3.verdict == "PASS" and t3.confidence < self.tier3_min_pass_confidence:
            return AuditResult(
                call_id=transcript.call_id,
                policy_version=policy.version,
                verdict=Verdict.HUMAN_REVIEW,
                confidence=round(t3.confidence, 4),
                decided_by="tier3_llm_low_conf",
                evidence=[
                    EvidenceItem(
                        rule_id="LLM_LOW_CONFIDENCE",
                        rule_type="llm_auditor",
                        policy_version=policy.version,
                        severity=Severity.MEDIUM,
                        turn_index=t3.turn_index,
                        speaker="AGENT" if t3.turn_index is not None else None,
                        excerpt=self._excerpt_for_turn(transcript, t3.turn_index),
                        reason=f"Tier 3 returned PASS with insufficient confidence ({t3.confidence:.2f}); escalated.",
                        detector="tier3_llm",
                    )
                ],
                latency_ms=round(elapsed_ms, 3),
            )

        if t3.verdict == "PASS":
            return AuditResult(
                call_id=transcript.call_id,
                policy_version=policy.version,
                verdict=Verdict.PASS,
                confidence=round(t3.confidence, 4),
                decided_by="tier3_llm",
                evidence=[],
                latency_ms=round(elapsed_ms, 3),
            )

        final_verdict = Verdict.VIOLATION if t3.verdict == "VIOLATION" else Verdict.HUMAN_REVIEW
        return AuditResult(
            call_id=transcript.call_id,
            policy_version=policy.version,
            verdict=final_verdict,
            confidence=round(t3.confidence, 4),
            decided_by="tier3_llm",
            evidence=[
                EvidenceItem(
                    rule_id=t3.rule_id,
                    rule_type="llm_auditor",
                    policy_version=policy.version,
                    severity=t3.severity,
                    turn_index=t3.turn_index,
                    speaker="AGENT" if t3.turn_index is not None else None,
                    excerpt=self._excerpt_for_turn(transcript, t3.turn_index),
                    reason=t3.reason,
                    detector="tier3_llm",
                )
            ],
            latency_ms=round(elapsed_ms, 3),
        )

    @staticmethod
    def _excerpt_for_turn(transcript: Transcript, turn_index: Optional[int]) -> str:
        if turn_index is None:
            return ""
        for t in transcript.turns:
            if t.turn_index == turn_index:
                return t.text
        return ""
