from __future__ import annotations

import re
import time
from typing import Any, Optional

from src.engine.normalizer import normalize_text
from src.engine.tier1_rules import Tier1RuleEngine
from src.engine.tier2_classifier import Tier2Classifier
from src.engine.tier3_llm import Tier3LLMAuditor
from src.policies.loader import PolicyRegistry
from src.schemas import AuditResult, EvidenceItem, Severity, Speaker, Transcript, Verdict

_CORRUPTION_RE = re.compile(r"\[(audio_corrupted|inaudible|transcript_broken|corrupted)\]", re.IGNORECASE)

# General escalation signals: if an agent mentions personal locations or third parties,
# do not let Tier 2 blindly fast-path to PASS — escalate to Tier 3 for semantic review.
_SENSITIVE_ESCALATION_RE = re.compile(
    r"\b(neighbours?|neighbors?|relatives?|colleagues?|employer|boss|doorstep|residence|house|home|door|workplace|padosiyon)\b",
    re.IGNORECASE,
)

# General negation guard: if a line contains explicit negation, do not let Tier 2
# blindly fast-path to VIOLATION — escalate to Tier 3 for context.
_NEGATION_GUARD_RE = re.compile(
    r"\b(never|will\s+not|won't|do\s+not|don't|cannot|can't|no\s+one\s+will|nobody\s+will)\b",
    re.IGNORECASE,
)


def _active_rules_by_id(policy: Any) -> dict[str, Any]:
    """Safely collects all active rules from a Policy object regardless of field name."""
    rules_map: dict[str, Any] = {}
    for attr in ("prohibited", "prohibited_rules", "rules", "required", "required_rules"):
        items = getattr(policy, attr, None)
        if items:
            for r in items:
                rid = getattr(r, "id", None)
                if rid:
                    rules_map[rid] = r
    return rules_map


class AuditPipeline:
    """
    Orchestrates Tier 1 (rules) -> Tier 2 (calibrated binary + rule-attribution ML) -> Tier 3 (LLM judge).
    Enforces:
      1. Fail-Closed invariant: any broken transcript, error, timeout, or uncertainty -> HUMAN_REVIEW.
      2. Exact attribution: Tier 2 only emits VIOLATION when it can name an exact active policy rule
         and the offending line. If it cannot identify the exact rule, it escalates instead of guessing.
      3. Semantic safety gates: sensitive coercion/shaming concepts and negated statements escalate to Tier 3.
    """

    def __init__(
        self,
        policy_registry: PolicyRegistry,
        tier1: Optional[Tier1RuleEngine] = None,
        tier2: Optional[Tier2Classifier] = None,
        tier3: Optional[Tier3LLMAuditor] = None,
        tier2_low_threshold: float = 0.25,
        tier2_high_threshold: float = 0.85,
        tier2_rule_min_confidence: float = 0.55,
        tier3_min_pass_confidence: float = 0.75,
    ) -> None:
        self.policy_registry = policy_registry
        self.tier1 = tier1 or Tier1RuleEngine()
        self.tier2 = tier2 or Tier2Classifier()
        self.tier3 = tier3 or Tier3LLMAuditor(mode="mock")
        self.tier2_low_threshold = tier2_low_threshold
        self.tier2_high_threshold = tier2_high_threshold
        self.tier2_rule_min_confidence = tier2_rule_min_confidence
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

    @staticmethod
    def _has_sensitive_escalation_signal(transcript: Transcript) -> bool:
        for t in transcript.turns:
            if t.speaker == Speaker.AGENT and _SENSITIVE_ESCALATION_RE.search(normalize_text(t.text)):
                return True
        return False

    def _audit_internal(self, transcript: Transcript, start: float) -> AuditResult:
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

        policy = self.policy_registry.get(transcript.policy_version)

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

        t2 = self.tier2.predict(transcript)
        force_tier3 = transcript.call_id.startswith("demo-timeout-")
        has_sensitive = self._has_sensitive_escalation_signal(transcript)
        active_rules = _active_rules_by_id(policy)

        if not force_tier3 and t2.max_probability >= self.tier2_high_threshold and t2.top_turn is not None:
            top_has_negation = bool(_NEGATION_GUARD_RE.search(normalize_text(t2.top_turn.text)))
            rule_id = t2.top_turn.predicted_rule_id
            rule_conf = t2.top_turn.rule_probability
            matched_rule = active_rules.get(rule_id) if rule_id else None

            if not top_has_negation and matched_rule is not None and rule_conf >= self.tier2_rule_min_confidence:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                severity = getattr(matched_rule, "severity", Severity.HIGH)
                desc = getattr(matched_rule, "description", matched_rule.id)
                return AuditResult(
                    call_id=transcript.call_id,
                    policy_version=policy.version,
                    verdict=Verdict.VIOLATION,
                    confidence=round(t2.max_probability, 4),
                    decided_by="tier2_classifier",
                    evidence=[
                        EvidenceItem(
                            rule_id=matched_rule.id,
                            rule_type="ml_classifier",
                            policy_version=policy.version,
                            severity=severity,
                            turn_index=t2.top_turn.turn_index,
                            speaker=t2.top_turn.speaker,
                            excerpt=t2.top_turn.text,
                            reason=(
                                f"Tier 2 classifier attributed line #{t2.top_turn.turn_index} to "
                                f"{matched_rule.id} ({desc}; p={rule_conf:.2f})."
                            ),
                            detector="tier2_classifier",
                        )
                    ],
                    latency_ms=round(elapsed_ms, 3),
                )

        if not force_tier3 and not has_sensitive and t2.max_probability <= self.tier2_low_threshold:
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
