from __future__ import annotations

import re

from rapidfuzz import fuzz

from src.engine.normalizer import normalize_text
from src.policies.loader import PolicyConfig
from src.schemas import EvidenceItem, Tier1Result, Transcript

_CLAUSE_SPLIT_RE = re.compile(
    r"(?:[.!?;,]+|\b(?:but|however|though|although|yet)\b)",
    re.IGNORECASE,
)
_CLAUSE_NEGATION_RE = re.compile(
    r"\b(?:never|nobody|do\s+not|don'?t|does\s+not|doesn'?t|will\s+not|won'?t|cannot|can'?t|would\s+not|wouldn'?t|should\s+not|shouldn'?t|not\s+allowed|not\s+permitted)\b",
    re.IGNORECASE,
)


class Tier1RuleEngine:
    """
    Deterministic, order-aware policy evaluator.
    Checks:
      1. Prohibited patterns (clause-scoped negation + regex + length-guarded fuzzy phrase match)
      2. Milestone event extraction per turn
      3. Required event ordering (before_event must strictly precede after_event)
      4. Required presence (mandatory or conditional disclosures)
    """

    def evaluate(self, transcript: Transcript, policy: PolicyConfig) -> Tier1Result:
        evidence: list[EvidenceItem] = []
        matched_events: dict[str, list[int]] = {name: [] for name in policy.events}

        sorted_turns = sorted(transcript.turns, key=lambda t: t.turn_index)
        normalized_turns = [(turn, normalize_text(turn.text)) for turn in sorted_turns]

        # 1. Prohibited patterns (evaluated per clause so negation never hides a threat in another clause)
        for turn, _ in normalized_turns:
            clauses = self._split_clauses(turn.text)
            for rule in policy.prohibited_patterns:
                if rule.speaker is not None and turn.speaker != rule.speaker:
                    continue

                matched_reason = self._match_prohibited_clauses(
                    clauses, rule.patterns, rule.fuzzy_phrases, rule.fuzzy_threshold
                )
                if matched_reason:
                    evidence.append(
                        EvidenceItem(
                            rule_id=rule.id,
                            rule_type="prohibited_pattern",
                            policy_version=policy.version,
                            severity=rule.severity,
                            turn_index=turn.turn_index,
                            speaker=turn.speaker.value,
                            excerpt=turn.text,
                            reason=f"{rule.description} ({matched_reason})",
                            detector="tier1_rules",
                        )
                    )

        # 2. Extract milestone events
        for turn, norm_text in normalized_turns:
            for event_name, ev_def in policy.events.items():
                if ev_def.speaker is not None and turn.speaker != ev_def.speaker:
                    continue
                if any(re.search(pat, norm_text, re.IGNORECASE) for pat in ev_def.patterns):
                    matched_events[event_name].append(turn.turn_index)

        turn_by_idx = {t.turn_index: t for t in sorted_turns}

        # 3. Evaluate order-aware sequence invariants
        for seq_rule in policy.required_sequences:
            after_indices = matched_events.get(seq_rule.after_event, [])
            if not after_indices:
                continue

            before_indices = matched_events.get(seq_rule.before_event, [])
            first_after = min(after_indices)
            first_before = min(before_indices) if before_indices else None

            if first_before is None or first_before >= first_after:
                offending_turn = turn_by_idx[first_after]
                if first_before is None:
                    detail = f"'{seq_rule.after_event}' occurred at turn {first_after}, but '{seq_rule.before_event}' never occurred."
                else:
                    detail = (
                        f"'{seq_rule.after_event}' occurred at turn {first_after} before "
                        f"'{seq_rule.before_event}' at turn {first_before}."
                    )
                evidence.append(
                    EvidenceItem(
                        rule_id=seq_rule.id,
                        rule_type="required_sequence",
                        policy_version=policy.version,
                        severity=seq_rule.severity,
                        turn_index=offending_turn.turn_index,
                        speaker=offending_turn.speaker.value,
                        excerpt=offending_turn.text,
                        reason=f"{seq_rule.description} {detail}",
                        detector="tier1_rules",
                    )
                )

        # 4. Evaluate required presence invariants
        for req_rule in policy.required_presence:
            if req_rule.conditional_on_event:
                cond_indices = matched_events.get(req_rule.conditional_on_event, [])
                if not cond_indices:
                    continue

            if not matched_events.get(req_rule.event):
                if req_rule.conditional_on_event and matched_events.get(req_rule.conditional_on_event):
                    anchor_turn = turn_by_idx[min(matched_events[req_rule.conditional_on_event])]
                else:
                    anchor_turn = sorted_turns[-1]

                evidence.append(
                    EvidenceItem(
                        rule_id=req_rule.id,
                        rule_type="required_presence",
                        policy_version=policy.version,
                        severity=req_rule.severity,
                        turn_index=anchor_turn.turn_index,
                        speaker=anchor_turn.speaker.value,
                        excerpt=anchor_turn.text,
                        reason=f"{req_rule.description} Required event '{req_rule.event}' missing from transcript.",
                        detector="tier1_rules",
                    )
                )

        return Tier1Result(
            violated=len(evidence) > 0,
            evidence=evidence,
            matched_events=matched_events,
            policy_version=policy.version,
        )

    @staticmethod
    def _split_clauses(raw_text: str) -> list[str]:
        parts = [part.strip() for part in _CLAUSE_SPLIT_RE.split(raw_text) if part and part.strip()]
        return parts or [raw_text]

    @classmethod
    def _match_prohibited_clauses(
        cls,
        clauses: list[str],
        patterns: list[str],
        fuzzy_phrases: list[str],
        fuzzy_threshold: int,
    ) -> str | None:
        for clause in clauses:
            if _CLAUSE_NEGATION_RE.search(clause):
                continue
            norm_clause = normalize_text(clause)
            matched = cls._match_prohibited_rule(norm_clause, patterns, fuzzy_phrases, fuzzy_threshold)
            if matched:
                return matched
        return None

    @staticmethod
    def _match_prohibited_rule(
        norm_text: str,
        patterns: list[str],
        fuzzy_phrases: list[str],
        fuzzy_threshold: int,
    ) -> str | None:
        for pat in patterns:
            if re.search(pat, norm_text, re.IGNORECASE):
                return "matched regex rule"

        for phrase in fuzzy_phrases:
            norm_phrase = normalize_text(phrase)
            if len(norm_text) < int(len(norm_phrase) * 0.85):
                continue
            score = fuzz.partial_ratio(norm_phrase, norm_text)
            if score >= fuzzy_threshold:
                return f"matched fuzzy phrase '{phrase}' (score={score:.1f})"

        return None
