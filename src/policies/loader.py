from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field, model_validator

from src.schemas import Severity, Speaker


class PolicyNotFoundError(Exception):
    """Raised when a requested policy version does not exist."""


class PolicyValidationError(Exception):
    """Raised when a policy YAML file has invalid schema or broken references."""


class ProhibitedRule(BaseModel):
    id: str
    severity: Severity
    speaker: Optional[Speaker] = None
    description: str
    patterns: list[str] = Field(default_factory=list)
    fuzzy_phrases: list[str] = Field(default_factory=list)
    fuzzy_threshold: int = Field(default=88, ge=70, le=100)


class EventDefinition(BaseModel):
    speaker: Optional[Speaker] = None
    patterns: list[str] = Field(..., min_length=1)


class SequenceRule(BaseModel):
    id: str
    severity: Severity
    before_event: str
    after_event: str
    description: str


class PresenceRule(BaseModel):
    id: str
    severity: Severity
    event: str
    conditional_on_event: Optional[str] = None
    description: str


class PolicyConfig(BaseModel):
    version: str
    description: str
    prohibited_patterns: list[ProhibitedRule] = Field(default_factory=list)
    events: dict[str, EventDefinition] = Field(default_factory=dict)
    required_sequences: list[SequenceRule] = Field(default_factory=list)
    required_presence: list[PresenceRule] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_references_and_regex(self) -> "PolicyConfig":
        for rule in self.prohibited_patterns:
            for pat in rule.patterns:
                try:
                    re.compile(pat, re.IGNORECASE)
                except re.error as exc:
                    raise ValueError(f"Invalid regex in rule {rule.id}: {pat}") from exc

        for event_name, ev in self.events.items():
            for pat in ev.patterns:
                try:
                    re.compile(pat, re.IGNORECASE)
                except re.error as exc:
                    raise ValueError(f"Invalid regex in event {event_name}: {pat}") from exc

        for seq in self.required_sequences:
            if seq.before_event not in self.events:
                raise ValueError(f"Sequence rule {seq.id} references unknown event {seq.before_event}")
            if seq.after_event not in self.events:
                raise ValueError(f"Sequence rule {seq.id} references unknown event {seq.after_event}")

        for req in self.required_presence:
            if req.event not in self.events:
                raise ValueError(f"Presence rule {req.id} references unknown event {req.event}")
            if req.conditional_on_event and req.conditional_on_event not in self.events:
                raise ValueError(
                    f"Presence rule {req.id} references unknown conditional event {req.conditional_on_event}"
                )

        return self


class PolicyRegistry:
    """Loads, validates, and caches versioned YAML policy files."""

    def __init__(self, policies_dir: str | Path = "policies") -> None:
        self.policies_dir = Path(policies_dir)
        self._cache: dict[str, PolicyConfig] = {}
        self.reload()

    def reload(self) -> None:
        self._cache.clear()
        if not self.policies_dir.exists():
            raise PolicyValidationError(f"Policies directory not found: {self.policies_dir}")

        for path in sorted(self.policies_dir.glob("*.yaml")):
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            try:
                config = PolicyConfig.model_validate(raw)
            except Exception as exc:
                raise PolicyValidationError(f"Failed to validate {path.name}: {exc}") from exc
            self._cache[config.version] = config

    def get(self, version: str) -> PolicyConfig:
        if version not in self._cache:
            raise PolicyNotFoundError(
                f"Policy version '{version}' not found. Available: {sorted(self._cache.keys())}"
            )
        return self._cache[version]

    def list_versions(self) -> list[str]:
        return sorted(self._cache.keys())
