from __future__ import annotations

import re
import unicodedata

_ASR_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bo\s+t\s+p\b", re.IGNORECASE), "otp"),
    (re.compile(r"\bc\s+v\s+v\b", re.IGNORECASE), "cvv"),
    (re.compile(r"\bk\s+y\s+c\b", re.IGNORECASE), "kyc"),
    (re.compile(r"\br\s+b\s+i\b", re.IGNORECASE), "rbi"),
    (re.compile(r"\be\s+m\s+i\b", re.IGNORECASE), "emi"),
    (re.compile(r"\bp\s+a\s+n\b", re.IGNORECASE), "pan"),
    (re.compile(r"\b100\s*percent\b", re.IGNORECASE), "100%"),
    (re.compile(r"\b100\s*%\b"), "100%"),
    (re.compile(r"\brisk\s+free\b", re.IGNORECASE), "risk-free"),
    (re.compile(r"\bsure\s+shot\b", re.IGNORECASE), "sure shot"),
]

_REPEAT_CHAR_RE = re.compile(r"([a-zA-Z])\1{2,}")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """
    Deterministic text normalization for ASR noise and Hinglish transcripts.
    Preserves semantic tokens while smoothing spacing, casing, and elongated characters.
    """
    cleaned = unicodedata.normalize("NFKC", text).lower()
    cleaned = _REPEAT_CHAR_RE.sub(r"\1", cleaned)
    for pattern, repl in _ASR_REPLACEMENTS:
        cleaned = pattern.sub(repl, cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned
