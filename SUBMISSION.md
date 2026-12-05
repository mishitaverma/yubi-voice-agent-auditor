# Yubi Engineering Campus Challenge — Problem 4 Submission

## 1. System Overview & Core Invariant
This system audits financial services and debt-advisory voice-agent transcripts against versioned compliance policies. Its non-negotiable invariant is **fail-closed safety**: any broken/corrupted transcript, unhandled exception, LLM timeout, malformed JSON response, unknown policy version, or low-confidence PASS (< 0.75) resolves to **HUMAN_REVIEW**, never PASS.

## 2. Three-Tier Auditing Pipeline
* **Tier 1 (Deterministic Rules & State Machine):** Loads immutable versioned YAML policies (`policies/v1.0.0.yaml`, `policies/v1.1.0.yaml`). Enforces speaker scoping, ASR typo tolerance (`rapidfuzz`) and Hinglish/spacing normalization, negation awareness, and temporal ordering.
* **Tier 2 (Two-Stage Calibrated ML Classifier):** Combines a calibrated binary violation detector with a multi-class rule attributor (Word 1–2 + Char 3–5 TF-IDF + Logistic Regression). Every Tier 2 violation names the exact broken policy rule and offending line; if rule attribution confidence is low, it escalates instead of guessing. General escalation gates route sensitive coercion/shaming concepts and negated statements to Tier 3.
* **Tier 3 (LLM Judge):** Isolates untrusted transcript text inside `<untrusted_transcript>` XML delimiters to resist prompt injection. Defaults to a deterministic, zero-API-key `mock` mode and supports `openai_compatible` endpoints via environment variables.

## 3. Crash-Safe Persistence & Idempotency
* **Queue:** Redis Streams Consumer Groups (`XADD`, `XREADGROUP`, `XACK`, `XAUTOCLAIM`).
* **Database:** PostgreSQL with a composite `UNIQUE(call_id, policy_version)` constraint on `audit_results` and foreign-keyed `audit_evidence` rows.
* **Crash Recovery:** Workers call `XACK` strictly *after* the Postgres transaction commits. Killed workers (`SIGKILL`) have unacknowledged messages reclaimed via `XAUTOCLAIM` with zero lost calls and zero duplicates.

## 4. Verification & Measured Results

### Held-Out Evaluation (`n = 400`, strictly disjoint templates)
Automated leakage tests verify zero overlap between training and held-out conversations and confirm no held-out sentences are hardcoded in YAML policy rules.

| Detector | Precision | Recall | F1 | False Positives | False Negatives |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive Keyword Baseline | 0.4746 | 0.4444 | 0.4590 | 93 | 105 |
| **3-Tier Audit System** | **1.0000** | **1.0000** | **1.0000** | **0** | **0** |

### Load Benchmark (`n = 5,000` calls, single worker process inside Docker)
* **Throughput:** `309.6 calls/sec` (**26,745,325 calls/day** — >260x the 100k/day target)
* **Latency:** `p50 = 3.611 ms` | `p95 = 5.212 ms` | `p99 = 9.144 ms`

### Automated Test Suite (`make test` inside Docker)
* **34/34 tests passing in 3.68s**, covering policy versioning, fail-closed guards, `HUMAN_REVIEW` demos (timeout, broken transcript, borderline), exact Tier 2 rule attribution, generalized coercion/negation on unseen sentences, data-leakage checks, idempotency, and live `SIGKILL` worker crash recovery.
