**Submission Header:** Problem 4 - AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Mishita Verma
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BAI10899
**GitHub Repository Link:** https://github.com/mishitaverma/yubi-voice-agent-auditor
**Target Commit Hash:** e998592e4facff164cc36feb850591d008deaf83

## 1. Problem Definition
Financial voice agents handling 100,000+ daily calls face strict regulatory risk. Missing a single breach—guaranteed return promises, OTP/CVV solicitation, borrower harassment, or skipped recording disclosures—creates legal liability. Keyword filters break on ASR typos, Hinglish, paraphrases, and negated reassurances, while running an LLM on every call is too slow and expensive. We need a fail-closed, auditable, scalable compliance pipeline.

## 2. Solution Approach with Use Case
1. Transcripts arrive at `POST /api/v1/calls` with an explicit `policy_version`.
2. FastAPI enqueues calls into Redis Streams and returns immediately.
3. Workers run a 3-tier funnel (Deterministic Rules -> Two-Stage ML Classifier -> LLM Judge).
4. Verdicts and exact line-level evidence commit to PostgreSQL before Redis `XACK`.
5. Compliance officers triage `VIOLATION` and `HUMAN_REVIEW` queues at `http://127.0.0.1:8000`.

**Trade-Off:** Clear cases resolve locally in milliseconds; uncertain cases escalate to Tier 3 (or `HUMAN_REVIEW` without a live LLM).

## 3. User Interface Design
The FastAPI + Jinja2 dashboard (`src/api/templates/dashboard.html`) uses a dark, high-contrast layout:
* KPI cards show Total Audited, Violations, Human Review, and Pass counts.
* Filter tabs isolate `Violations Only` and `Human Review` queues.
* Each card displays verdict, policy version, tier, latency, broken `rule_id`, offending excerpt, and expandable transcript.

## 4. System Architecture & Technical Approach
* **Tier 1 (Deterministic Rules):** Loads immutable YAML policies (`v1.0.0`, `v1.1.0`). Enforces speaker scoping, ASR typo tolerance (`rapidfuzz`), Hinglish/spacing normalization, clause-scoped negation (splitting on punctuation and `but`/`however` so safe clauses never hide threats), and temporal ordering.
* **Tier 2 (Two-Stage ML):** Word (1-2) + Character (3-5) TF-IDF with calibrated Logistic Regression (binary violation detector + 4-class rule attributor). Emits `VIOLATION` only when violation probability (`>= 0.85`) and rule attribution (`>= 0.55`) are confident.
* **Tier 3 (LLM Judge):** Wraps transcripts in `<untrusted_transcript>` tags against prompt injection. Supports `openai_compatible` APIs; `mock` mode fails closed to `HUMAN_REVIEW`.
* **Queue & DB:** Redis Streams Consumer Groups (`XADD`, `XREADGROUP`, `XACK`, `XAUTOCLAIM`) + PostgreSQL (`UNIQUE(call_id, policy_version)`).

## 5. Invariants, Concurrency & Edge Conditions
* **Fail-Closed Safety:** Broken transcripts, LLM timeouts (simulated only via `simulate_timeout`), malformed JSON, unknown policy versions, low-confidence `PASS` (`< 0.75`), and unjudged mock Tier 3 calls resolve to `HUMAN_REVIEW`.
* **Crash-Safe Idempotency:** Workers call `XACK` only after PostgreSQL commits. The `SIGKILL` crash test (`tests/test_crash_recovery.py`) confirms pending Redis messages before killing Worker 1, then verifies exactly 20 PostgreSQL rows after Worker 2 recovers (`2 passed in 3.36s`).
* **Edge Cases:** Clause-scoped negation, prompt injection, Hinglish/ASR typos, policy diffs, and data-leakage isolation.

## 6. Empirical Benchmarks & Performance Metrics
Environment: Docker (`python:3.11.9-slim`, `postgres:16.4-alpine`, `redis:7.4-alpine`) on macOS (MacBook Air M2).

* **Test Suite (`make test`):** `36 passed in 3.56s` (0 failures).
* **Unseen Sentences (`src/data/evaluate_unseen.py`, `n = 20`, zero tuning, mock Tier 3):**
  * Unseen Violations (`n = 10`): `VIOLATION = 5` | `HUMAN_REVIEW = 4` | `PASS = 1`
  * Unseen Clean (`n = 10`): `PASS = 2` | `HUMAN_REVIEW = 8` | `VIOLATION = 0`
* **E2E Load Test (`src/data/load_test_e2e.py`, API -> Redis -> Worker -> Postgres):**
  * Persisted: `200 / 200` | API Ingest: `0.20 s` | Total E2E: `0.64 s`
  * Throughput: `313.5 calls/sec` (**27,089,174 calls/day**)
  * API Latency: `p50 = 0.61 ms` | `p95 = 0.86 ms` | `p99 = 1.09 ms`
  * Worker Latency: `p50 = 2.19 ms` | `p95 = 2.56 ms` | `p99 = 2.86 ms`

## 7. Trade-Off Analysis & Scalability Limits
* **Trade-Off:** CPU TF-IDF + Logistic Regression achieves sub-3ms p99 worker latency at zero GPU cost, but routes nuanced unseen calls to `HUMAN_REVIEW` when no live LLM is attached.
* **10x Scale Bottlenecks & Remediation:** At 1M+ daily calls, single-node PostgreSQL writes and external LLM rate limits bottleneck throughput. Remediation: horizontally scale stateless Redis workers, add PgBouncer pooling with batched inserts, and route Tier 3 through an async rate-limited LLM gateway with fail-closed circuit breakers.

## 8. AI Assistance Audit Log
**AI Tools Used:** Gemini (architecture, code generation, debugging, documentation).
**Documented AI Mistake & Fix:** An earlier build reported 100% precision/recall because AI-generated regexes in `tier3_llm.py` and `pipeline.py` overfit test sentences, and mock Tier 3 defaulted to `PASS`. A code review caught this overfitting and fail-open behavior. We removed all test-fitted patterns and `demo-timeout-` hooks, made mock Tier 3 fail closed to `HUMAN_REVIEW`, added clause-scoped negation in `tier1_rules.py`, updated tests for honest `HUMAN_REVIEW` behavior, and re-evaluated on 20 unseen sentences without tuning rules.
