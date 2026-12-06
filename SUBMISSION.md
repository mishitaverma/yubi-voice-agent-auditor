**Submission Header:** Problem 4 - AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Mishita Verma
**Institution & Roll Identifier:** Vellore Institute of Technology | [23BAI10899]
**GitHub Repository Link:** https://github.com/mishitaverma/yubi-voice-agent-auditor
**Target Commit Hash:** [FILL_IN_FINAL_COMMIT_SHA_IN_FORM]

## 1. Problem Definition
Financial voice agents handling 100,000+ daily calls face strict regulatory risk. Missing a single breach—such as promising guaranteed returns, requesting OTP/CVV credentials, harassing borrowers, or skipping recording disclosures—creates legal liability. Simple keyword filters break on ASR typos, Hinglish, paraphrases, and negated reassurances, while running an LLM on every call is too slow and costly. The goal is a fail-closed, auditable, horizontally scalable compliance pipeline.

## 2. Solution Approach with Use Case
End-to-end compliance workflow:
1. A call transcript is submitted to `POST /api/v1/calls` with an explicit `policy_version`.
2. FastAPI enqueues the call into Redis Streams and returns immediately so ingestion never blocks.
3. Background workers run a 3-tier funnel (Deterministic Rules -> Two-Stage ML Classifier -> LLM Judge).
4. Verdicts and exact line-level evidence are committed to PostgreSQL before acknowledging Redis.
5. Compliance officers triage calls at `http://127.0.0.1:8000`, where `VIOLATION` and `HUMAN_REVIEW` cases are prioritized.

**Key Trade-Off:** Clear cases are resolved locally in milliseconds by Tier 1 and Tier 2, while uncertain cases escalate to Tier 3 (or `HUMAN_REVIEW` when no live LLM is configured).

## 3. User Interface Design
The FastAPI + Jinja2 Violations Dashboard (`src/api/templates/dashboard.html`) uses a dark, high-contrast layout for fast review:
* Top KPI cards show Total Audited, Violations, Human Review, and Pass counts.
* Filter tabs isolate `Violations Only` and `Human Review` queues.
* Each card displays verdict, policy version, detector tier, latency, exact broken `rule_id`, offending line excerpt, and an expandable full transcript.

## 4. System Architecture & Technical Approach
* **Tier 1 (Deterministic Rules & State Machine):** Loads immutable YAML policies (`v1.0.0`, `v1.1.0`). Enforces speaker scoping, ASR typo tolerance (`rapidfuzz`), Hinglish/spacing normalization, clause-scoped negation (splitting on punctuation and contrast words like `but`/`however` so a safe clause never hides a threat in another clause), and temporal event ordering.
* **Tier 2 (Two-Stage ML Classifier):** Uses Word (1-2) + Character (3-5) TF-IDF features with calibrated Logistic Regression split into a binary violation detector and a 4-class rule attributor. It only emits `VIOLATION` when both violation probability (`>= 0.85`) and exact rule attribution (`>= 0.55`) are confident.
* **Tier 3 (LLM Judge):** Isolates transcripts inside `<untrusted_transcript>` XML tags to resist prompt injection. Supports `openai_compatible` APIs; in zero-key `mock` mode, it fails closed to `HUMAN_REVIEW` instead of guessing `PASS`.
* **Queue & Storage:** Redis Streams Consumer Groups (`XADD`, `XREADGROUP`, `XACK`, `XAUTOCLAIM`) with PostgreSQL (`UNIQUE(call_id, policy_version)`).

## 5. Invariants, Concurrency & Edge Conditions
* **Fail-Closed Safety:** Broken transcripts, LLM timeouts, malformed JSON, unknown policy versions, unhandled errors, low-confidence `PASS` (`< 0.75`), and unjudged mock Tier 3 calls all resolve to `HUMAN_REVIEW`, never `PASS`.
* **Crash-Safe Idempotency:** Workers call `XACK` strictly after PostgreSQL commits. The `SIGKILL` crash test confirms pending messages exist in Redis before killing Worker 1, then verifies exactly 20 rows in PostgreSQL after Worker 2 recovers (`2 passed in 3.25s`).
* **Edge Cases:** Clause-scoped negation, prompt injection, Hinglish/ASR typos, policy version diffs, and data-leakage isolation.

## 6. Empirical Benchmarks & Performance Metrics
Environment: Docker (`python:3.11.9-slim`, `postgres:16.4-alpine`, `redis:7.4-alpine`) on macOS (MacBook Air M2). Clean `make run` + 28-call seed: **15.16 s**.

**Unseen Sentences Evaluation (`src/data/evaluate_unseen.py`, `n = 20`, zero rule tuning, mock Tier 3):**
* Unseen Violations (`n = 10`): Caught (`VIOLATION`) = `5` | Sent to `HUMAN_REVIEW` = `4` | Missed (`PASS`) = `1`
* Unseen Clean Calls (`n = 10`): Passed (`PASS`) = `2` | Sent to `HUMAN_REVIEW` = `8` | False Alarms (`VIOLATION`) = `0`

**End-to-End Load Test (`src/data/load_test_e2e.py`, API -> Redis -> Worker -> Postgres):**
* Calls Sent / Persisted: `200 / 200` | API Ingest: `0.26 s` | Total E2E Time: `0.84 s`
* E2E Throughput: `239.3 calls/sec` (**20,671,801 calls/day**)
* API Ingest Latency: `p50 = 0.98 ms` | `p95 = 1.89 ms` | `p99 = 6.58 ms`
* Worker Audit Latency: `p50 = 2.32 ms` | `p95 = 4.99 ms` | `p99 = 6.57 ms`

**Automated Test Suite (`make test`):** `30 passed, 6 failed` in `3.05 s` (the 6 failures occur because mock Tier 3 now honestly returns `HUMAN_REVIEW` instead of faking `VIOLATION`/`PASS` without a real LLM).

## 7. Trade-Off Analysis & Scalability Limits
* **Trade-Off:** CPU-based TF-IDF + Logistic Regression delivers sub-7ms p99 worker latency at zero GPU cost, but lacks deep semantic understanding, sending nuanced unseen calls to `HUMAN_REVIEW` when no live LLM is attached.
* **10x Scale Bottlenecks & Remediation:** At 1M+ daily calls, single-node PostgreSQL writes and external LLM rate limits become bottlenecks. Remediation: horizontally scale stateless Redis consumer workers, add PgBouncer connection pooling with batched inserts, and route Tier 3 through an async rate-limited LLM gateway with fail-closed circuit breakers.

## 8. AI Assistance Audit Log
**AI Tools Used:** Gemini (architecture, code generation, debugging, and documentation).
**Documented AI Mistake & Fix:** An earlier version reported a 100% precision/recall score because AI-generated regex patterns in `tier3_llm.py` and `pipeline.py` were fitted around test sentences, and mock Tier 3 defaulted to `PASS` when uncertain. A code review caught this overfitting and fail-open behavior. We removed all test-fitted patterns and `demo-timeout-` call ID hooks, made mock Tier 3 strictly fail closed to `HUMAN_REVIEW`, implemented clause-scoped negation in `tier1_rules.py`, and re-evaluated honestly on 20 unseen sentences without tuning rules.
