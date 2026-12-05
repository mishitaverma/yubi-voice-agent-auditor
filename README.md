# AI Voice Agent Safety & Invariant Auditor

A fail-closed, horizontally scalable compliance auditing pipeline for financial services voice-agent transcripts. Built with **FastAPI, PostgreSQL, Redis Streams, Scikit-Learn, and Docker**.

## Violations Dashboard

![Violations Dashboard](assets/dashboardLive.png)

## Violations Dashboard

![Violations Dashboard](assets/dashboardLive.png)

## Architecture

    POST /api/v1/calls --> Redis Streams (Consumer Group) --> Audit Worker(s)
                                                                    |
                      +---------------------------------------------+
                      v
       +--------------------------------+
       | Tier 1: Versioned YAML Rules   |  (Regex, fuzzy ASR typos, speaker scoping, order state machine)
       +---------------+----------------+
                       | No deterministic violation
                       v
       +--------------------------------+
       | Tier 2: Two-Stage ML Model     |  (Binary violation detector + multi-class exact rule attributor)
       +---------------+----------------+
                       | Uncertain band / sensitive signal / negation --> Escalate
                       v
       +--------------------------------+
       | Tier 3: LLM Compliance Judge   |  (XML-isolated prompt, strict JSON, zero-key mock mode default)
       +---------------+----------------+
                       | Broken transcript / timeout / error / low confidence --> HUMAN_REVIEW
                       v
            PostgreSQL (UNIQUE(call_id, policy_version)) --> XACK in Redis

## Quick Start (One Command)

Requires Docker Desktop running:

    make run    # Builds & starts Postgres, Redis, API, Worker + seeds 28 demo calls (incl. 3 HUMAN_REVIEW)
    make test   # Runs all 34 tests inside Docker (incl. data-leakage & live SIGKILL crash recovery)
    make bench  # Runs held-out precision/recall evaluation + 5,000-call load test
    make down   # Stops and cleans up all containers and volumes

Open the Violations Dashboard at **http://127.0.0.1:8000**.

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| GET | / | Violations Dashboard (prioritizes VIOLATION and HUMAN_REVIEW) |
| GET | /health | Service health check |
| POST | /api/v1/calls | Enqueues a transcript to Redis Streams (?sync=true for immediate audit) |
| GET | /api/v1/audits | Lists audited calls (optional ?verdict=VIOLATION, HUMAN_REVIEW, or PASS) |
| GET | /api/v1/audits/{call_id} | Fetches full audit verdict, line-level evidence, and transcript |
| GET | /api/v1/stats | Aggregated verdict counts |
