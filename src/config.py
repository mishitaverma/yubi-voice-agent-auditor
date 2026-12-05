from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://yubi:yubi@localhost:5432/yubi_audit"
    redis_url: str = "redis://localhost:6379/0"
    redis_stream_key: str = "calls:stream"
    redis_consumer_group: str = "audit_workers"
    policies_dir: str = "policies"
    tier2_model_path: str = "artifacts/tier2_model.joblib"
    llm_mode: str = "mock"
    llm_timeout_sec: float = 5.0
    claim_idle_ms: int = 15000
    worker_batch_size: int = 20


settings = Settings()
