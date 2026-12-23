from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str

    # Authentication
    secret_key: str
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 7
    langgraph_database_url: str

    # Redis
    redis_url: str | None = None
    redis_stream_maxlen: int = 10000
    redis_stream_ttl_seconds: int = 7 * 24 * 3600
    redis_recent_activity_concurrency: int = 10
    rate_limit_enabled: bool = True
    rate_limit_fail_open: bool = True

    # Idempotency
    idempotency_ttl_hours: int = 24
    idempotency_lock_seconds: int = 30
    idempotency_wait_timeout_seconds: float = 5.0
    idempotency_cleanup_interval_seconds: int = 300

    # Transactional outbox
    outbox_lease_seconds: int = 30
    outbox_poll_interval_seconds: float = 1.0
    outbox_batch_size: int = 20
    outbox_retry_base_seconds: float = 1.0
    outbox_retry_max_seconds: float = 300.0
    outbox_max_attempts: int = 10
    outbox_retention_days: int = 7
    outbox_dead_letter_retention_days: int = 30
    outbox_dedupe_ttl_seconds: int = 7 * 24 * 3600
    outbox_stop_timeout_seconds: float = 5.0

    # Durable run execution
    run_execution_lease_seconds: int = 30
    run_execution_heartbeat_interval_seconds: float = 10.0
    run_recovery_interval_seconds: float = 5.0
    run_recovery_batch_size: int = 20
    run_cancel_poll_interval_seconds: float = 1.0
    run_shutdown_timeout_seconds: float = 10.0

    # Database connection pool
    database_pool_size: int = 10
    database_max_overflow: int = 20
    database_pool_timeout_seconds: float = 30.0
    database_pool_recycle_seconds: int = 1800

    # GitHub OAuth orchestration claims. A claim older than this is reclaimable
    # after a crashed/stalled worker; it intentionally exceeds the 10-minute
    # OAuth attempt TTL by default.
    oauth_orchestration_stale_seconds: int = 900

    integration_encryption_key: str
    github_client_id: str | None = None
    github_client_secret: str | None = None
    github_oauth_callback_url: str | None = None
    database_ssl: bool = False

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        case_sensitive=False,
    )


settings = Settings()
