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

    # Tool execution retries (READ-only tools only; bounded exponential backoff)
    tool_max_retries: int = 2
    tool_retry_initial_delay: float = 1.0
    tool_retry_max_delay: float = 8.0
    tool_retry_backoff_factor: float = 2.0
    tool_retry_jitter: bool = True

    # Context-window management and summarization
    context_summarization_enabled: bool = True
    # Override; when None the configured model's profile max_input_tokens is used.
    context_token_budget: int | None = None
    context_fallback_token_budget: int = 128_000
    summarization_trigger_fraction: float = 0.85
    summarization_keep_messages: int = 20
    summarization_input_token_budget: int = 4000
    summarization_max_tokens: int = 2048
    summarization_truncate_args_max_chars: int = 2000
    tool_result_max_chars: int = 20_000

    # Persistent user long-term memory
    memory_enabled: bool = True
    memory_max_items: int = 8
    memory_token_budget: int = 600
    memory_search_limit: int = 50
    memory_temporary_ttl_days: int = 30

    # PII detection, redaction and privacy policy
    pii_guardrails_enabled: bool = True
    pii_local_detection: bool = True
    pii_log_redaction_enabled: bool = True
    pii_external_llm_redaction: bool = True
    pii_memory_protection: bool = True
    pii_min_confidence: float = 0.75
    pii_default_action: str = "redact"
    pii_tool_protection_enabled: bool = True
    pii_response_redaction_enabled: bool = True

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
