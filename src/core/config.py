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
