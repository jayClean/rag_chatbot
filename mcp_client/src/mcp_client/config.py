from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-5"

    mcp_transport: str = "stdio"
    mcp_server_url: str = "http://mcp-server:8000/mcp"
    mcp_server_command: str = "python"
    mcp_server_args: list[str] = ["-m", "mcp_server.server"]
    mcp_server_auth_token: str | None = None

    client_api_keys: list[str] = ["changeme-dev-key"]
    cors_allowed_origins: list[str] = ["http://localhost:5173"]
    rate_limit_per_minute: int = 60


settings = Settings()
