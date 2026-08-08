from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "qwen3:8b"

    mcp_transport: str = "stdio"
    mcp_server_url: str = "http://mcp-server:8000/mcp"
    mcp_server_command: str = "python"
    mcp_server_args: list[str] = ["-m", "mcp_server.server"]
    mcp_server_auth_token: str | None = None

    client_api_keys: list[str] = ["changeme-dev-key"]
    cors_allowed_origins: list[str] = ["http://localhost:5173"]
    rate_limit_per_minute: int = 60

    log_level: str = "INFO"


settings = Settings()
