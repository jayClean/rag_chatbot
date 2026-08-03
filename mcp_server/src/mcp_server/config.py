from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection_name: str = "documents"

    embedding_model_name: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 384

    chunk_size_tokens: int = 230
    chunk_overlap_tokens: int = 40

    max_pdf_size_mb: int = 20

    mcp_server_transport: str = "stdio"
    mcp_server_host: str = "0.0.0.0"
    mcp_server_port: int = 8000
    mcp_server_auth_token: str | None = None

    log_level: str = "INFO"


settings = Settings()
