"""
Configuration Management for the Agentic System.

Provides centralized, type-safe configuration loading from environment
variables with validation, secrets management integration, and feature flags.
"""

from __future__ import annotations

from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(str, Enum):
    """Deployment environment enumeration."""
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"


class LogLevel(str, Enum):
    """Logging level enumeration."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class ModelProvider(str, Enum):
    """Supported LLM providers."""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    LOCAL = "local"


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.
    
    All sensitive values use SecretStr to prevent accidental logging.
    Configuration is validated at startup time.
    """
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="AGENTIC_",
        case_sensitive=False,
        extra="ignore",
    )
    
    # ==========================================================================
    # Core Application Settings
    # ==========================================================================
    app_name: str = Field(default="agentic-system", description="Application name")
    environment: Environment = Field(
        default=Environment.DEVELOPMENT,
        description="Deployment environment"
    )
    debug: bool = Field(default=False, description="Enable debug mode")
    log_level: LogLevel = Field(default=LogLevel.INFO, description="Logging level")
    
    # ==========================================================================
    # Model / LLM Configuration
    # ==========================================================================
    default_model_provider: ModelProvider = Field(
        default=ModelProvider.ANTHROPIC,
        description="Default LLM provider"
    )
    
    # OpenAI
    openai_api_key: SecretStr | None = Field(
        default=None,
        description="OpenAI API key"
    )
    openai_model: str = Field(
        default="gpt-4-turbo-preview",
        description="Default OpenAI model"
    )
    openai_base_url: str | None = Field(
        default=None,
        description="Custom OpenAI-compatible endpoint"
    )
    
    # Anthropic
    anthropic_api_key: SecretStr | None = Field(
        default=None,
        description="Anthropic API key"
    )
    anthropic_model: str = Field(
        default="claude-3-5-sonnet-20241022",
        description="Default Anthropic model"
    )
    
    # Local Model
    local_model_endpoint: str = Field(
        default="http://localhost:8000/v1",
        description="Local model server endpoint"
    )
    local_model_name: str = Field(
        default="mistral-7b-instruct",
        description="Local model name"
    )
    
    # ==========================================================================
    # Database Configuration
    # ==========================================================================
    postgres_host: str = Field(default="localhost", description="PostgreSQL host")
    postgres_port: int = Field(default=5432, description="PostgreSQL port")
    postgres_db: str = Field(default="agentic", description="PostgreSQL database name")
    postgres_user: str = Field(default="agentic", description="PostgreSQL user")
    postgres_password: SecretStr = Field(
        default=SecretStr("changeme"),
        description="PostgreSQL password"
    )
    
    redis_host: str = Field(default="localhost", description="Redis host")
    redis_port: int = Field(default=6379, description="Redis port")
    redis_password: SecretStr | None = Field(default=None, description="Redis password")
    redis_db: int = Field(default=0, description="Redis database number")
    
    # ==========================================================================
    # Vector Database (RAG)
    # ==========================================================================
    pinecone_api_key: SecretStr | None = Field(
        default=None,
        description="Pinecone API key"
    )
    pinecone_environment: str = Field(
        default="us-east-1",
        description="Pinecone environment"
    )
    pinecone_index_name: str = Field(
        default="agentic-knowledge",
        description="Pinecone index name"
    )
    
    # ==========================================================================
    # Security Settings
    # ==========================================================================
    sandbox_enabled: bool = Field(
        default=True,
        description="Enable sandboxed code execution"
    )
    sandbox_timeout_seconds: int = Field(
        default=30,
        description="Sandbox execution timeout"
    )
    sandbox_memory_limit_mb: int = Field(
        default=512,
        description="Sandbox memory limit in MB"
    )
    
    allowed_file_paths: list[str] = Field(
        default_factory=lambda: ["/tmp/agentic"],
        description="Allowed file system paths for agent access"
    )
    
    hitl_required_actions: list[str] = Field(
        default_factory=lambda: [
            "purchase_order",
            "delete_database",
            "send_email",
            "deploy_production",
            "modify_permissions",
        ],
        description="Actions requiring human-in-the-loop approval"
    )
    
    # ==========================================================================
    # Observability
    # ==========================================================================
    otlp_endpoint: str | None = Field(
        default=None,
        description="OpenTelemetry collector endpoint"
    )
    otlp_service_name: str = Field(
        default="agentic-system",
        description="Service name for tracing"
    )
    
    # ==========================================================================
    # Rate Limiting & Cost Control
    # ==========================================================================
    max_tokens_per_minute: int = Field(
        default=100000,
        description="Maximum tokens per minute across all models"
    )
    max_cost_per_day_usd: float = Field(
        default=100.0,
        description="Maximum daily cost in USD"
    )
    
    # ==========================================================================
    # Feature Flags
    # ==========================================================================
    enable_browser_automation: bool = Field(
        default=True,
        description="Enable browser automation tools"
    )
    enable_desktop_automation: bool = Field(
        default=False,
        description="Enable desktop automation (requires VNC)"
    )
    enable_hardware_integration: bool = Field(
        default=False,
        description="Enable hardware/sensor integration"
    )
    enable_prompt_injection_defense: bool = Field(
        default=True,
        description="Enable prompt injection detection"
    )
    
    # ==========================================================================
    # Validators
    # ==========================================================================
    @field_validator("allowed_file_paths", mode="before")
    @classmethod
    def parse_file_paths(cls, v: Any) -> list[str]:
        """Parse comma-separated file paths from env var."""
        if isinstance(v, str):
            return [p.strip() for p in v.split(",") if p.strip()]
        return v
    
    @field_validator("hitl_required_actions", mode="before")
    @classmethod
    def parse_hitl_actions(cls, v: Any) -> list[str]:
        """Parse comma-separated HITL actions from env var."""
        if isinstance(v, str):
            return [a.strip() for a in v.split(",") if a.strip()]
        return v
    
    @model_validator(mode="after")
    def validate_api_keys(self) -> "Settings":
        """Ensure at least one model provider has valid credentials."""
        if self.environment == Environment.PRODUCTION:
            has_openai = self.openai_api_key is not None
            has_anthropic = self.anthropic_api_key is not None
            has_local = self.local_model_endpoint is not None
            
            if not any([has_openai, has_anthropic, has_local]):
                raise ValueError(
                    "Production environment requires at least one model provider configured"
                )
        return self
    
    # ==========================================================================
    # Computed Properties
    # ==========================================================================
    @property
    def postgres_dsn(self) -> str:
        """Build PostgreSQL connection string."""
        password = self.postgres_password.get_secret_value()
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )
    
    @property
    def redis_url(self) -> str:
        """Build Redis connection URL."""
        if self.redis_password:
            password = self.redis_password.get_secret_value()
            return f"redis://:{password}@{self.redis_host}:{self.redis_port}/{self.redis_db}"
        return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"
    
    @property
    def is_production(self) -> bool:
        """Check if running in production."""
        return self.environment == Environment.PRODUCTION
    
    @property
    def workspace_path(self) -> Path:
        """Get the workspace path for file operations."""
        return Path(self.allowed_file_paths[0]) if self.allowed_file_paths else Path("/tmp/agentic")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Get cached application settings.
    
    Returns:
        Settings: Application settings instance (cached).
    """
    return Settings()


# Export for convenience
settings = get_settings()
