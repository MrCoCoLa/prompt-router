"""Configuration management combining config.yaml, .env, and environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class ServerConfig(BaseModel):
    """HTTP server binding settings."""

    host: str = "127.0.0.1"
    port: int = 8080
    log_level: str = "info"


class LocalBackendConfig(BaseModel):
    """Local Ollama OpenAI-compatible backend settings."""

    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen2.5-coder:7b"
    api_key: str = "ollama"
    timeout_seconds: float = 20.0


class CloudBackendConfig(BaseModel):
    """Cloud OpenAI-compatible backend settings."""

    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o"
    api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    timeout_seconds: float = 90.0
    estimated_cost_per_1m_input_tokens: float = 2.50
    estimated_cost_per_1m_output_tokens: float = 10.00


class RoutingConfig(BaseModel):
    """Prompt analysis thresholds and routing rules."""

    auto_model_names: list[str] = Field(
        default_factory=lambda: ["auto", "prompt-router/auto", "router-auto"]
    )
    route_unknown_models_as_auto: bool = True
    max_local_tokens: int = 3000
    max_code_lines: int = 60
    max_code_chars: int = 2500
    fallback_to_cloud: bool = True
    complex_keywords: list[str] = Field(
        default_factory=lambda: [
            "архитектур",
            "рефакторинг",
            "найди баг",
            "найти баг",
            "поиск бага",
            "исправь баг",
            "отладка",
            "спроектир",
            "проектирован",
            "оптимизир",
            "оптимизац",
            "безопасност",
            "уязвимост",
            "аудит кода",
            "ревью кода",
            "миграц",
            "многопоточ",
            "асинхрон",
            "architecture",
            "architectural",
            "refactor",
            "find bug",
            "find the bug",
            "root cause",
            "debug",
            "system design",
            "security audit",
            "vulnerability",
            "race condition",
            "deadlock",
            "memory leak",
            "code review",
        ]
    )


class AppSettings(BaseModel):
    """Merged runtime configuration for prompt-router."""

    server: ServerConfig = Field(default_factory=ServerConfig)
    local: LocalBackendConfig = Field(default_factory=LocalBackendConfig)
    cloud: CloudBackendConfig = Field(default_factory=CloudBackendConfig)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)


class EnvSettings(BaseSettings):
    """Environment & .env overrides loaded via pydantic-settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    prompt_router_config: str = "config.yaml"
    prompt_router_host: str | None = None
    prompt_router_port: int | None = None

    cloud_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    cloud_base_url: str | None = None
    cloud_model: str | None = None

    local_base_url: str | None = None
    local_model: str | None = None


def _normalize_url(url: str) -> str:
    return url.strip().rstrip("/")


def load_settings(
    config_path: str | Path | None = None,
    env_file: str | Path | None = ".env",
) -> AppSettings:
    """Load YAML configuration and overlay environment/.env overrides."""
    env_kwargs: dict[str, Any] = {}
    if env_file is None:
        env_kwargs["_env_file"] = None
    else:
        env_path = Path(env_file)
        if env_path.exists():
            env_kwargs["_env_file"] = str(env_path)
        else:
            env_kwargs["_env_file"] = None

    env = EnvSettings(**env_kwargs)

    resolved_cfg = Path(config_path) if config_path is not None else Path(env.prompt_router_config)
    raw_yaml: dict[str, Any] = {}
    if resolved_cfg.exists():
        loaded = yaml.safe_load(resolved_cfg.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw_yaml = loaded

    settings = AppSettings.model_validate(raw_yaml)

    # Apply environment overrides (highest precedence).
    if env.prompt_router_host:
        settings.server.host = env.prompt_router_host
    if env.prompt_router_port is not None:
        settings.server.port = env.prompt_router_port

    if env.local_base_url:
        settings.local.base_url = env.local_base_url
    if env.local_model:
        settings.local.model = env.local_model

    if env.cloud_base_url:
        settings.cloud.base_url = env.cloud_base_url
    if env.cloud_model:
        settings.cloud.model = env.cloud_model

    effective_cloud_key = env.cloud_api_key or env.openai_api_key
    if effective_cloud_key and effective_cloud_key.get_secret_value().strip():
        settings.cloud.api_key = effective_cloud_key

    settings.local.base_url = _normalize_url(settings.local.base_url)
    settings.cloud.base_url = _normalize_url(settings.cloud.base_url)
    return settings
