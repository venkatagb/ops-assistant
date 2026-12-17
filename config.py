from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.yaml"


class ModelConfig(BaseModel):
    name: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_tokens: int = 512


class RouterConfig(BaseModel):
    temperature: float = 0.0


class KnowledgeBaseConfig(BaseModel):
    top_k: int = 3
    min_term_length: int = 3


class TicketConfig(BaseModel):
    start_number: int = 2001
    min_title_length: int = 4
    min_description_length: int = 8
    default_priority: Literal["Low", "Medium", "High"] = "Medium"
    duplicate_statuses: list[str] = Field(default_factory=lambda: ["Open", "In Progress"])


class StorageConfig(BaseModel):
    knowledge_base_path: str = "data/knowledge_base.json"
    tickets_path: str = "data/tickets.json"
    employees_path: str = "data/employees.csv"


class AppUiConfig(BaseModel):
    max_log_entries: int = 6


class AppConfig(BaseModel):
    model: ModelConfig = Field(default_factory=ModelConfig)
    router: RouterConfig = Field(default_factory=RouterConfig)
    knowledge_base: KnowledgeBaseConfig = Field(default_factory=KnowledgeBaseConfig)
    tickets: TicketConfig = Field(default_factory=TicketConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    app: AppUiConfig = Field(default_factory=AppUiConfig)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override values onto base defaults."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load config.yaml and fill any missing values from low/default settings."""
    config_path = Path(path) if path is not None else CONFIG_PATH
    defaults = AppConfig().model_dump()

    raw: dict[str, Any] = {}
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Config file must contain a YAML mapping: {config_path}")
        raw = loaded

    return AppConfig.model_validate(_deep_merge(defaults, raw))


def resolve_path(path: str | Path) -> Path:
    """Resolve a configured path relative to the project directory."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else BASE_DIR / candidate
