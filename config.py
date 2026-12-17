from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError

from logger import get_logger

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.yaml"
logger = get_logger("config")


# Friendly error raised for unreadable, malformed, or invalid config files.
class ConfigError(RuntimeError):
    """Raised when config.yaml is unreadable, malformed, or invalid."""


# LLM model settings, token limits, and per-million-token pricing.
class ModelConfig(BaseModel):
    name: str = "gpt-4o-mini"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, gt=0)
    input_cost_per_million: float = Field(default=0.15, ge=0.0)
    output_cost_per_million: float = Field(default=0.60, ge=0.0)


# Router-specific LLM settings (kept deterministic by default).
class RouterConfig(BaseModel):
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


# Knowledge-base search tuning such as result count and shortest search term.
class KnowledgeBaseConfig(BaseModel):
    top_k: int = Field(default=3, ge=1)
    min_term_length: int = Field(default=3, ge=1)


# Ticket validation, numbering, and duplicate-status settings.
class TicketConfig(BaseModel):
    start_number: int = Field(default=2001, ge=1)
    min_title_length: int = Field(default=4, ge=1)
    min_description_length: int = Field(default=8, ge=1)
    default_priority: Literal["Low", "Medium", "High"] = "Medium"
    duplicate_statuses: list[str] = Field(default_factory=lambda: ["Open", "In Progress"])


# Paths (relative to the project) for knowledge-base, ticket, and employee data.
class StorageConfig(BaseModel):
    knowledge_base_path: str = "data/knowledge_base.json"
    tickets_path: str = "data/tickets.json"
    employees_path: str = "data/employees.csv"


# Streamlit display settings such as how many sidebar logs are visible.
class AppUiConfig(BaseModel):
    max_log_entries: int = Field(default=6, ge=1)


# Root config object combining every config section.
class AppConfig(BaseModel):
    model: ModelConfig = Field(default_factory=ModelConfig)
    router: RouterConfig = Field(default_factory=RouterConfig)
    knowledge_base: KnowledgeBaseConfig = Field(default_factory=KnowledgeBaseConfig)
    tickets: TicketConfig = Field(default_factory=TicketConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    app: AppUiConfig = Field(default_factory=AppUiConfig)


# Merge user YAML values over built-in defaults without dropping missing keys.
def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override values onto base defaults."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


# Read config.yaml, apply defaults, validate values, and return an AppConfig.
def load_config(path: str | Path | None = None) -> AppConfig:
    """Load config.yaml and fill any missing values from low/default settings."""
    config_path = Path(path) if path is not None else CONFIG_PATH
    defaults = AppConfig().model_dump()
    logger.debug("Loading configuration from %s", config_path)

    raw: dict[str, Any] = {}
    if config_path.exists():
        try:
            with config_path.open("r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f) or {}
        except yaml.YAMLError as exc:
            logger.error("Invalid YAML in config file '%s': %s", config_path, exc)
            logger.debug("YAML parse failure details", exc_info=True)
            raise ConfigError(f"Invalid YAML in config file '{config_path}': {exc}") from exc
        except OSError as exc:
            logger.error("Could not read config file '%s': %s", config_path, exc)
            logger.debug("Config read failure details", exc_info=True)
            raise ConfigError(f"Could not read config file '{config_path}': {exc}") from exc

        if not isinstance(loaded, dict):
            logger.error("Config file '%s' is not a YAML mapping", config_path)
            raise ConfigError(
                f"Config file '{config_path}' must contain a YAML mapping at the top level."
            )
        raw = loaded
    else:
        logger.info("Config file not found at '%s'; using defaults", config_path)

    try:
        config = AppConfig.model_validate(_deep_merge(defaults, raw))
    except ValidationError as exc:
        logger.error("Invalid config values in '%s': %s", config_path, exc)
        logger.debug("Config validation failure details", exc_info=True)
        raise ConfigError(f"Invalid config values in '{config_path}': {exc}") from exc

    logger.info("Configuration loaded from '%s'", config_path)
    logger.debug("Resolved configuration: %s", config.model_dump())
    return config


# Turn a configured relative path into a full path based at the project folder.
def resolve_path(path: str | Path) -> Path:
    """Resolve a configured path relative to the project directory."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else BASE_DIR / candidate
