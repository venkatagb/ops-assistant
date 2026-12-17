"""Load and validate settings from config.yaml.

Each YAML section maps to a small Pydantic model. Pydantic checks the types and
allowed ranges, so mistakes in config.yaml produce a clear ConfigError instead of
strange failures later.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError

from logger import get_logger

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.yaml"
logger = get_logger("config")


class ConfigError(RuntimeError):
    """Raised when config.yaml is unreadable, malformed, or has invalid values."""


class ModelConfig(BaseModel):
    """LLM model settings, token limits, and per-million-token prices."""

    name: str = "gpt-4o-mini"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, gt=0)
    input_cost_per_million: float = Field(default=0.15, ge=0.0)
    output_cost_per_million: float = Field(default=0.60, ge=0.0)


class RouterConfig(BaseModel):
    """Router LLM settings (kept deterministic by default)."""

    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class KnowledgeBaseConfig(BaseModel):
    """Knowledge-base search settings such as result count and shortest search term."""

    top_k: int = Field(default=3, ge=1)
    min_term_length: int = Field(default=3, ge=1)


class TicketConfig(BaseModel):
    """Ticket validation, numbering, and duplicate-status settings."""

    start_number: int = Field(default=2001, ge=1)
    min_title_length: int = Field(default=4, ge=1)
    min_description_length: int = Field(default=8, ge=1)
    default_priority: Literal["Low", "Medium", "High"] = "Medium"
    duplicate_statuses: list[str] = Field(default_factory=lambda: ["Open", "In Progress"])


class StorageConfig(BaseModel):
    """Paths (relative to the project folder) for the local data files."""

    knowledge_base_path: str = "data/knowledge_base.json"
    tickets_path: str = "data/tickets.json"
    employees_path: str = "data/employees.csv"


class AppUiConfig(BaseModel):
    """Streamlit display settings such as how many sidebar logs to show."""

    max_log_entries: int = Field(default=6, ge=1)


class AppConfig(BaseModel):
    """Root config object combining every config section."""

    model: ModelConfig = Field(default_factory=ModelConfig)
    router: RouterConfig = Field(default_factory=RouterConfig)
    knowledge_base: KnowledgeBaseConfig = Field(default_factory=KnowledgeBaseConfig)
    tickets: TicketConfig = Field(default_factory=TicketConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    app: AppUiConfig = Field(default_factory=AppUiConfig)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge user YAML values over defaults.

    Example: if the YAML only sets ``model.temperature``, all other model
    settings keep their default values.
    """
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml_file(config_path: Path) -> dict[str, Any]:
    """Read config.yaml and return its contents as a dictionary."""
    if not config_path.exists():
        logger.info("Config file not found at '%s'; using defaults", config_path)
        return {}

    try:
        with config_path.open("r", encoding="utf-8") as file:
            loaded = yaml.safe_load(file) or {}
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
    return loaded


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load config.yaml, fill missing values from defaults, and validate everything."""
    config_path = Path(path) if path is not None else CONFIG_PATH
    logger.debug("Loading configuration from %s", config_path)

    defaults = AppConfig().model_dump()
    raw_config = _read_yaml_file(config_path)
    merged_config = _deep_merge(defaults, raw_config)

    try:
        config = AppConfig.model_validate(merged_config)
    except ValidationError as exc:
        logger.error("Invalid config values in '%s': %s", config_path, exc)
        logger.debug("Config validation failure details", exc_info=True)
        raise ConfigError(f"Invalid config values in '{config_path}': {exc}") from exc

    logger.info("Configuration loaded from '%s'", config_path)
    logger.debug("Resolved configuration: %s", config.model_dump())
    return config


def resolve_path(path: str | Path) -> Path:
    """Turn a relative config path into a full path based at the project folder."""
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return BASE_DIR / candidate
