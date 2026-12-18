"""Application settings, read from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUPPORTED_MODELS = ("logistic_regression", "random_forest")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


class ConfigError(ValueError):
    """Raised when a setting has a value the application cannot use."""


@dataclass(frozen=True)
class Settings:
    """Runtime choices for the application. Nothing here is hardcoded in other modules."""

    model_path: Path
    log_level: str
    app_env: str
    test_size: float
    random_seed: int
    model_name: str
    api_host: str
    api_port: int


def _resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _parse_test_size(value: str) -> float:
    try:
        test_size = float(value)
    except ValueError as exc:
        raise ConfigError(f"TEST_SIZE must be a number, got {value!r}") from exc
    if not 0 < test_size < 1:
        raise ConfigError(f"TEST_SIZE must be between 0 and 1, got {test_size}")
    return test_size


def _parse_seed(value: str) -> int:
    try:
        return int(value)
    except ValueError as exc:
        raise ConfigError(f"RANDOM_SEED must be a whole number, got {value!r}") from exc


def _parse_port(value: str) -> int:
    try:
        port = int(value)
    except ValueError as exc:
        raise ConfigError(f"API_PORT must be a whole number, got {value!r}") from exc
    if not 1 <= port <= 65535:
        raise ConfigError(f"API_PORT must be between 1 and 65535, got {port}")
    return port


def load_settings() -> Settings:
    """Read the settings from the environment, using the .env file if there is one."""
    load_dotenv(PROJECT_ROOT / ".env")

    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    if log_level not in LOG_LEVELS:
        raise ConfigError(f"LOG_LEVEL must be one of {LOG_LEVELS}, got {log_level!r}")

    model_name = os.getenv("MODEL_NAME", "logistic_regression").lower()
    if model_name not in SUPPORTED_MODELS:
        raise ConfigError(f"MODEL_NAME must be one of {SUPPORTED_MODELS}, got {model_name!r}")

    return Settings(
        model_path=_resolve_path(os.getenv("MODEL_PATH", "models/breast_cancer_pipeline.joblib")),
        log_level=log_level,
        app_env=os.getenv("APP_ENV", "development"),
        test_size=_parse_test_size(os.getenv("TEST_SIZE", "0.2")),
        random_seed=_parse_seed(os.getenv("RANDOM_SEED", "42")),
        model_name=model_name,
        api_host=os.getenv("API_HOST", "127.0.0.1"),
        api_port=_parse_port(os.getenv("API_PORT", "8000")),
    )
