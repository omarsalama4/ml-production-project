"""Orchestrate training and prediction by calling the other modules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from production_app.config import Settings, load_settings
from production_app.data import describe_dataset, load_dataset, split_dataset
from production_app.evaluation import EvaluationResult, evaluate_pipeline
from production_app.logging_config import get_logger, setup_logging
from production_app.model_service import load_pipeline, predict, save_pipeline
from production_app.training import train_pipeline

logger = get_logger(__name__)


def init_app() -> Settings:
    """Load the settings and configure logging. Call this once at start-up."""
    settings = load_settings()
    setup_logging(settings.log_level)
    logger.info("App started: env=%s, model=%s", settings.app_env, settings.model_name)
    return settings


def run_training(settings: Settings) -> EvaluationResult:
    """Load, inspect, split, train, evaluate, then save the fitted Pipeline."""
    dataset = load_dataset()
    describe_dataset(dataset)
    split = split_dataset(dataset, settings.test_size, settings.random_seed)
    pipeline = train_pipeline(
        split.X_train, split.y_train, settings.model_name, settings.random_seed
    )
    result = evaluate_pipeline(pipeline, split.X_test, split.y_test, dataset.class_names)
    save_pipeline(
        pipeline,
        settings.model_path,
        metadata={
            "feature_names": dataset.feature_names,
            "class_names": dataset.class_names,
            "model_name": settings.model_name,
            "metrics": {
                "accuracy": result.accuracy,
                "precision": result.precision,
                "recall": result.recall,
                "f1": result.f1,
            },
        },
    )
    return result


def run_prediction(settings: Settings, input_path: Path) -> list[dict[str, Any]]:
    """Load the saved Pipeline and predict for each row of a CSV file, without retraining."""
    artifact = load_pipeline(settings.model_path)
    if not input_path.exists():
        logger.error("Input file not found: %s", input_path)
        raise FileNotFoundError(f"Input file not found: {input_path}")
    records = pd.read_csv(input_path)
    logger.info("Read %d row(s) from %s", len(records), input_path)
    return predict(artifact, records)
