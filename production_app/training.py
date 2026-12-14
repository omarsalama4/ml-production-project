"""Build the model, combine it with preprocessing, and fit it on the training data."""

from __future__ import annotations

import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from production_app.logging_config import get_logger
from production_app.preprocessing import build_preprocessing_steps

logger = get_logger(__name__)


def create_model(model_name: str, random_seed: int) -> ClassifierMixin:
    """Create an unfitted classifier by name."""
    if model_name == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=random_seed)
    if model_name == "random_forest":
        return RandomForestClassifier(n_estimators=200, random_state=random_seed)
    raise ValueError(f"Unknown model name: {model_name!r}")


def build_pipeline(model_name: str, random_seed: int) -> Pipeline:
    """Put preprocessing and the model in one Pipeline, saved and loaded as one artifact."""
    steps = [
        *build_preprocessing_steps(model_name),
        ("model", create_model(model_name, random_seed)),
    ]
    return Pipeline(steps)


def train_pipeline(
    X_train: pd.DataFrame, y_train: pd.Series, model_name: str, random_seed: int
) -> Pipeline:
    """Fit the whole Pipeline on the training data."""
    pipeline = build_pipeline(model_name, random_seed)
    logger.info("Training started: model=%s, rows=%d", model_name, len(X_train))
    pipeline.fit(X_train, y_train)
    logger.info("Training finished")
    return pipeline
