"""Save the fitted Pipeline with joblib, load it later, and predict without retraining."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from production_app.logging_config import get_logger

logger = get_logger(__name__)


class ModelNotFoundError(FileNotFoundError):
    """The saved model is missing: train it first."""


class InvalidInputError(ValueError):
    """The input to predict on does not match the features the model was trained on."""


def save_pipeline(pipeline: Pipeline, path: Path, metadata: dict[str, Any]) -> Path:
    """Save the Pipeline together with the feature and class names it needs at prediction time."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, **metadata}, path)
    logger.info("Saved pipeline to %s", path)
    return path


def load_pipeline(path: Path) -> dict[str, Any]:
    """Load the saved artifact. Raises ModelNotFoundError if it has not been trained yet."""
    if not path.exists():
        logger.error("No saved model at %s", path)
        raise ModelNotFoundError(f"No saved model at {path}. Train it first: python run.py train")
    artifact = joblib.load(path)
    logger.info("Loaded pipeline from %s", path)
    return artifact


def validate_input(records: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    """Check the columns and values, and put the columns in training order."""
    missing = [name for name in feature_names if name not in records.columns]
    if missing:
        raise InvalidInputError(f"Missing {len(missing)} feature(s), for example: {missing[:3]}")
    ordered = records[feature_names]
    numeric = ordered.apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        bad = numeric.columns[numeric.isna().any()].tolist()
        raise InvalidInputError(f"Non-numeric or empty values in: {bad[:3]}")
    return numeric


def predict(artifact: dict[str, Any], records: pd.DataFrame) -> list[dict[str, Any]]:
    """Predict a class and its probability for each row, using the loaded Pipeline."""
    features = validate_input(records, artifact["feature_names"])
    pipeline: Pipeline = artifact["pipeline"]
    class_names: list[str] = artifact["class_names"]
    labels = pipeline.predict(features)
    probabilities = pipeline.predict_proba(features)
    results = [
        {
            "prediction": class_names[int(label)],
            "probability": round(float(probs[int(label)]), 4),
        }
        for label, probs in zip(labels, probabilities, strict=True)
    ]
    logger.info("Predicted %d row(s): %s", len(results), [r["prediction"] for r in results])
    return results
