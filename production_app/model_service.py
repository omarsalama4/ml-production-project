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


class ModelLoadError(RuntimeError):
    """The saved file exists but is not a usable pipeline artifact."""


REQUIRED_ARTIFACT_KEYS = ("pipeline", "feature_names", "class_names", "model_name")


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
    # joblib uses pickle: only load artifacts this project created (trusted files).
    try:
        artifact = joblib.load(path)
    except Exception as exc:  # a truncated or foreign file can fail in many ways
        logger.error("Could not read the saved model at %s: %s", path, exc)
        raise ModelLoadError(f"Could not read the saved model at {path}") from exc
    if not isinstance(artifact, dict) or any(k not in artifact for k in REQUIRED_ARTIFACT_KEYS):
        logger.error("The file at %s is not a pipeline artifact saved by this project", path)
        raise ModelLoadError(f"The file at {path} is not a pipeline artifact saved by this project")
    logger.info("Loaded pipeline from %s", path)
    return artifact


def check_feature_names(artifact: dict[str, Any], expected: list[str]) -> None:
    """Make sure the saved pipeline was trained on the features a caller will send."""
    if list(artifact["feature_names"]) != list(expected):
        raise ModelLoadError("The saved model expects different features than the API schema")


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
            "class_index": int(label),
            "prediction": class_names[int(label)],
            "probability": round(float(probs[int(label)]), 4),
        }
        for label, probs in zip(labels, probabilities, strict=True)
    ]
    logger.info("Predicted %d row(s): %s", len(results), [r["prediction"] for r in results])
    return results


def predict_one(artifact: dict[str, Any], record: dict[str, float]) -> dict[str, Any]:
    """Predict for a single observation given as {feature name: value}. Used by the API."""
    result = predict(artifact, pd.DataFrame([record]))[0]
    return {**result, "model_name": artifact["model_name"]}
