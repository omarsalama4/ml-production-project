"""Classification metrics for a fitted Pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from production_app.logging_config import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class EvaluationResult:
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: list[list[int]]
    report: str


def evaluate_pipeline(
    pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, class_names: list[str]
) -> EvaluationResult:
    """Score the Pipeline on the test set. Precision, recall and F1 are macro averages."""
    y_pred = pipeline.predict(X_test)
    result = EvaluationResult(
        accuracy=float(accuracy_score(y_test, y_pred)),
        precision=float(precision_score(y_test, y_pred, average="macro")),
        recall=float(recall_score(y_test, y_pred, average="macro")),
        f1=float(f1_score(y_test, y_pred, average="macro")),
        confusion_matrix=confusion_matrix(y_test, y_pred).tolist(),
        report=classification_report(y_test, y_pred, target_names=class_names),
    )
    logger.info(
        "Evaluation: accuracy=%.4f precision=%.4f recall=%.4f f1=%.4f",
        result.accuracy,
        result.precision,
        result.recall,
        result.f1,
    )
    logger.info("Confusion matrix (rows: true %s): %s", class_names, result.confusion_matrix)
    return result
