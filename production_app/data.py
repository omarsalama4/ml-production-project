"""Load the Breast Cancer Wisconsin dataset and split it into train and test sets."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from production_app.logging_config import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class Dataset:
    features: pd.DataFrame
    labels: pd.Series
    feature_names: list[str]
    class_names: list[str]


@dataclass(frozen=True)
class DataSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def load_dataset() -> Dataset:
    """Load the dataset as a DataFrame of features and a Series of labels."""
    raw = load_breast_cancer(as_frame=True)
    dataset = Dataset(
        features=raw.data,
        labels=raw.target,
        feature_names=[str(name) for name in raw.feature_names],
        class_names=[str(name) for name in raw.target_names],
    )
    logger.info(
        "Loaded dataset: %d rows, %d features, classes %s",
        dataset.features.shape[0],
        dataset.features.shape[1],
        dataset.class_names,
    )
    return dataset


def describe_dataset(dataset: Dataset) -> dict[str, object]:
    """Summarise what the notebook inspected: size, missing values and class balance."""
    counts = dataset.labels.value_counts().sort_index()
    summary = {
        "rows": int(dataset.features.shape[0]),
        "features": int(dataset.features.shape[1]),
        "missing_values": int(dataset.features.isna().sum().sum()),
        "class_counts": {dataset.class_names[i]: int(n) for i, n in counts.items()},
    }
    logger.info("Dataset summary: %s", summary)
    return summary


def split_dataset(dataset: Dataset, test_size: float, random_seed: int) -> DataSplit:
    """Stratified split, so both sets keep the same share of each class."""
    X_train, X_test, y_train, y_test = train_test_split(
        dataset.features,
        dataset.labels,
        test_size=test_size,
        random_state=random_seed,
        stratify=dataset.labels,
    )
    logger.info("Split data: %d train rows, %d test rows", len(X_train), len(X_test))
    return DataSplit(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)
