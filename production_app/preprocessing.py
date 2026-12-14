"""Preprocessing steps. They are fitted inside the Pipeline, on training data only."""

from __future__ import annotations

from sklearn.preprocessing import StandardScaler

# Tree models do not need scaled features.
MODELS_THAT_NEED_SCALING = {"logistic_regression"}


def build_preprocessing_steps(model_name: str) -> list[tuple[str, StandardScaler]]:
    """Return the preprocessing steps for a model, as (name, transformer) pairs.

    The transformers are returned unfitted. They learn from the data only when the whole
    Pipeline is fitted on the training set, which keeps the test set out of preprocessing.
    """
    if model_name in MODELS_THAT_NEED_SCALING:
        return [("scaler", StandardScaler())]
    return []
