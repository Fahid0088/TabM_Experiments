from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def average_ensemble_probabilities(probabilities: np.ndarray) -> np.ndarray:
    return probabilities.mean(axis=1)


def compute_classification_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, Any]:
    averaged_probabilities = average_ensemble_probabilities(probabilities)

    # Replace NaN/Inf with uniform distribution to avoid downstream crashes
    if not np.all(np.isfinite(averaged_probabilities)):
        n_classes = averaged_probabilities.shape[1]
        nan_mask = ~np.isfinite(averaged_probabilities).all(axis=1)
        averaged_probabilities[nan_mask] = 1.0 / n_classes

    y_pred = averaged_probabilities.argmax(axis=1)
    n_classes = averaged_probabilities.shape[1]

    if n_classes == 2:
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        try:
            roc_auc = roc_auc_score(y_true, averaged_probabilities[:, 1])
        except ValueError:
            roc_auc = 0.0
    else:
        precision = precision_score(
            y_true, y_pred, average="macro", zero_division=0
        )
        recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
        f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        try:
            roc_auc = roc_auc_score(
                y_true,
                averaged_probabilities,
                multi_class="ovr",
                average="macro",
            )
        except ValueError:
            roc_auc = 0.0

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "y_pred": y_pred,
        "avg_probabilities": averaged_probabilities,
    }
