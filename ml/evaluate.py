"""Model evaluation utilities for TruthLens AI."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_classifier(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Compute comprehensive binary classification evaluation metrics.

    Labels:
        0 = FAKE NEWS
        1 = REAL NEWS
    """
    accuracy = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    recall = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    # Per-class metrics
    precision_real = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    recall_real = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1_real = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))

    precision_fake = float(precision_score(y_true, y_pred, pos_label=0, zero_division=0))
    recall_fake = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))
    f1_fake = float(f1_score(y_true, y_pred, pos_label=0, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    report_text = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["FAKE NEWS", "REAL NEWS"],
        digits=4,
        zero_division=0,
    )

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "per_class": {
            "FAKE": {
                "precision": round(precision_fake, 4),
                "recall": round(recall_fake, 4),
                "f1_score": round(f1_fake, 4),
            },
            "REAL": {
                "precision": round(precision_real, 4),
                "recall": round(recall_real, 4),
                "f1_score": round(f1_real, 4),
            },
        },
        "confusion_matrix": {
            "labels": ["FAKE NEWS", "REAL NEWS"],
            "matrix": [[tn, fp], [fn, tp]],
            "true_fake": tn,
            "false_real": fp,
            "false_fake": fn,
            "true_real": tp,
        },
        "classification_report": report_text,
    }
