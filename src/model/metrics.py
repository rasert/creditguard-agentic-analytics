from typing import Literal

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def classify_risk_level(score: float) -> Literal["low", "medium", "high"]:
    if not 0.0 <= score <= 1.0:
        raise ValueError(f"Score fora de [0, 1]: {score}")

    if score < 0.35:
        return "low"
    if 0.35 <= score <= 0.65:
        return "medium"

    return "high"


def compute_ks_statistic(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    return float(np.max(tpr - fpr))


def find_best_f1_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> tuple[float, float]:
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    f1_scores = 2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-12)
    idx = int(np.argmax(f1_scores))
    return float(thresholds[idx]), float(f1_scores[idx])


def evaluate_predictions(y_true: np.ndarray, y_proba: np.ndarray) -> dict[str, float]:
    best_threshold, best_f1 = find_best_f1_threshold(y_true, y_proba)

    return {
        "auc_roc": float(roc_auc_score(y_true, y_proba)),
        "auc_pr": float(average_precision_score(y_true, y_proba)),
        "ks_statistic": compute_ks_statistic(y_true, y_proba),
        "best_threshold": best_threshold,
        "best_f1": best_f1,
    }
