"""Classification metrics and the decision threshold."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)


def best_f1_threshold(y, p):
    """Threshold with the highest F1 on a 0.01 grid. Only ever called on validation data."""
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    scores = [f1_score(y, p >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def scores(y, p, threshold):
    pred = p >= threshold
    return {
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(p)) > 1 else 0.5,
        "pr_auc": float(average_precision_score(y, p)),
        "accuracy": float(accuracy_score(y, pred)),
        "threshold": float(threshold),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, np.clip(p, 0, 1))),
        "flagged": float(pred.mean()),
    }
