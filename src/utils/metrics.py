from typing import Dict

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score


def compute_auc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute ROC-AUC score."""
    return float(roc_auc_score(y_true, y_pred))


def compute_logloss(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-7) -> float:
    """Compute binary log-loss with probability clipping."""
    clipped = np.clip(y_pred, eps, 1.0 - eps)
    return float(log_loss(y_true, clipped))


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Return both AUC and LogLoss for CTR validation."""
    return {
        "auc": compute_auc(y_true, y_pred),
        "logloss": compute_logloss(y_true, y_pred),
    }
