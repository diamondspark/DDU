"""
Evaluation metrics for the active learning docking pipeline.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_enrichment(
    pred_scores: np.ndarray,
    true_labels: np.ndarray,
    top_fraction: float = 0.01,
) -> float:
    """Compute the Enrichment Factor at a given fraction of the screened library.

    EF = (% actives in top X%) / (% actives overall).

    Args:
        pred_scores: Predicted probability of being active (class-1 probability).
        true_labels: Ground-truth binary labels (1 = active, 0 = inactive).
        top_fraction: Fraction of the dataset to consider, e.g. 0.01 for top 1%.

    Returns:
        Enrichment factor (float). Values > 1 indicate enrichment.
    """
    pred_scores = np.asarray(pred_scores, dtype=float)
    true_labels = np.asarray(true_labels, dtype=int)

    top_k = max(1, int(top_fraction * len(pred_scores)))
    top_k_indices = np.argsort(-pred_scores)[:top_k]

    actives_in_top_k = true_labels[top_k_indices].sum()
    pct_actives_top_k = actives_in_top_k / top_k
    pct_actives_total = true_labels.mean()

    if pct_actives_total == 0:
        return 0.0
    return float(pct_actives_top_k / pct_actives_total)


def log_metrics(
    true_labels: np.ndarray,
    predictions: np.ndarray,
    al_iteration: int,
) -> dict[str, float]:
    """Compute and log classification metrics for one AL iteration.

    Args:
        true_labels: Ground-truth binary labels.
        predictions: Predicted binary labels.
        al_iteration: Current AL iteration index (used for logging prefix).

    Returns:
        Dict with keys: f1, auc, precision, recall, tn, fp, fn, tp
        (confusion matrix values are normalised by dataset size).
    """
    true_labels = np.asarray(true_labels)
    predictions = np.asarray(predictions)

    f1 = f1_score(true_labels, predictions, zero_division=0)
    auc = roc_auc_score(true_labels, predictions)
    precision = precision_score(true_labels, predictions, zero_division=0)
    recall = recall_score(true_labels, predictions, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(true_labels, predictions).ravel()

    n = len(true_labels)
    print(
        f"AL Iteration {al_iteration}: "
        f"F1={f1:.4f}  AUC={auc:.4f}  "
        f"Precision={precision:.4f}  Recall={recall:.4f}"
    )
    return {
        "f1": f1,
        "auc": auc,
        "precision": precision,
        "recall": recall,
        "tn": tn / n,
        "fp": fp / n,
        "fn": fn / n,
        "tp": tp / n,
    }
