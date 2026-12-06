"""Evaluation metrics. The positive class is always ILLICIT (label 1).

* illicit precision / recall / F1 at a threshold chosen on VALIDATION data
* PR-AUC (average precision) and ROC-AUC: threshold-free ranking quality
* alert volume at fixed recall: how many transactions analysts must review to
  catch a given share of the illicit ones - the operational cost of a model
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def at_threshold(y: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    """Confusion counts and illicit-class precision/recall/F1 for `prob >= threshold`."""
    pred = prob >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": float(threshold), "precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "alerts": tp + fp}


def ranking(y: np.ndarray, prob: np.ndarray) -> dict:
    """Threshold-free metrics."""
    return {"pr_auc": float(average_precision_score(y, prob)), "roc_auc": float(roc_auc_score(y, prob))}


def best_f1_threshold(y: np.ndarray, prob: np.ndarray) -> float:
    """Threshold that maximises illicit F1. Call it on VALIDATION data only."""
    precision, recall, thresholds = precision_recall_curve(y, prob)
    p, r = precision[:-1], recall[:-1]  # the last PR point has no threshold
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return float(thresholds[int(np.argmax(f1))])


def alerts_at_recall(y: np.ndarray, prob: np.ndarray, recall: float, prob_unlabeled=None) -> dict:
    """Smallest alert list that catches at least `recall` of the illicit transactions.

    Sort transactions by score; walk down the list until `recall` of the illicit
    ones are covered. The score where we stop is the threshold. We report the
    alerts among labelled transactions and, if `prob_unlabeled` is given, among
    ALL transactions of the period (unknown-label ones are scored too in reality,
    so they also generate alerts an analyst must review).
    """
    pos = np.sort(prob[y == 1])[::-1]
    if pos.size == 0:
        raise ValueError("no illicit transactions")
    k = max(1, int(np.ceil(recall * pos.size - 1e-9)))  # -1e-9: 0.7*10 is 7.000000000000001 in floating point
    thr = pos[k - 1]
    res = at_threshold(y, prob, thr)
    out = {
        "target_recall": recall,
        "threshold": float(thr),
        "recall": res["recall"],
        "precision": res["precision"],
        "alerts_labeled": res["alerts"],
    }
    if prob_unlabeled is not None:
        out["alerts_unlabeled"] = int(np.sum(prob_unlabeled >= thr))
        out["alerts_all"] = out["alerts_labeled"] + out["alerts_unlabeled"]
    return out


def per_step(y: np.ndarray, prob: np.ndarray, time: np.ndarray, threshold: float) -> pd.DataFrame:
    """Illicit precision/recall/F1 for every time step (drift analysis)."""
    rows = []
    for t in np.unique(time):
        m = time == t
        r = at_threshold(y[m], prob[m], threshold)
        rows.append({"time_step": int(t), "n_illicit": int((y[m] == 1).sum()), "n_licit": int((y[m] == 0).sum()),
                     "precision": r["precision"], "recall": r["recall"], "f1": r["f1"]})
    return pd.DataFrame(rows)


def full_report(y: np.ndarray, prob: np.ndarray, threshold: float, prob_unlabeled=None, recalls=(0.8,)) -> dict:
    """Everything we report for one model on one test set."""
    out = at_threshold(y, prob, threshold)
    out.update(ranking(y, prob))
    out["alerts_at_recall"] = {str(r): alerts_at_recall(y, prob, r, prob_unlabeled) for r in recalls}
    return out
