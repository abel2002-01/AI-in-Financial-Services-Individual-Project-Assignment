"""Small hand-checked examples for the metrics (no data needed)."""
import numpy as np

from amlgnn.metrics import alerts_at_recall, at_threshold, best_f1_threshold


def test_at_threshold_counts():
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([0.9, 0.4, 0.8, 0.1, 0.2])
    r = at_threshold(y, p, 0.5)
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (1, 1, 1, 2)
    assert r["precision"] == 0.5 and r["recall"] == 0.5 and r["f1"] == 0.5
    assert r["alerts"] == 2


def test_alerts_at_recall_walks_down_the_ranking():
    # ranked: illicit, licit, illicit, licit, licit, illicit
    y = np.array([1, 0, 1, 0, 0, 1])
    p = np.array([0.95, 0.9, 0.8, 0.5, 0.3, 0.2])
    # catching >= 60% of 3 illicit = 2 of them -> stop at score 0.8 -> 3 alerts
    r = alerts_at_recall(y, p, 0.6, prob_unlabeled=np.array([0.85, 0.1]))
    assert r["threshold"] == 0.8
    assert r["alerts_labeled"] == 3
    assert r["alerts_unlabeled"] == 1 and r["alerts_all"] == 4
    assert abs(r["recall"] - 2 / 3) < 1e-12
    # 100% recall means reviewing everything down to the lowest-scored illicit transaction
    assert alerts_at_recall(y, p, 1.0)["alerts_labeled"] == 6


def test_alerts_at_recall_float_edge_case():
    # 0.7 * 10 = 7.000000000000001 in floating point; we must still stop at the 7th illicit tx
    y = np.ones(10, dtype=int)
    p = np.linspace(1.0, 0.1, 10)
    assert alerts_at_recall(y, p, 0.7)["alerts_labeled"] == 7


def test_best_threshold_on_separable_scores():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8])
    thr = best_f1_threshold(y, p)
    assert 0.3 < thr <= 0.7
    assert at_threshold(y, p, thr)["f1"] == 1.0
