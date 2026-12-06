"""Shared machinery: cached data, feature sets, and the evaluation protocol.

THE PROTOCOL (identical for every model, tabular or graph):

  1. tune      hyper-parameters on FIT (1-24) -> VAL (25-34), seed 0
  2. for each seed s:
     a. fit on FIT with seed s           -> VAL probabilities
        (LightGBM: early stopping gives the number of rounds,
         GNNs:     early stopping gives the number of epochs)
     b. threshold_s = argmax_t F1(VAL, t)          <- chosen on VAL, never on TEST
     c. refit on TRAIN (1-34) with seed s, same rounds/epochs
     d. score every TEST-period transaction (35-49), apply threshold_s, report
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from sklearn.model_selection import ParameterGrid

from .. import data as D
from .. import models_gnn as G
from .. import models_tabular as T
from ..config import CFG, GNN_CLASS_WEIGHT, N_LOCAL, RECALL_LEVELS
from ..graph_features import compute_graph_features
from ..metrics import at_threshold, best_f1_threshold, full_report
from ..split import Split
from ..utils import load_json, log, save_json

LABELS = {
    "logreg_AF": "Logistic regression (AF)",
    "rf_AF": "Random forest (AF)",
    "lgbm_LF": "LightGBM (LF)",
    "lgbm_AF": "LightGBM (AF)",
    "lgbm_AFG": "LightGBM (AF+G), graph-features GBM",
    "mlp_LF": "MLP (LF), no graph",
    "gcn_LF": "GCN (LF)",
    "sage_LF": "GraphSAGE (LF)",
    "mlp_AF": "MLP (AF), no graph",
    "gcn_AF": "GCN (AF)",
    "sage_AF": "GraphSAGE (AF)",
}
SHORT = {"lgbm_AFG": "LightGBM (AF+G)", "sage_AF": "GraphSAGE (AF)", "gcn_AF": "GCN (AF)"}
HEADLINE = ["lgbm_AFG", "sage_AF", "gcn_AF"]  # fixed before seeing results: GBM vs the two GNNs

# ---------------------------------------------------------------------------
# Cached inputs
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_data() -> D.EllipticData:
    return D.load()


@lru_cache(maxsize=1)
def get_graph_features():
    d = get_data()
    return compute_graph_features(d.x[:, :N_LOCAL], d.time, d.edge_index)


FEATURE_SETS = ("LF", "AF", "AF+G")


def feature_index(which: str) -> np.ndarray:
    """Column indices into data.x for LF / AF (used by the GNNs)."""
    return {"LF": np.arange(N_LOCAL), "AF": np.arange(get_data().x.shape[1])}[which]


def feature_matrix(which: str, x: np.ndarray | None = None, g: np.ndarray | None = None):
    """(X, column names) for a feature set. `x`/`g` override data (robustness tests)."""
    d = get_data()
    x = d.x if x is None else x
    names = d.feature_names
    if which == "LF":
        return x[:, :N_LOCAL], names[:N_LOCAL]
    if which == "AF":
        return x, names
    if which == "AF+G":
        gmat, gnames = get_graph_features() if g is None else (g, get_graph_features()[1])
        return np.hstack([x, gmat]), names + gnames
    raise ValueError(which)


# ---------------------------------------------------------------------------
# Result files
# ---------------------------------------------------------------------------


def run_path(key: str):
    return CFG.metric_dir / "runs" / f"{key}.json"


def load_run(key: str) -> dict:
    return load_json(run_path(key))


def score_path(key: str, seed: int):
    return CFG.score_dir / f"{key}__s{seed}.npz"


def save_scores(key: str, seed: int, node_ids: np.ndarray, prob: np.ndarray) -> None:
    CFG.score_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(score_path(key, seed), node_ids=node_ids.astype(np.int32), prob=prob.astype(np.float32))


def load_scores(key: str, seed: int):
    z = np.load(score_path(key, seed))
    return z["node_ids"].astype(np.int64), z["prob"].astype(np.float64)


SUMMARY_KEYS = ("f1", "precision", "recall", "pr_auc", "roc_auc")


def summarize(runs: list[dict]) -> dict:
    out = {}
    for k in SUMMARY_KEYS:
        v = np.array([r["test"][k] for r in runs])
        out[f"{k}_mean"], out[f"{k}_std"] = float(v.mean()), float(v.std())
    for r in RECALL_LEVELS:
        rk = str(r)
        for field in ("alerts_labeled", "alerts_all"):
            v = np.array([run["test"]["alerts_at_recall"][rk][field] for run in runs])
            out[f"{field}@{rk}_mean"] = float(v.mean())
    out["n_seeds"] = len(runs)
    return out


def evaluate_scores(data, fin: Split, node_ids: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    """Metrics on the labelled evaluation nodes; unknown-label nodes count for alert volume."""
    lab = fin.eval_labels[node_ids]
    unl = data.y[node_ids] == D.LABEL_UNKNOWN
    y = data.y[node_ids][lab]
    return full_report(y, prob[lab], threshold, prob_unlabeled=prob[unl], recalls=RECALL_LEVELS)


# ---------------------------------------------------------------------------
# Tabular protocol
# ---------------------------------------------------------------------------


def run_tabular(key: str, kind: str, features: str, X: np.ndarray, data, sel: Split, fin: Split,
                seeds, params: dict | None = None, save_model: bool = False, write: bool = True) -> dict:
    y = data.y
    Xf, yf = X[sel.train_labels], y[sel.train_labels]
    Xv, yv = X[sel.eval_labels], y[sel.eval_labels]
    Xt, yt = X[fin.train_labels], y[fin.train_labels]
    score_nodes = np.flatnonzero(fin.eval_nodes)

    if params is None:
        log(f"[{key}] tuning {kind} on FIT->VAL")
        params = T.tune(kind, Xf, yf, Xv, yv, seed=0)
    log(f"[{key}] params: {params}")

    runs, scores = [], {}
    for s in seeds:
        val_prob, info = T.fit_select(kind, params, Xf, yf, Xv, yv, s)
        thr = best_f1_threshold(yv, val_prob)
        model = T.fit_final(kind, params, Xt, yt, s, info)
        prob = T.predict(model, X[score_nodes])
        rep = evaluate_scores(data, fin, score_nodes, prob, thr)
        val = at_threshold(yv, val_prob, thr)
        runs.append({"seed": s, "threshold": thr, **info, "val_f1": val["f1"], "test": rep})
        scores[s] = (score_nodes, prob)
        if write:
            save_scores(key, s, score_nodes, prob)
        if save_model and s == seeds[0] and kind == "lgbm":
            CFG.model_dir.mkdir(parents=True, exist_ok=True)
            model.save_model(str(CFG.model_dir / f"{key}__s{s}.txt"))
        log(f"[{key}] seed {s}: thr={thr:.3f} VAL F1={val['f1']:.3f} | TEST F1={rep['f1']:.3f} "
            f"P={rep['precision']:.3f} R={rep['recall']:.3f} PR-AUC={rep['pr_auc']:.3f}")

    result = {"key": key, "family": "tabular", "kind": kind, "features": features, "params": params,
              "runs": runs, "summary": summarize(runs)}
    if write:
        save_json(result, run_path(key))
    result["scores"] = scores  # in-memory only: {seed: (node_ids, prob)}
    return result


# ---------------------------------------------------------------------------
# GNN protocol
# ---------------------------------------------------------------------------


class GraphSet:
    """The four graphs of the protocol for one feature set (built once, reused across seeds).

    `transform` ("clip" or "rank", ablation A6) applies a robust input transform before the
    standardisation. Like the scaler, it is fitted on FIT rows for the selection graphs and on
    TRAIN rows for the final graphs, so TEST rows never influence it.
    """

    def __init__(self, data, sel: Split, fin: Split, feat_idx: np.ndarray, transform: str = "none"):
        if transform == "none":
            x_sel = x_fin = None
            idx = feat_idx
            raw_sel = raw_fin = data.x[:, feat_idx]
        else:
            x_sel = G.input_transform(data.x[:, feat_idx], sel.train_nodes, transform)
            x_fin = G.input_transform(data.x[:, feat_idx], fin.train_nodes, transform)
            idx = np.arange(feat_idx.size)
            raw_sel, raw_fin = x_sel, x_fin
        self.sel_scaler = G.fit_scaler(raw_sel, sel.train_nodes)
        self.fin_scaler = G.fit_scaler(raw_fin, fin.train_nodes)
        self.fit = G.make_graph(data, sel.train_nodes, sel.train_labels, idx, self.sel_scaler, x=x_sel)
        self.val = G.make_graph(data, sel.eval_nodes, sel.eval_labels, idx, self.sel_scaler, x=x_sel)
        self.train = G.make_graph(data, fin.train_nodes, fin.train_labels, idx, self.fin_scaler, x=x_fin)
        self.test = G.make_graph(data, fin.eval_nodes, fin.eval_labels, idx, self.fin_scaler, x=x_fin)


def tune_gnn(arch: str, gs: GraphSet, class_weight=GNN_CLASS_WEIGHT) -> tuple[dict, list]:
    trials = []
    for hp in ParameterGrid(CFG.gnn_grid):
        _, info = G.train(arch, hp, gs.fit, gs.val, seed=0, class_weight=class_weight)
        trials.append({"hp": hp, "val_pr_auc": info["val_pr_auc"], "best_epoch": info["best_epoch"]})
        log(f"  {arch} {hp}: VAL PR-AUC={info['val_pr_auc']:.4f} at epoch {info['best_epoch']}")
    best = max(trials, key=lambda t: t["val_pr_auc"])
    return best["hp"], trials


def gnn_model_path(key: str, seed: int, stage: str):
    return CFG.model_dir / f"{key}__s{seed}__{stage}.pt"


def run_gnn(key: str, arch: str, features: str, data, sel: Split, fin: Split, gs: GraphSet, seeds, hp: dict,
            class_weight=GNN_CLASS_WEIGHT, save_models: bool = True, write: bool = True,
            train_kw: dict | None = None) -> dict:
    """`train_kw` (max_epochs / patience) overrides the training budget (ablation A6)."""
    train_kw = train_kw or {}
    yv_all = gs.val.y.numpy()
    val_lab = gs.val.label_mask.numpy()
    runs, scores = [], {}
    for s in seeds:
        m_sel, info = G.train(arch, hp, gs.fit, gs.val, seed=s, class_weight=class_weight, **train_kw)
        val_prob = G.predict(m_sel, gs.val)[val_lab]
        yv = yv_all[val_lab]
        thr = best_f1_threshold(yv, val_prob)
        m_fin, _ = G.train(arch, hp, gs.train, seed=s, class_weight=class_weight, fixed_epochs=info["best_epoch"])
        prob = G.predict(m_fin, gs.test)
        rep = evaluate_scores(data, fin, gs.test.node_ids, prob, thr)
        val = at_threshold(yv, val_prob, thr)
        runs.append({"seed": s, "threshold": thr, "best_epoch": info["best_epoch"], "val_pr_auc": info["val_pr_auc"],
                     "val_f1": val["f1"], "history": info["history"], "test": rep})
        scores[s] = (gs.test.node_ids, prob)
        if write:
            save_scores(key, s, gs.test.node_ids, prob)
        if save_models:
            CFG.model_dir.mkdir(parents=True, exist_ok=True)
            torch.save(m_sel.state_dict(), gnn_model_path(key, s, "select"))
            torch.save(m_fin.state_dict(), gnn_model_path(key, s, "final"))
        log(f"[{key}] seed {s}: epochs={info['best_epoch']} thr={thr:.3f} VAL F1={val['f1']:.3f} | "
            f"TEST F1={rep['f1']:.3f} P={rep['precision']:.3f} R={rep['recall']:.3f} PR-AUC={rep['pr_auc']:.3f}")

    result = {"key": key, "family": "gnn", "kind": arch, "features": features, "params": hp,
              "class_weight": class_weight, "runs": runs, "summary": summarize(runs)}
    if write:
        save_json(result, run_path(key))
    result["scores"] = scores  # in-memory only: {seed: (node_ids, prob)}
    return result


def load_gnn(key: str, seed: int = 0, stage: str = "final"):
    """Rebuild a trained GNN from its saved weights + run file."""
    run = load_run(key)
    arch, hp = run["kind"], run["params"]
    in_dim = feature_index(run["features"]).size
    model = G.build_model(arch, in_dim, hp)
    model.load_state_dict(torch.load(gnn_model_path(key, seed, stage)))
    model.eval()
    thr = next(r["threshold"] for r in run["runs"] if r["seed"] == seed)
    return model, run, thr
