"""Step 6 - responsible AI: explainability and robustness.

shap          global TreeSHAP importance + per-alert reason codes for LightGBM (AF+G)
gnnexplainer  which neighbours / features drove GraphSAGE's alert for a few cases
robustness    feature noise, edge dropping and a camouflage attack on the TEST period
segments      fairness proxy: false-alarm rates for licit transactions by graph position
              (e.g. "next to a known illicit transaction" - guilt by association)

Run a subset with:  python main.py rai --only shap
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from .. import models_gnn as G
from .. import plots
from ..config import CFG, N_AGG, N_LOCAL
from ..explain import gnn_explain, reason_codes, shap_values
from ..graph_features import STRUCT_NAMES, compute_graph_features
from ..metrics import at_threshold, ranking
from ..robustness import camouflage, drop_edges, feature_noise
from ..split import final_split
from ..utils import configure_torch, md_table, save_json, save_text, timer
from .common import feature_index, feature_matrix, get_data, load_gnn, load_run, load_scores

LABEL_NAME = {1: "illicit", 0: "licit", -1: "unknown"}


def _load_gbm():
    run = load_run("lgbm_AFG")
    booster = lgb.Booster(model_file=str(CFG.model_dir / "lgbm_AFG__s0.txt"))
    thr = next(r["threshold"] for r in run["runs"] if r["seed"] == 0)
    return booster, thr


def _group(i: int) -> str:
    if i < N_LOCAL:
        return "local (93)"
    if i < N_LOCAL + N_AGG:
        return "aggregated one-hop (72, from dataset)"
    if i < N_LOCAL + N_AGG + len(STRUCT_NAMES):
        return "graph structure (ours)"
    return "neighbour means (ours)"


# ---------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------


def shap_part() -> None:
    d = get_data()
    fin = final_split(d)
    booster, thr = _load_gbm()
    X, names = feature_matrix("AF+G")
    rows_idx = np.flatnonzero(fin.eval_labels)
    contrib = shap_values(booster, X[rows_idx])
    mean_abs = np.abs(contrib[:, :-1]).mean(axis=0)

    groups = np.array([_group(i) for i in range(len(names))])
    total = mean_abs.sum()
    grp_rows = [{"group": g, "n": int((groups == g).sum()), "share": f"{mean_abs[groups == g].sum() / total:.1%}"}
                for g in dict.fromkeys(groups)]
    save_text(md_table(grp_rows, [("group", "Feature group"), ("n", "Columns"), ("share", "Share of total |SHAP|")]),
              CFG.table_dir / "shap_groups.md")
    order = np.argsort(-mean_abs)[:15]
    top_rows = [{"rank": k + 1, "feature": names[i], "group": groups[i], "value": f"{mean_abs[i]:.3f}"}
                for k, i in enumerate(order)]
    save_text(md_table(top_rows, [("rank", "#"), ("feature", "Feature"), ("group", "Group"),
                                  ("value", "Mean |SHAP| (log-odds)")]), CFG.table_dir / "shap_top_features.md")
    plots.shap_bar(names, mean_abs, CFG.fig_dir / "shap_top_features.png")

    # Reason codes for a few typical cases
    prob = booster.predict(X[rows_idx])
    y = d.y[rows_idx]
    flagged = prob >= thr
    cases = []
    tp = np.flatnonzero(flagged & (y == 1))
    fn = np.flatnonzero(~flagged & (y == 1))
    fp = np.flatnonzero(flagged & (y == 0))
    for label, pool, k in [("true alert", tp, 3), ("missed illicit", fn, 2), ("false alarm", fp, 1)]:
        for j in pool[np.argsort(-prob[pool])][:k]:
            gi = rows_idx[j]
            rc = reason_codes(contrib[j], X[gi], names, k=3)
            cases.append({"case": label, "tx": int(d.tx_id[gi]), "t": int(d.time[gi]), "y": LABEL_NAME[int(y[j])],
                          "score": f"{prob[j]:.3f}",
                          "reasons": "; ".join(f"{r['feature']}={r['value']:.2f} ({r['contribution']:+.2f})" for r in rc)})
    save_text(f"Decision threshold (chosen on VAL): {thr:.3f}. Reason = feature=value (SHAP contribution in "
              "log-odds; + pushes towards illicit).\n\n" +
              md_table(cases, [("case", "Case"), ("tx", "txId"), ("t", "Step"), ("y", "True label"),
                               ("score", "Score"), ("reasons", "Top-3 reason codes")]),
              CFG.table_dir / "reason_codes.md")
    save_json({"groups": grp_rows, "top": top_rows, "cases": cases}, CFG.metric_dir / "shap.json")


# ---------------------------------------------------------------------------
# GNNExplainer
# ---------------------------------------------------------------------------


def gnnexplainer_part() -> None:
    d = get_data()
    fin = final_split(d)
    model, _, thr = load_gnn("sage_AF", 0, "final")
    scaler = G.fit_scaler(d.x, fin.train_nodes)
    g = G.make_graph(d, fin.eval_nodes, fin.eval_labels, feature_index("AF"), scaler)
    prob = G.predict(model, g)
    with torch.no_grad():  # same model, every edge removed -> how much do neighbours matter?
        p_alone = torch.softmax(model(g.x, torch.empty(2, 0, dtype=torch.long)), -1)[:, 1].numpy()
    deg = np.bincount(g.edge_index[0].numpy(), minlength=g.x.shape[0])
    y = g.y.numpy()
    names = d.feature_names
    cand = np.flatnonzero((y == 1) & (prob >= thr) & (deg >= 3) & (deg <= 25))
    cand = cand[np.argsort(-prob[cand])]
    chosen, steps = [], set()
    for c in cand:  # different time steps for variety
        t = int(d.time[g.node_ids[c]])
        if t not in steps:
            chosen.append(int(c))
            steps.add(t)
        if len(chosen) == CFG.n_explain_nodes:
            break

    rows = []
    for node in chosen:
        info = gnn_explain(model, g, node, epochs=CFG.explainer_epochs)
        sub = info["subset"]
        tx = int(d.tx_id[g.node_ids[node]])
        plots.ego_graph(info, y[sub], d.tx_id[g.node_ids[sub]], CFG.fig_dir / f"gnnexplainer_tx{tx}.png",
                        f"GNNExplainer: tx {tx} (step {int(d.time[g.node_ids[node]])}), "
                        f"GraphSAGE score {prob[node]:.2f}")
        top_feat = np.argsort(-info["feature_mask"])[:3]
        # most important edge touching the centre: who is that neighbour?
        ei, mask, c = info["edge_index"], info["edge_mask"], info["centre"]
        touch = np.flatnonzero((ei[0] == c) | (ei[1] == c))
        best = touch[np.argmax(mask[touch])] if touch.size else None
        nb = None if best is None else int(ei[1, best] if ei[0, best] == c else ei[0, best])
        lab_sub = y[sub]
        rows.append({"tx": tx, "t": int(d.time[g.node_ids[node]]), "p": f"{prob[node]:.2f}",
                     "p_alone": f"{p_alone[node]:.2f}", "n_sub": len(sub),
                     "mix": f"{int((lab_sub == 1).sum()) - 1} illicit / {int((lab_sub == 0).sum())} licit / "
                            f"{int((lab_sub == -1).sum())} unknown",
                     "nb": "-" if nb is None else LABEL_NAME[int(lab_sub[nb])],
                     "features": ", ".join(names[i] for i in top_feat),
                     "figure": f"figures/gnnexplainer_tx{tx}.png"})
    flips = (prob >= thr) != (p_alone >= thr)
    summary = {
        "mean_abs_change_without_neighbours_illicit": float(np.mean(np.abs(prob - p_alone)[(y == 1)])),
        "share_decisions_flipped_without_neighbours_labeled": float(np.mean(flips[y >= 0])),
    }
    save_text(md_table(rows, [("tx", "txId"), ("t", "Step"), ("p", "GraphSAGE score"),
                              ("p_alone", "Score with all edges removed"), ("n_sub", "Nodes in 2-hop graph"),
                              ("mix", "Other nodes: illicit / licit / unknown"),
                              ("nb", "Most important neighbour is"), ("features", "Top-3 features (mask)"),
                              ("figure", "Figure")]) +
              f"\nAcross all labelled test transactions, removing every edge changes GraphSAGE's decision for "
              f"{summary['share_decisions_flipped_without_neighbours_labeled']:.1%} of them; the mean absolute "
              f"score change for illicit ones is {summary['mean_abs_change_without_neighbours_illicit']:.3f}.\n",
              CFG.table_dir / "gnnexplainer.md")
    save_json({"cases": rows, **summary}, CFG.metric_dir / "gnnexplainer.json")


# ---------------------------------------------------------------------------
# Robustness
# ---------------------------------------------------------------------------


def robustness_part() -> None:
    d = get_data()
    fin = final_split(d)
    booster, thr_g = _load_gbm()
    model, _, thr_s = load_gnn("sage_AF", 0, "final")
    scaler = G.fit_scaler(d.x, fin.train_nodes)
    std = d.x[fin.train_nodes].std(axis=0)
    rows_mask = fin.eval_nodes
    lab_idx = np.flatnonzero(fin.eval_labels)
    y = d.y[lab_idx]
    af_idx = feature_index("AF")

    def evaluate(x=None, ei=None) -> list[dict]:
        xx = d.x if x is None else x
        gmat, _ = compute_graph_features(xx[:, :N_LOCAL], d.time, d.edge_index if ei is None else ei)
        X, _ = feature_matrix("AF+G", x=xx, g=gmat)
        pg = booster.predict(X[lab_idx])
        gg = G.make_graph(d, rows_mask, fin.eval_labels, af_idx, scaler, x=x, edge_index=ei)
        ps = G.predict(model, gg)[gg.label_mask.numpy()]
        out = []
        for label, key, p, thr in [("LightGBM (AF+G)", "lgbm_AFG", pg, thr_g), ("GraphSAGE (AF)", "sage_AF", ps, thr_s)]:
            m = at_threshold(y, p, thr)
            out.append({"model_label": label, "color": plots.MODEL_COLORS[key], "f1": m["f1"],
                        "recall": m["recall"], "precision": m["precision"], "pr_auc": ranking(y, p)["pr_auc"]})
        return out

    rng = np.random.default_rng(0)
    rows = []
    for level in CFG.noise_levels:
        for r in evaluate(x=feature_noise(d, rows_mask, level, std, rng)):
            rows.append({"test": "feature noise", "level": level, **r})
    for frac in CFG.edge_drop_levels:
        for r in evaluate(ei=drop_edges(d, rows_mask, frac, rng)):
            rows.append({"test": "edge dropping", "level": frac, **r})
    for k in CFG.camouflage_levels:
        for r in evaluate(ei=camouflage(d, rows_mask, k, rng)):
            rows.append({"test": "camouflage", "level": k, **r})
    df = pd.DataFrame(rows)
    df.drop(columns=["color"]).to_csv(CFG.table_dir / "robustness.csv", index=False)
    plots.robustness(df, CFG.fig_dir / "robustness.png")

    table = []
    for (test, level), grp in df.groupby(["test", "level"], sort=False):
        row = {"test": test, "level": level}
        for _, r in grp.iterrows():
            tag = "gbm" if r["model_label"].startswith("LightGBM") else "gnn"
            row[f"{tag}_f1"] = f"{r['f1']:.3f}"
            row[f"{tag}_rec"] = f"{r['recall']:.3f}"
        table.append(row)
    save_text(md_table(table, [("test", "Perturbation (TEST period only)"), ("level", "Level"),
                               ("gbm_f1", "LightGBM F1"), ("gbm_rec", "LightGBM recall"),
                               ("gnn_f1", "GraphSAGE F1"), ("gnn_rec", "GraphSAGE recall")]),
              CFG.table_dir / "robustness.md")
    save_json(rows, CFG.metric_dir / "robustness.json")


# ---------------------------------------------------------------------------
# Fairness proxy: who receives the false alarms?
# ---------------------------------------------------------------------------

SEGMENT_MODELS = [
    ("lgbm_LF", "LightGBM (LF): no neighbour information"),
    ("lgbm_AFG", "LightGBM (AF+G): neighbour features"),
    ("sage_AF", "GraphSAGE (AF): message passing"),
]


def segment_part() -> None:
    """False-alarm rates for legitimate (licit) TEST transactions, by graph position.

    Elliptic has no protected attributes, so group fairness cannot be measured. What a bank can
    audit is whether false alarms fall unevenly on some customers. For graph models the obvious
    risk is "guilt by association": a legitimate transaction that happens to sit next to an
    illicit one. Post-hoc audit (seed 0) at two operating points: the deployed VAL-tuned threshold,
    and a what-if threshold that reaches 80% recall on TEST (many more alerts, so larger counts).
    The neighbours' labels only define the segments; no model ever sees them.
    """
    d = get_data()
    fin = final_split(d)
    src, dst = d.edge_index
    nb_ill = np.bincount(src, weights=(d.y[dst] == 1), minlength=d.n_nodes) + \
        np.bincount(dst, weights=(d.y[src] == 1), minlength=d.n_nodes)
    deg = np.bincount(d.edge_index.ravel(), minlength=d.n_nodes)
    segments = {
        "near": lambda i: nb_ill[i] > 0,      # next to a known illicit transaction
        "clean": lambda i: nb_ill[i] == 0,    # no illicit neighbour
        "deg1": lambda i: deg[i] <= 1,
        "deg2_4": lambda i: (deg[i] >= 2) & (deg[i] <= 4),
        "deg5": lambda i: deg[i] >= 5,
    }
    rows = []
    for key, name in SEGMENT_MODELS:
        r0 = next(r for r in load_run(key)["runs"] if r["seed"] == 0)
        ids, prob = load_scores(key, 0)
        licit = fin.eval_labels[ids] & (d.y[ids] == 0)
        g, p = ids[licit], prob[licit]
        for point, thr in [("deployed threshold", r0["threshold"]),
                           ("80% recall (what-if)", r0["test"]["alerts_at_recall"]["0.8"]["threshold"])]:
            flagged = p >= thr
            row = {"model": name, "point": point, "fp": f"{int(flagged.sum()):,}", "all": f"{flagged.mean():.2%}"}
            rates = {}
            for seg, fn in segments.items():
                m = fn(g)
                rates[seg] = flagged[m].mean() if m.any() else float("nan")
                row[seg] = f"{rates[seg]:.2%} ({int(flagged[m].sum()):,})"
            row["ratio"] = f"{rates['near'] / rates['clean']:.1f}x" if rates["clean"] > 0 else "n/a"
            row["values"] = {k: float(v) for k, v in rates.items()}
            rows.append(row)
    n_near = int(segments["near"](np.flatnonzero(fin.eval_labels & (d.y == 0))).sum())
    save_text(md_table(rows, [("model", "Model (seed 0)"), ("point", "Operating point"), ("fp", "False alarms"),
                              ("all", "Rate, all licit"), ("near", f"Next to a known illicit tx (n={n_near})"),
                              ("clean", "No illicit neighbour"), ("ratio", "Ratio"), ("deg1", "≤1 neighbour"),
                              ("deg2_4", "2-4 neighbours"), ("deg5", "5+ neighbours")]),
              CFG.table_dir / "segment_audit.md")
    save_json(rows, CFG.metric_dir / "segment_audit.json")


PARTS = {"shap": shap_part, "gnnexplainer": gnnexplainer_part, "robustness": robustness_part,
         "segments": segment_part}


def run(only=None) -> None:
    configure_torch(CFG.n_threads)
    for name, fn in PARTS.items():
        if only and name not in only:
            continue
        with timer(f"rai {name}"):
            fn()
    # RESULTS.md is written by the analysis step; rewrite it so it also collects the tables made here.
    from .analysis import write_results_md

    write_results_md()
