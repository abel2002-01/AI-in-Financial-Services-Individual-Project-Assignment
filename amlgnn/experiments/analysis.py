"""Step 5 - analysis: main results, alert volume, drift over time, error analysis, latency.

Everything here reads the saved run files and scores; nothing is retrained.
Writes tables to results/tables/, figures to results/figures/ and a combined
results/RESULTS.md that collects every table.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from .. import models_gnn as G
from .. import plots
from ..config import (CFG, DARK_MARKET_STEP, HEADLINE_RECALL, N_AGG, N_LOCAL, RECALL_LEVELS, TEST_STEPS,
                      TRAIN_STEPS)
from ..graph_features import compute_graph_features
from ..metrics import at_threshold, per_step
from ..robustness import time_it
from ..split import final_split, induced_subgraph, steps_mask
from ..utils import load_json, log, md_table, pm, save_json, save_text
from .common import (HEADLINE, LABELS, SHORT, feature_index, feature_matrix, get_data, load_gnn, load_run,
                     load_scores, run_path)

MAIN_ORDER = ["logreg_AF", "rf_AF", "lgbm_LF", "lgbm_AF", "lgbm_AFG", "mlp_LF", "gcn_LF", "sage_LF",
              "mlp_AF", "gcn_AF", "sage_AF"]


def _available(keys):
    return [k for k in keys if run_path(k).exists()]


# ---------------------------------------------------------------------------
# Main table
# ---------------------------------------------------------------------------


def main_table() -> list[dict]:
    rows = []
    r_key = str(HEADLINE_RECALL)
    for key in _available(MAIN_ORDER):
        run = load_run(key)
        s = run["summary"]
        rows.append({
            "key": key, "label": LABELS[key], "features": run["features"], "seeds": s["n_seeds"],
            "f1": pm(s["f1_mean"], s["f1_std"]), "precision": pm(s["precision_mean"], s["precision_std"]),
            "recall": pm(s["recall_mean"], s["recall_std"]), "pr_auc": pm(s["pr_auc_mean"], s["pr_auc_std"]),
            "roc_auc": pm(s["roc_auc_mean"], s["roc_auc_std"]),
            "alerts_lab": f"{s[f'alerts_labeled@{r_key}_mean']:,.0f}",
            "alerts_all": f"{s[f'alerts_all@{r_key}_mean']:,.0f}",
            "f1_mean": s["f1_mean"], "f1_std": s["f1_std"], "pr_auc_mean": s["pr_auc_mean"],
        })
    cols = [("label", "Model"), ("seeds", "Seeds"), ("f1", "Illicit F1"), ("precision", "Precision"),
            ("recall", "Recall"), ("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC"),
            ("alerts_lab", f"Alerts @ recall {HEADLINE_RECALL} (labelled)"),
            ("alerts_all", f"Alerts @ recall {HEADLINE_RECALL} (all tx)")]
    save_text(md_table(rows, cols), CFG.table_dir / "main_results.md")
    pd.DataFrame(rows).drop(columns=["label"]).to_csv(CFG.table_dir / "main_results.csv", index=False)
    plot_rows = [{"key": r["key"], "label": r["label"].split(",")[0], "f1_mean": r["f1_mean"], "f1_std": r["f1_std"]}
                 for r in rows]
    plots.f1_bars(plot_rows, CFG.fig_dir / "main_f1.png")
    return rows


# ---------------------------------------------------------------------------
# Alert volume at fixed recall
# ---------------------------------------------------------------------------


def alerts_analysis() -> dict:
    keys = _available(["lgbm_AFG", "rf_AF", "sage_AF", "gcn_AF", "mlp_AF", "logreg_AF"])
    rows, curves, out = [], {}, {}
    for key in keys:
        runs = load_run(key)["runs"]
        row = {"model": LABELS[key]}
        lab_c, all_c = [], []
        for r in RECALL_LEVELS:
            rk = str(r)
            lab = np.mean([x["test"]["alerts_at_recall"][rk]["alerts_labeled"] for x in runs])
            allv = np.mean([x["test"]["alerts_at_recall"][rk]["alerts_all"] for x in runs])
            prec = np.mean([x["test"]["alerts_at_recall"][rk]["precision"] for x in runs])
            row[rk] = f"{lab:,.0f} / {allv:,.0f} ({prec:.0%})"
            lab_c.append(lab)
            all_c.append(allv)
        rows.append(row)
        out[key] = {"recall": list(RECALL_LEVELS), "alerts_labeled": lab_c, "alerts_all": all_c}
        if key in HEADLINE:
            curves[SHORT[key]] = (plots.MODEL_COLORS[key], list(RECALL_LEVELS), lab_c, all_c)
    cols = [("model", "Model")] + [(str(r), f"recall {r}") for r in RECALL_LEVELS]
    note = ("Each cell: alerts among labelled test transactions / alerts among ALL test-period transactions "
            "(precision among labelled alerts). Lower is better.\n\n")
    save_text(note + md_table(rows, cols), CFG.table_dir / "alerts_at_recall.md")
    save_json(out, CFG.metric_dir / "alerts_at_recall.json")
    if curves:
        plots.alerts_curves(curves, CFG.fig_dir / "alerts_vs_recall.png")
    return out


def alert_cliff() -> None:
    """Where the alert-volume cliff comes from: walk down each model's ranking (seed 0) and look at the
    illicit transactions found in each recall band - how many are from after the dark-market shutdown,
    and how many labelled alerts it takes to reach the end of the band."""
    d = get_data()
    fin = final_split(d)
    rows = []
    for key in _available(["lgbm_AFG", "sage_AF"]):
        ids, prob = load_scores(key, load_run(key)["runs"][0]["seed"])
        lab = fin.eval_labels[ids]
        y, t, p = d.y[ids][lab], d.time[ids][lab], prob[lab]
        order = np.argsort(-p, kind="stable")
        pos = np.flatnonzero(y[order] == 1)  # rank (0-based) of each illicit transaction
        late = t[order][pos] >= DARK_MARKET_STEP
        n = pos.size
        for lo, hi in [(0.0, 0.7), (0.7, 0.8), (0.8, 1.0)]:
            a, b = int(np.ceil(lo * n - 1e-9)), int(np.ceil(hi * n - 1e-9))
            rows.append({"model": SHORT[key], "band": f"{lo:.0%}-{hi:.0%}", "n": f"{b - a:,}",
                         "late": f"{late[a:b].mean():.0%}", "alerts": f"{pos[b - 1] + 1:,}"})
    save_text(md_table(rows, [("model", "Model (seed 0)"), ("band", "Recall band"),
                              ("n", "Illicit tx in the band"), ("late", f"of which in steps ≥{DARK_MARKET_STEP}"),
                              ("alerts", "Labelled alerts to reach the end of the band")]),
              CFG.table_dir / "alert_cliff.md")


# ---------------------------------------------------------------------------
# Drift: performance per time step
# ---------------------------------------------------------------------------


def per_step_analysis() -> dict:
    d = get_data()
    fin = final_split(d)
    curves, table, prepost, counts = {}, {}, [], None
    for key in _available(HEADLINE + ["rf_AF", "mlp_AF"]):
        run = load_run(key)
        dfs, pre_f1, post_f1 = [], [], []
        for r in run["runs"]:
            ids, prob = load_scores(key, r["seed"])
            lab = fin.eval_labels[ids]
            y, p, t = d.y[ids][lab], prob[lab], d.time[ids][lab]
            dfs.append(per_step(y, p, t, r["threshold"]))
            pre, post = t < DARK_MARKET_STEP, t >= DARK_MARKET_STEP
            pre_f1.append(at_threshold(y[pre], p[pre], r["threshold"])["f1"])
            post_f1.append(at_threshold(y[post], p[post], r["threshold"])["f1"])
        mean = pd.concat(dfs).groupby("time_step", as_index=False).mean(numeric_only=True)
        counts = mean[["time_step", "n_illicit"]]
        table[key] = mean
        prepost.append({"model": LABELS[key], "pre": pm(np.mean(pre_f1), np.std(pre_f1)),
                        "post": pm(np.mean(post_f1), np.std(post_f1)),
                        "drop": f"{np.mean(post_f1) - np.mean(pre_f1):+.3f}"})
        if key in HEADLINE:
            curves[SHORT[key]] = (plots.MODEL_COLORS[key], mean)
    if counts is None:
        return {}
    plots.per_step(counts, curves, CFG.fig_dir / "per_step_f1.png")

    rows = []
    for _, c in counts.iterrows():
        t = int(c["time_step"])
        row = {"t": t, "n": int(c["n_illicit"])}
        for key, df in table.items():
            row[key] = f"{df.loc[df['time_step'] == t, 'f1'].iloc[0]:.2f}"
        rows.append(row)
    cols = [("t", "Time step"), ("n", "Illicit tx")] + [(k, SHORT.get(k, LABELS[k])) for k in table]
    save_text(md_table(rows, cols), CFG.table_dir / "per_step_f1.md")
    save_text(md_table(prepost, [("model", "Model"), ("pre", f"F1 steps 35-{DARK_MARKET_STEP - 1}"),
                                 ("post", f"F1 steps {DARK_MARKET_STEP}-49"), ("drop", "Change")]),
              CFG.table_dir / "pre_post_dark_market.md")
    save_json({k: v.to_dict(orient="list") for k, v in table.items()}, CFG.metric_dir / "per_step.json")
    return table


# ---------------------------------------------------------------------------
# PR curves and training curves
# ---------------------------------------------------------------------------


def curve_figures() -> None:
    d = get_data()
    fin = final_split(d)
    curves = {}
    for key in _available(HEADLINE):
        ids, prob = load_scores(key, load_run(key)["runs"][0]["seed"])
        lab = fin.eval_labels[ids]
        curves[SHORT[key]] = (plots.MODEL_COLORS[key], d.y[ids][lab], prob[lab])
    if curves:
        plots.pr_curves(curves, CFG.fig_dir / "pr_curves.png")
    hist = {}
    for key, label, color in [("mlp_AF", "MLP (no graph)", plots.NEUTRAL), ("gcn_AF", "GCN", plots.MODEL_COLORS["gcn_AF"]),
                              ("sage_AF", "GraphSAGE", plots.MODEL_COLORS["sage_AF"])]:
        if run_path(key).exists():
            hist[label] = (color, load_run(key)["runs"][0]["history"])
    if hist:
        plots.training_curves(hist, CFG.fig_dir / "gnn_training_curves.png")


# ---------------------------------------------------------------------------
# Error analysis: who is missed, and do GBM and GNN miss the same cases?
# ---------------------------------------------------------------------------


def error_analysis() -> dict:
    d = get_data()
    fin = final_split(d)
    if not (run_path("lgbm_AFG").exists() and run_path("sage_AF").exists()):
        return {}
    rg, rs = load_run("lgbm_AFG")["runs"][0], load_run("sage_AF")["runs"][0]
    ids, pg = load_scores("lgbm_AFG", rg["seed"])
    ids_s, ps = load_scores("sage_AF", rs["seed"])
    if not np.array_equal(ids, ids_s):
        raise ValueError("score files are not aligned")
    lab = fin.eval_labels[ids]
    y, t = d.y[ids], d.time[ids]
    fg, fs = pg >= rg["threshold"], ps >= rs["threshold"]
    ill = lab & (y == 1)

    overlap = []
    for name, m in [(f"steps 35-{DARK_MARKET_STEP - 1}", t < DARK_MARKET_STEP),
                    (f"steps {DARK_MARKET_STEP}-49", t >= DARK_MARKET_STEP), ("all test steps", np.ones_like(t, bool))]:
        i = ill & m
        n = int(i.sum())
        cnt = {"both": int((i & fg & fs).sum()), "gbm": int((i & fg & ~fs).sum()), "gnn": int((i & ~fg & fs).sum()),
               "neither": int((i & ~fg & ~fs).sum())}
        overlap.append({"period": name, "n": f"{n:,}",
                        **{k: f"{v:,} ({v / max(n, 1):.0%})" for k, v in cnt.items()}})
    save_text(md_table(overlap, [("period", "Illicit test transactions"), ("n", "Count"),
                                 ("both", "Caught by both"), ("gbm", "Only LightGBM (AF+G)"),
                                 ("gnn", "Only GraphSAGE"), ("neither", "Missed by both")]),
              CFG.table_dir / "error_overlap.md")

    # Profiles of true positives, false negatives and false positives (post-hoc, uses labels)
    deg = np.bincount(d.edge_index.ravel(), minlength=d.n_nodes)
    src, dst = d.edge_index
    nb_ill = np.bincount(src, weights=(d.y[dst] == 1), minlength=d.n_nodes) + \
        np.bincount(dst, weights=(d.y[src] == 1), minlength=d.n_nodes)
    nb_lab = np.bincount(src, weights=(d.y[dst] >= 0), minlength=d.n_nodes) + \
        np.bincount(dst, weights=(d.y[src] >= 0), minlength=d.n_nodes)
    share_ill = np.divide(nb_ill, nb_lab, out=np.full(d.n_nodes, np.nan), where=nb_lab > 0)
    prof = []
    for model, flag in [("LightGBM (AF+G)", fg), ("GraphSAGE (AF)", fs)]:
        for grp, m in [("caught illicit (TP)", ill & flag), ("missed illicit (FN)", ill & ~flag),
                       ("false alarm (FP)", lab & (y == 0) & flag)]:
            g = ids[m]
            if g.size == 0:
                continue
            prof.append({"model": model, "group": grp, "n": f"{g.size:,}", "deg": f"{np.median(deg[g]):.0f}",
                         "deg1": f"{np.mean(deg[g] <= 1):.0%}",
                         "nb_ill": f"{np.nanmean(share_ill[g]):.0%}" if np.isfinite(share_ill[g]).any() else "n/a",
                         "late": f"{np.mean(d.time[g] >= DARK_MARKET_STEP):.0%}"})
    save_text(md_table(prof, [("model", "Model"), ("group", "Group"), ("n", "Count"), ("deg", "Median neighbours"),
                              ("deg1", "Share with ≤1 neighbour"),
                              ("nb_ill", "Illicit share of labelled neighbours"),
                              ("late", f"Share in steps ≥{DARK_MARKET_STEP}")]),
              CFG.table_dir / "error_profiles.md")
    out = {"overlap": overlap, "profiles": prof}
    save_json(out, CFG.metric_dir / "error_analysis.json")
    return out


# ---------------------------------------------------------------------------
# Latency (challenge C6)
# ---------------------------------------------------------------------------


def latency() -> list[dict]:
    d = get_data()
    fin = final_split(d)
    model_file = CFG.model_dir / "lgbm_AFG__s0.txt"
    if not model_file.exists() or not run_path("sage_AF").exists():
        return []
    booster = lgb.Booster(model_file=str(model_file))
    step = TEST_STEPS[0]
    m = d.time == step
    n = int(m.sum())
    X, _ = feature_matrix("AF+G")
    xb, x1 = X[m], X[np.flatnonzero(m)[:1]]
    sub_ei, ids = induced_subgraph(d.edge_index, m)
    t_feat = time_it(lambda: compute_graph_features(d.x[ids][:, :N_LOCAL], d.time[ids], sub_ei), repeats=5)
    t_gbm_batch = time_it(lambda: booster.predict(xb), repeats=10)
    t_gbm_one = time_it(lambda: booster.predict(x1), repeats=50)

    from torch_geometric.utils import k_hop_subgraph

    model, _, _ = load_gnn("sage_AF", 0, "final")
    scaler = G.fit_scaler(d.x, fin.train_nodes)
    g = G.make_graph(d, m, m & d.labeled, feature_index("AF"), scaler)
    t_gnn_batch = time_it(lambda: G.predict(model, g), repeats=10)

    def one():
        subset, ei, _, _ = k_hop_subgraph(0, 2, g.edge_index, relabel_nodes=True, num_nodes=g.x.shape[0])
        model(g.x[subset], ei)

    t_gnn_one = time_it(one, repeats=50)
    rows = [
        {"what": f"graph features G for one time step ({n:,} tx)", "batch": f"{t_feat:.1f}",
         "per_tx": f"{t_feat / n:.4f}", "one": "-"},
        {"what": "LightGBM (AF+G) scoring", "batch": f"{t_gbm_batch:.1f}", "per_tx": f"{t_gbm_batch / n:.4f}",
         "one": f"{t_gbm_one:.2f}"},
        {"what": "GraphSAGE scoring (full-step graph / 2-hop subgraph)", "batch": f"{t_gnn_batch:.1f}",
         "per_tx": f"{t_gnn_batch / n:.4f}", "one": f"{t_gnn_one:.2f}"},
    ]
    save_text(md_table(rows, [("what", f"CPU, {CFG.n_threads} threads, time step {step}"),
                              ("batch", "Whole step (ms)"), ("per_tx", "Per transaction in batch (ms)"),
                              ("one", "Single transaction (ms)")]), CFG.table_dir / "latency.md")
    save_json(rows, CFG.metric_dir / "latency.json")
    return rows


# ---------------------------------------------------------------------------
# A1 (LF vs AF) and the combined RESULTS.md
# ---------------------------------------------------------------------------


def lf_vs_af() -> None:
    rows = []
    for arch, name in [("lgbm", "LightGBM"), ("mlp", "MLP (no graph)"), ("gcn", "GCN"), ("sage", "GraphSAGE")]:
        lf, af = f"{arch}_LF", f"{arch}_AF"
        if not (run_path(lf).exists() and run_path(af).exists()):
            continue
        a, b = load_run(lf)["summary"], load_run(af)["summary"]
        rows.append({"model": name, "lf": pm(a["f1_mean"], a["f1_std"]), "af": pm(b["f1_mean"], b["f1_std"]),
                     "gain": f"{b['f1_mean'] - a['f1_mean']:+.3f}"})
    save_text(md_table(rows, [("model", "Model"), ("lf", "F1 with LF (93 local)"),
                              ("af", "F1 with AF (165 = local + aggregated)"), ("gain", "Gain from AF")]),
              CFG.table_dir / "ablation_lf_vs_af.md")


def feature_drift() -> None:
    """Why A1 differs between trees and neural networks: how far TEST-period features move from TRAIN.

    Features are standardised with the TRAIN mean and std (as the GNN scaler does). A value beyond
    10 std is far outside what a network saw in training; a tree just sends it to its last split.
    """
    d = get_data()
    tr, te = steps_mask(d.time, TRAIN_STEPS), steps_mask(d.time, TEST_STEPS)
    mean, std = d.x[tr].mean(0), d.x[tr].std(0) + 1e-6
    rows = []
    for name, cols in [(f"local ({N_LOCAL})", slice(0, N_LOCAL)), (f"aggregated ({N_AGG})", slice(N_LOCAL, None))]:
        row = {"group": name}
        for split, m in [("train", tr), ("test", te)]:
            z = np.abs((d.x[m][:, cols] - mean[cols]) / std[cols])
            row[split] = f"{np.mean((z > 10).any(axis=1)):.1%}"
        shift = np.abs(d.x[te][:, cols].mean(0) - mean[cols]) / std[cols]
        row["shift"] = f"{shift.mean():.2f}"
        rows.append(row)
    save_text(md_table(rows, [("group", "Feature group"),
                              ("train", f"Rows with a value beyond 10 std, TRAIN (steps {TRAIN_STEPS[0]}-{TRAIN_STEPS[1]})"),
                              ("test", f"Same, TEST (steps {TEST_STEPS[0]}-{TEST_STEPS[1]})"),
                              ("shift", "Mean shift of the feature means TRAIN → TEST (in TRAIN std)")]),
              CFG.table_dir / "feature_drift.md")


SECTIONS = [
    ("Dataset and temporal split", "split_summary.md"),
    ("Main results (TEST = time steps 35-49)", "main_results.md"),
    ("Alert volume at fixed recall", "alerts_at_recall.md"),
    ("Alert volume - where the cliff comes from", "alert_cliff.md"),
    ("Drift: F1 before and after the dark-market shutdown", "pre_post_dark_market.md"),
    ("Per-time-step F1", "per_step_f1.md"),
    ("A1 - local vs all features", "ablation_lf_vs_af.md"),
    ("A1 - why: feature drift between TRAIN and TEST", "feature_drift.md"),
    ("A2 - decision threshold", "ablation_threshold.md"),
    ("A2 - class weighting", "ablation_class_weight.md"),
    ("A3 - random vs temporal split", "ablation_random_split.md"),
    ("A4 - hybrid LightGBM + GraphSAGE embeddings", "ablation_hybrid.md"),
    ("A5 - retraining with label delay", "ablation_retraining.md"),
    ("A6 - a fairer chance for the GNNs: the same tuning budget as LightGBM", "ablation_gnn_search.md"),
    ("A6 - a fairer chance for the GNNs: robust input transforms", "ablation_gnn_inputs.md"),
    ("Error analysis - overlap of caught/missed illicit transactions", "error_overlap.md"),
    ("Error analysis - profiles", "error_profiles.md"),
    ("Explainability - SHAP share by feature group", "shap_groups.md"),
    ("Explainability - top SHAP features", "shap_top_features.md"),
    ("Explainability - example reason codes", "reason_codes.md"),
    ("Explainability - GNNExplainer cases", "gnnexplainer.md"),
    ("Robustness", "robustness.md"),
    ("Fairness proxy - who receives the false alarms?", "segment_audit.md"),
    ("Latency", "latency.md"),
]


def write_results_md() -> None:
    parts = ["# Results\n\nAuto-generated by `python main.py analysis` from the files in results/. "
             "Mean ± std over seeds unless stated. Positive class = illicit.\n"]
    for title, fname in SECTIONS:
        p = CFG.table_dir / fname
        if p.exists():
            parts.append(f"\n## {title}\n\n" + p.read_text(encoding="utf-8"))
    save_text("\n".join(parts), CFG.results_dir / "RESULTS.md")


REPORT_MODELS = ["logreg_AF", "rf_AF", "lgbm_AF", "lgbm_AFG", "mlp_AF", "gcn_AF", "sage_AF"]


def report_figure(rows: list[dict], per_step_table: dict) -> None:
    """The compact two-panel figure used in the 4-page report."""
    bars = [{"key": r["key"], "label": SHORT.get(r["key"], r["label"].split(",")[0]), "f1_mean": r["f1_mean"],
             "f1_std": r["f1_std"]} for r in rows if r["key"] in REPORT_MODELS]
    curves = {SHORT[k]: (plots.MODEL_COLORS[k], per_step_table[k]) for k in HEADLINE if k in per_step_table}
    if bars and curves:
        plots.report_panel(bars, curves, CFG.fig_dir / "report_main.png")


def run() -> None:
    rows = main_table()
    lf_vs_af()
    feature_drift()
    alerts_analysis()
    alert_cliff()
    report_figure(rows, per_step_analysis())
    curve_figures()
    error_analysis()
    latency()
    write_results_md()
    log(f"wrote {CFG.results_dir / 'RESULTS.md'}")
    if (CFG.metric_dir / "dataset.json").exists():
        load_json(CFG.metric_dir / "dataset.json")
