"""Live demo: score one test-period transaction and explain the alert.

    python main.py demo              # picks a clear illicit case flagged by both models
    python main.py demo --tx 12345   # any txId from time steps 35-49

Prints an "alert card" (scores, decisions, SHAP reason codes, neighbourhood)
and saves a GNNExplainer picture to results/figures/demo_tx<id>.png.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np

from .. import models_gnn as G
from .. import plots
from ..config import CFG, TEST_STEPS
from ..explain import gnn_explain, reason_codes, shap_values
from ..split import final_split
from ..utils import configure_torch
from .common import feature_index, feature_matrix, get_data, load_gnn, load_run

LABEL_NAME = {1: "illicit", 0: "licit", -1: "unknown"}


def run(tx: int | None = None) -> None:
    configure_torch(CFG.n_threads)
    d = get_data()
    fin = final_split(d)
    booster = lgb.Booster(model_file=str(CFG.model_dir / "lgbm_AFG__s0.txt"))
    thr_g = next(r["threshold"] for r in load_run("lgbm_AFG")["runs"] if r["seed"] == 0)
    model, _, thr_s = load_gnn("sage_AF", 0, "final")
    X, names = feature_matrix("AF+G")
    g = G.make_graph(d, fin.eval_nodes, fin.eval_labels, feature_index("AF"), G.fit_scaler(d.x, fin.train_nodes))
    p_s_all = G.predict(model, g)

    if tx is None:
        p_g_all = booster.predict(X[g.node_ids])
        deg = np.bincount(g.edge_index[0].numpy(), minlength=g.x.shape[0])
        cand = np.flatnonzero((g.y.numpy() == 1) & (p_g_all >= thr_g) & (p_s_all >= thr_s) & (deg >= 3) & (deg <= 25))
        if cand.size == 0:
            raise SystemExit("no suitable demo transaction found; pass --tx")
        local = int(cand[np.argmax(p_s_all[cand])])
        tx = int(d.tx_id[g.node_ids[local]])
    i = d.index_of(tx)
    if not fin.eval_nodes[i]:
        raise SystemExit(f"txId {tx} is in time step {d.time[i]}; pick one from the test period "
                         f"{TEST_STEPS[0]}-{TEST_STEPS[1]} (the models were trained on earlier steps)")
    local = int(np.searchsorted(g.node_ids, i))

    p_g = float(booster.predict(X[i:i + 1])[0])
    p_s = float(p_s_all[local])
    rc = reason_codes(shap_values(booster, X[i:i + 1])[0], X[i], names, k=3)
    src, dst = d.edge_index
    senders, receivers = src[dst == i], dst[src == i]
    nbrs = np.concatenate([senders, receivers])
    mix = {LABEL_NAME[k]: int((d.y[nbrs] == k).sum()) for k in (1, 0, -1)}

    info = gnn_explain(model, g, local, epochs=CFG.explainer_epochs)
    fig = CFG.fig_dir / f"demo_tx{tx}.png"
    sub = info["subset"]
    plots.ego_graph(info, g.y.numpy()[sub], d.tx_id[g.node_ids[sub]], fig,
                    f"Why GraphSAGE flagged tx {tx} (score {p_s:.2f})")

    line = "=" * 66
    print(f"\n{line}\n  AML ALERT CARD - transaction {tx}  (time step {d.time[i]})\n{line}")
    print(f"  LightGBM (AF+G) score {p_g:.3f}  threshold {thr_g:.3f}  -> {'ALERT' if p_g >= thr_g else 'no alert'}")
    print(f"  GraphSAGE (AF)  score {p_s:.3f}  threshold {thr_s:.3f}  -> {'ALERT' if p_s >= thr_s else 'no alert'}")
    print("  Top reason codes (LightGBM TreeSHAP, + pushes towards illicit):")
    for k, r in enumerate(rc, 1):
        print(f"    {k}. {r['feature']:<28s} value {r['value']:>9.3f}   contribution {r['contribution']:+.3f}")
    print(f"  Neighbourhood: {senders.size} sending tx, {receivers.size} receiving tx; "
          f"known labels among them: {mix['illicit']} illicit, {mix['licit']} licit, {mix['unknown']} unknown")
    print(f"  GNNExplainer picture (edge width = importance): {fig}")
    print(f"  Ground truth (for the demo only; unknown to the model): {LABEL_NAME[int(d.y[i])]}")
    print(line)
