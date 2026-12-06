"""Step 4 - ablations: which design choices actually matter?

A1  LF vs AF features            -> produced by `baselines` and `gnn`, tabulated in `analysis`
A2  decision threshold (0.5 vs VAL-tuned) and class weighting
A3  random split vs temporal split (shows the leakage / optimism of random splits)
A4  hybrid: LightGBM on AF + GraphSAGE embeddings (Weber et al.'s best variant)
A5  retraining every time step with a label delay (challenges C2 and C3)
A6  a fairer chance for the GNNs: (a) robust input transforms (clipping, rank-Gauss) against the
    heavy-tailed, drifting features found in A1 (part `gnn_inputs`, about 30 minutes on a CPU);
    (b) optional: the same 30-configuration tuning budget as LightGBM (parts `gnn_search_sage`,
    `gnn_search_gcn`). They are not part of the default run (see OPTIONAL) and were not run for
    the reported results.

Run a subset with:  python main.py ablations --only threshold class_weight
"""
from __future__ import annotations

import gc

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid

from .. import models_gnn as G
from .. import models_tabular as T
from .. import plots
from ..config import CFG, DARK_MARKET_STEP, GNN_CLASS_WEIGHT, TEST_STEPS
from ..metrics import at_threshold, best_f1_threshold, per_step, ranking
from ..split import final_split, random_splits, selection_split
from ..utils import configure_torch, load_json, log, md_table, pm, save_json, save_text, timer
from .common import (LABELS, GraphSet, evaluate_scores, feature_index, feature_matrix, get_data, load_gnn,
                     load_run, load_scores, run_gnn, run_path, run_tabular)


def _f1_at(data, fin, node_ids, prob, thr):
    lab = fin.eval_labels[node_ids]
    return at_threshold(data.y[node_ids][lab], prob[lab], thr)


# ---------------------------------------------------------------------------
# A2a - threshold
# ---------------------------------------------------------------------------


def threshold_ablation() -> None:
    d = get_data()
    fin = final_split(d)
    rows = []
    for key in ["logreg_AF", "rf_AF", "lgbm_AFG", "mlp_AF", "gcn_AF", "sage_AF"]:
        if not run_path(key).exists():
            continue
        run = load_run(key)
        tuned, half, thrs = [], [], []
        for r in run["runs"]:
            ids, prob = load_scores(key, r["seed"])
            tuned.append(_f1_at(d, fin, ids, prob, r["threshold"])["f1"])
            half.append(_f1_at(d, fin, ids, prob, 0.5)["f1"])
            thrs.append(r["threshold"])
        rows.append({"model": LABELS[key], "thr": f"{np.mean(thrs):.3f}", "f1_tuned": pm(np.mean(tuned), np.std(tuned)),
                     "f1_half": pm(np.mean(half), np.std(half)), "gain": f"{np.mean(tuned) - np.mean(half):+.3f}"})
    save_text(md_table(rows, [("model", "Model"), ("thr", "VAL-tuned threshold (mean)"),
                              ("f1_tuned", "TEST F1 @ VAL-tuned"), ("f1_half", "TEST F1 @ 0.5"),
                              ("gain", "Difference")]), CFG.table_dir / "ablation_threshold.md")
    save_json(rows, CFG.metric_dir / "ablation_threshold.json")


# ---------------------------------------------------------------------------
# A2b - class weighting
# ---------------------------------------------------------------------------


def _summ(res: dict, data, fin) -> dict:
    f1, f1h, ap = [], [], []
    for r in res["runs"]:
        ids, prob = res["scores"][r["seed"]]
        f1.append(r["test"]["f1"])
        f1h.append(_f1_at(data, fin, ids, prob, 0.5)["f1"])
        ap.append(r["test"]["pr_auc"])
    return {"f1": pm(np.mean(f1), np.std(f1)), "f1_half": pm(np.mean(f1h), np.std(f1h)),
            "pr_auc": pm(np.mean(ap), np.std(ap)), "f1_mean": float(np.mean(f1))}


def _subset(run: dict, seeds) -> dict:
    """Main-run results restricted to some seeds, with scores loaded from disk."""
    runs = [r for r in run["runs"] if r["seed"] in seeds]
    return {"runs": runs, "scores": {r["seed"]: load_scores(run["key"], r["seed"]) for r in runs}}


def class_weight_ablation() -> None:
    d = get_data()
    sel, fin = selection_split(d), final_split(d)
    seeds = CFG.ablation_seeds
    yfit = d.y[sel.train_labels]
    n0, n1 = int((yfit == 0).sum()), int((yfit == 1).sum())
    balanced = (round((n0 + n1) / (2 * n0), 3), round((n0 + n1) / (2 * n1), 3))
    rows = []

    # GraphSAGE: cross-entropy class weights
    gs = GraphSet(d, sel, fin, feature_index("AF"))
    sage = load_run("sage_AF")
    for name, cw in [("none (1 : 1)", None), ("0.3 : 0.7 (main)", GNN_CLASS_WEIGHT),
                     (f"balanced ({balanced[0]} : {balanced[1]})", balanced)]:
        if cw == GNN_CLASS_WEIGHT:
            res = _subset(sage, seeds)
        else:
            res = run_gnn("sage_AF_cw", "sage", "AF", d, sel, fin, gs, seeds, sage["params"], class_weight=cw,
                          save_models=False, write=False)
        rows.append({"model": "GraphSAGE (AF)", "weighting": f"class weights {name}", **_summ(res, d, fin)})

    # LightGBM: scale_pos_weight
    X, _ = feature_matrix("AF+G")
    lgbm = load_run("lgbm_AFG")
    tuned_spw = lgbm["params"]["scale_pos_weight"]
    for spw in sorted({1.0, round(n0 / n1, 2), tuned_spw}):
        name = f"scale_pos_weight {spw}" + (" (main, tuned)" if spw == tuned_spw else "")
        if spw == tuned_spw:
            res = _subset(lgbm, seeds)
        else:
            params = {**lgbm["params"], "scale_pos_weight": spw}
            res = run_tabular("lgbm_AFG_spw", "lgbm", "AF+G", X, d, sel, fin, seeds, params=params, write=False)
        rows.append({"model": "LightGBM (AF+G)", "weighting": name, **_summ(res, d, fin)})

    save_text(md_table(rows, [("model", "Model"), ("weighting", "Imbalance handling"),
                              ("f1", "TEST F1 @ VAL-tuned thr"), ("f1_half", "TEST F1 @ 0.5"),
                              ("pr_auc", "TEST PR-AUC")]), CFG.table_dir / "ablation_class_weight.md")
    save_json(rows, CFG.metric_dir / "ablation_class_weight.json")


# ---------------------------------------------------------------------------
# A3 - random vs temporal split
# ---------------------------------------------------------------------------


def random_split_ablation() -> None:
    d = get_data()
    X, _ = feature_matrix("AF+G")
    lgbm, sage = load_run("lgbm_AFG"), load_run("sage_AF")
    seeds = CFG.ablation_seeds
    out = {"lgbm_AFG": [], "sage_AF": []}
    for s in seeds:
        sel_r, fin_r = random_splits(d, seed=s)
        res = run_tabular("lgbm_AFG_random", "lgbm", "AF+G", X, d, sel_r, fin_r, [s], params=lgbm["params"],
                          write=False)
        out["lgbm_AFG"].append(res["runs"][0]["test"])
        gs = GraphSet(d, sel_r, fin_r, feature_index("AF"))
        res = run_gnn("sage_AF_random", "sage", "AF", d, sel_r, fin_r, gs, [s], sage["params"],
                      save_models=False, write=False)
        out["sage_AF"].append(res["runs"][0]["test"])
        del gs

    rows = []
    for key, run in [("lgbm_AFG", lgbm), ("sage_AF", sage)]:
        temporal = [r["test"] for r in run["runs"] if r["seed"] in seeds]
        rnd = out[key]
        row = {"model": LABELS[key]}
        for name, res in [("temporal", temporal), ("random", rnd)]:
            for m in ("f1", "pr_auc"):
                v = np.array([r[m] for r in res])
                row[f"{name}_{m}"] = pm(v.mean(), v.std())
        rows.append(row)
    save_text(md_table(rows, [("model", "Model"), ("temporal_f1", "F1, temporal split (honest)"),
                              ("random_f1", "F1, random split (leaky)"), ("temporal_pr_auc", "PR-AUC, temporal"),
                              ("random_pr_auc", "PR-AUC, random")]), CFG.table_dir / "ablation_random_split.md")
    save_json({"rows": rows, "random_runs": out}, CFG.metric_dir / "ablation_random_split.json")


# ---------------------------------------------------------------------------
# A4 - hybrid LightGBM + GraphSAGE embeddings
# ---------------------------------------------------------------------------


def hybrid_ablation() -> None:
    d = get_data()
    sel, fin = selection_split(d), final_split(d)
    gs = GraphSet(d, sel, fin, feature_index("AF"))
    params = load_run("lgbm_AF")["params"]
    y = d.y
    tests = []
    for s in CFG.ablation_seeds:
        m_sel, _, _ = load_gnn("sage_AF", s, "select")
        m_fin, _, _ = load_gnn("sage_AF", s, "final")
        h = m_sel.conv1.out_channels
        e_sel = np.zeros((d.n_nodes, h), dtype=np.float32)
        e_sel[gs.fit.node_ids] = G.embed(m_sel, gs.fit)
        e_sel[gs.val.node_ids] = G.embed(m_sel, gs.val)
        e_fin = np.zeros((d.n_nodes, h), dtype=np.float32)
        e_fin[gs.train.node_ids] = G.embed(m_fin, gs.train)
        e_fin[gs.test.node_ids] = G.embed(m_fin, gs.test)
        x_sel, x_fin = np.hstack([d.x, e_sel]), np.hstack([d.x, e_fin])

        val_prob, info = T.fit_select("lgbm", params, x_sel[sel.train_labels], y[sel.train_labels],
                                      x_sel[sel.eval_labels], y[sel.eval_labels], s)
        thr = best_f1_threshold(y[sel.eval_labels], val_prob)
        model = T.fit_final("lgbm", params, x_fin[fin.train_labels], y[fin.train_labels], s, info)
        nodes = np.flatnonzero(fin.eval_nodes)
        tests.append(evaluate_scores(d, fin, nodes, T.predict(model, x_fin[nodes]), thr))

    rows = []
    for key in ("lgbm_AF", "sage_AF"):
        res = [r["test"] for r in load_run(key)["runs"] if r["seed"] in CFG.ablation_seeds]
        rows.append({"model": LABELS[key], **{m: pm(np.mean([r[m] for r in res]), np.std([r[m] for r in res]))
                                              for m in ("f1", "precision", "recall", "pr_auc")}})
    rows.append({"model": "LightGBM (AF + GraphSAGE embeddings)",
                 **{m: pm(np.mean([r[m] for r in tests]), np.std([r[m] for r in tests]))
                    for m in ("f1", "precision", "recall", "pr_auc")}})
    save_text(md_table(rows, [("model", "Model"), ("f1", "TEST F1"), ("precision", "Precision"),
                              ("recall", "Recall"), ("pr_auc", "PR-AUC")]), CFG.table_dir / "ablation_hybrid.md")
    save_json({"rows": rows, "hybrid_runs": tests}, CFG.metric_dir / "ablation_hybrid.json")


# ---------------------------------------------------------------------------
# A5 - retraining with label delay
# ---------------------------------------------------------------------------


def retraining_ablation() -> None:
    d = get_data()
    fin = final_split(d)
    X, _ = feature_matrix("AF+G")
    run = load_run("lgbm_AFG")
    r0 = run["runs"][0]
    seed, thr, n_rounds = r0["seed"], r0["threshold"], r0["n_rounds"]
    steps = range(TEST_STEPS[0], TEST_STEPS[1] + 1)

    strategies = {}
    ids, prob = load_scores("lgbm_AFG", seed)
    full = np.zeros(d.n_nodes)
    full[ids] = prob
    strategies["static: trained once on steps 1-34"] = full
    for delay in sorted(CFG.label_delays, reverse=True):
        p = np.zeros(d.n_nodes)
        for t in steps:
            rows = d.labeled & (d.time <= t - 1 - delay)
            booster = T.lgbm_fit_rounds(run["params"], X[rows], d.y[rows], n_rounds, seed)
            m = d.time == t
            p[m] = booster.predict(X[m])
        name = f"retrain every step, labels {delay} steps late" if delay else "retrain every step, labels immediate"
        strategies[name] = p

    test_lab = np.flatnonzero(fin.eval_labels)
    y, t_lab = d.y[test_lab], d.time[test_lab]
    frames, rows = [], []
    for name, p in strategies.items():
        df = per_step(y, p[test_lab], t_lab, thr)
        df["strategy"] = name
        frames.append(df)
        pre, post = t_lab < DARK_MARKET_STEP, t_lab >= DARK_MARKET_STEP
        rows.append({"strategy": name, "f1": f"{at_threshold(y, p[test_lab], thr)['f1']:.3f}",
                     "pr_auc": f"{ranking(y, p[test_lab])['pr_auc']:.3f}",
                     "f1_pre": f"{at_threshold(y[pre], p[test_lab][pre], thr)['f1']:.3f}",
                     "f1_post": f"{at_threshold(y[post], p[test_lab][post], thr)['f1']:.3f}"})
    df = pd.concat(frames)
    df.to_csv(CFG.table_dir / "ablation_retraining_per_step.csv", index=False)
    save_text(md_table(rows, [("strategy", "Strategy (LightGBM AF+G)"), ("f1", "TEST F1"), ("pr_auc", "PR-AUC"),
                              ("f1_pre", f"F1 steps 35-{DARK_MARKET_STEP - 1}"),
                              ("f1_post", f"F1 steps {DARK_MARKET_STEP}-49")]),
              CFG.table_dir / "ablation_retraining.md")
    save_json(rows, CFG.metric_dir / "ablation_retraining.json")
    plots.retraining(df, CFG.fig_dir / "ablation_retraining.png")


# ---------------------------------------------------------------------------
# A6 - a fairer chance for the GNNs
#   (a) LightGBM was tuned with 30 random configurations; the main GNN grid had 4 with a fixed
#       learning rate. Here each GNN gets 30 too (the main grid + 26 random draws over learning
#       rate, width, dropout and weight decay), with up to 1000 epochs and patience 100.
#   (b) A1 showed that 10% of TEST rows have an aggregated feature more than 10 training std
#       away from the training mean. Trees ignore this; neural networks extrapolate. We clip or
#       rank-transform the inputs (fitted on training rows only) and retrain with the main settings.
#   Selection is still done on VAL only; TEST is scored once per seed, as everywhere else.
# ---------------------------------------------------------------------------

TRANSFORM_NAMES = {
    "clip": "clipped to the training range (0.1-99.9th percentile)",
    "rank": "rank-Gauss (quantile transform)",
}


def _hp_str(hp: dict) -> str:
    wd = hp.get("weight_decay", CFG.gnn_weight_decay)
    inputs = {"none": "standardised", "clip": "clipped", "rank": "rank-Gauss"}[hp.get("inputs", "none")]
    return f"{inputs} inputs, hidden {hp['hidden']}, lr {hp['lr']:g}, dropout {hp['dropout']:g}, weight decay {wd:g}"


def _search_configs() -> list[dict]:
    """The main grid first (so the wide search contains it), then distinct random draws."""
    configs = [{**hp, "weight_decay": CFG.gnn_weight_decay, "inputs": "none"} for hp in ParameterGrid(CFG.gnn_grid)]
    seen = {tuple(sorted(c.items())) for c in configs}
    rng = np.random.default_rng(0)
    for _ in range(10_000):
        if len(configs) >= CFG.gnn_search_trials:
            break
        hp = {k: v[int(rng.integers(len(v)))] for k, v in CFG.gnn_search_space.items()}
        key = tuple(sorted(hp.items()))
        if key not in seen:
            seen.add(key)
            configs.append(hp)
    return configs


def _search_path(arch: str):
    return CFG.metric_dir / f"ablation_gnn_search_{arch}.json"


def gnn_search(arch: str) -> None:
    d = get_data()
    sel, fin = selection_split(d), final_split(d)
    budget = {"max_epochs": CFG.gnn_search_max_epochs, "patience": CFG.gnn_search_patience}
    configs = _search_configs()
    trials = {}  # config index -> trial (configs are run grouped by input transform)
    if _search_path(arch).exists():  # resume an interrupted search (e.g. after an out-of-memory crash)
        prev = load_json(_search_path(arch))
        if not prev.get("done") and prev.get("budget") == budget and \
                all(0 <= t.get("index", -1) < len(configs) and configs[t["index"]] == t["hp"] for t in prev["trials"]):
            trials = {t["index"]: t for t in prev["trials"]}
            log(f"  resuming the {arch} search after {len(trials)} configurations")
    order = sorted(range(len(configs)), key=lambda i: ["none", "clip", "rank"].index(configs[i]["inputs"]))
    gs, gs_inputs = None, None
    for i in order:
        hp = configs[i]
        if i in trials:
            continue
        if gs_inputs != hp["inputs"]:  # one GraphSet per input transform, built when first needed
            gs = None
            gc.collect()
            gs, gs_inputs = GraphSet(d, sel, fin, feature_index("AF"), transform=hp["inputs"]), hp["inputs"]
        _, info = G.train(arch, hp, gs.fit, gs.val, seed=0, class_weight=GNN_CLASS_WEIGHT, **budget)
        trials[i] = {"index": i, "hp": hp, "val_pr_auc": info["val_pr_auc"], "best_epoch": info["best_epoch"]}
        log(f"  [{arch} search {len(trials)}/{len(configs)}] {_hp_str(hp)}: VAL PR-AUC={info['val_pr_auc']:.4f} "
            f"at epoch {info['best_epoch']}")
        save_json({"arch": arch, "budget": budget, "trials": [trials[k] for k in sorted(trials)], "done": False},
                  _search_path(arch))
    trials = [trials[k] for k in sorted(trials)]
    best = max(trials, key=lambda t: t["val_pr_auc"])
    log(f"[{arch}] chosen on VAL: {_hp_str(best['hp'])} (VAL PR-AUC={best['val_pr_auc']:.4f})")
    if gs_inputs != best["hp"]["inputs"]:
        gs = None
        gc.collect()
        gs = GraphSet(d, sel, fin, feature_index("AF"), transform=best["hp"]["inputs"])
    res = run_gnn(f"{arch}_AF_search", arch, "AF", d, sel, fin, gs, CFG.ablation_seeds, best["hp"],
                  save_models=False, write=False, train_kw=budget)
    save_json({"arch": arch, "budget": budget, "n_configs": len(trials), "best_hp": best["hp"],
               "best_val_pr_auc": best["val_pr_auc"], "trials": trials,
               "runs": [{k: v for k, v in r.items() if k != "history"} for r in res["runs"]], "done": True},
              _search_path(arch))
    del gs
    gc.collect()
    gnn_search_table()


def gnn_search_table() -> None:
    """Main grid vs the wide search, on the same seeds (CFG.ablation_seeds)."""
    seeds = CFG.ablation_seeds
    rows = []
    for arch in ("gcn", "sage"):
        p = _search_path(arch)
        if not p.exists() or not load_json(p).get("done"):
            continue
        s, key = load_json(p), f"{arch}_AF"
        main = load_run(key)
        tuning_path = CFG.metric_dir / "tuning" / f"{arch}.json"
        grid_val = max(t["val_pr_auc"] for t in load_json(tuning_path)["trials"]) if tuning_path.exists() else None
        for name, n, hp, val_ap, runs in [
                ("main grid, lr fixed at 0.01", len(ParameterGrid(CFG.gnn_grid)), main["params"], grid_val,
                 [r for r in main["runs"] if r["seed"] in seeds]),
                ("wide random search incl. the input transform, up to 1000 epochs", s["n_configs"], s["best_hp"], s["best_val_pr_auc"], s["runs"])]:
            f1 = [r["test"]["f1"] for r in runs]
            ap = [r["test"]["pr_auc"] for r in runs]
            rows.append({"model": LABELS[key], "search": name, "n": str(n), "hp": _hp_str(hp),
                         "val": "-" if val_ap is None else f"{val_ap:.3f}", "f1": pm(np.mean(f1), np.std(f1)),
                         "seeds": " / ".join(f"{v:.3f}" for v in f1), "pr_auc": pm(np.mean(ap), np.std(ap))})
    if not rows:
        return
    lgbm = [r for r in load_run("lgbm_AFG")["runs"] if r["seed"] in seeds]
    f1 = [r["test"]["f1"] for r in lgbm]
    ap = [r["test"]["pr_auc"] for r in lgbm]
    rows.append({"model": LABELS["lgbm_AFG"], "search": "random search (main)", "n": str(CFG.lgbm_trials),
                 "hp": "see the model card", "val": "-", "f1": pm(np.mean(f1), np.std(f1)),
                 "seeds": " / ".join(f"{v:.3f}" for v in f1), "pr_auc": pm(np.mean(ap), np.std(ap))})
    save_text(md_table(rows, [("model", "Model"), ("search", "Tuning"), ("n", "Configurations"),
                              ("hp", "Chosen on VAL"), ("val", "Best VAL PR-AUC"),
                              ("f1", f"TEST F1 ({len(seeds)} seeds)"), ("seeds", "F1 per seed"),
                              ("pr_auc", "TEST PR-AUC")]), CFG.table_dir / "ablation_gnn_search.md")


def _inputs_row(d, fin, model: str, inputs: str, res: dict) -> dict:
    """TEST metrics plus VAL PR-AUC: the VAL column shows whether VAL alone would pick the transform."""
    f1, ap, pre, post, val = [], [], [], [], []
    for r in res["runs"]:
        ids, prob = res["scores"][r["seed"]]
        lab = fin.eval_labels[ids]
        y, p, t = d.y[ids][lab], prob[lab], d.time[ids][lab]
        early = t < DARK_MARKET_STEP
        f1.append(at_threshold(y, p, r["threshold"])["f1"])
        ap.append(r["test"]["pr_auc"])
        pre.append(at_threshold(y[early], p[early], r["threshold"])["f1"])
        post.append(at_threshold(y[~early], p[~early], r["threshold"])["f1"])
        val.append(r["val_pr_auc"])
    return {"model": model, "inputs": inputs, "val_pr_auc": f"{np.mean(val):.3f}",
            "f1": pm(np.mean(f1), np.std(f1)), "seeds": " / ".join(f"{v:.3f}" for v in f1),
            "pr_auc": pm(np.mean(ap), np.std(ap)), "f1_pre": f"{np.mean(pre):.3f}", "f1_post": f"{np.mean(post):.3f}",
            "f1_mean": float(np.mean(f1))}


def gnn_inputs_ablation() -> None:
    d = get_data()
    sel, fin = selection_split(d), final_split(d)
    seeds = CFG.ablation_seeds
    rows = []
    json_path, md_path = CFG.metric_dir / "ablation_gnn_inputs.json", CFG.table_dir / "ablation_gnn_inputs.md"
    if json_path.exists() and not md_path.exists():  # an interrupted run: keep the finished models
        rows = load_json(json_path)
        log(f"  resuming after: {sorted({r['model'] for r in rows})}")
    for arch in ("mlp", "gcn", "sage"):
        key = f"{arch}_AF"
        if not run_path(key).exists() or any(r["model"] == LABELS[key] for r in rows):
            continue
        main = load_run(key)
        rows.append(_inputs_row(d, fin, LABELS[key], "standardised (main)", _subset(main, seeds)))
        for transform in CFG.input_transforms:
            gs = GraphSet(d, sel, fin, feature_index("AF"), transform=transform)
            res = run_gnn(f"{key}_{transform}", arch, "AF", d, sel, fin, gs, seeds, main["params"],
                          save_models=False, write=False)
            rows.append(_inputs_row(d, fin, LABELS[key], TRANSFORM_NAMES[transform], res))
            del gs, res
            gc.collect()
        save_json(rows, CFG.metric_dir / "ablation_gnn_inputs.json")  # after each model, in case of a crash
    save_text(md_table(rows, [("model", "Model"), ("inputs", "Inputs"), ("val_pr_auc", "VAL PR-AUC"),
                              ("f1", f"TEST F1 ({len(seeds)} seeds)"), ("seeds", "F1 per seed"),
                              ("pr_auc", "TEST PR-AUC"), ("f1_pre", f"F1 steps 35-{DARK_MARKET_STEP - 1}"),
                              ("f1_post", f"F1 steps {DARK_MARKET_STEP}-49")]),
              CFG.table_dir / "ablation_gnn_inputs.md")
    save_json(rows, CFG.metric_dir / "ablation_gnn_inputs.json")


PARTS = {
    "threshold": threshold_ablation,
    "class_weight": class_weight_ablation,
    "random_split": random_split_ablation,
    "hybrid": hybrid_ablation,
    "retraining": retraining_ablation,
    "gnn_inputs": gnn_inputs_ablation,
    "gnn_search_gcn": lambda: gnn_search("gcn"),
    "gnn_search_sage": lambda: gnn_search("sage"),
}


# Run only when named with --only: each search takes roughly 1-2 hours on a laptop CPU and needs
# about 3 GB of free memory. They were not run for the reported results.
OPTIONAL = {"gnn_search_gcn", "gnn_search_sage"}


def run(only=None) -> None:
    configure_torch(CFG.n_threads)
    for name, fn in PARTS.items():
        if (only and name not in only) or (not only and name in OPTIONAL):
            continue
        with timer(f"ablation {name}"):
            fn()
