"""All figures. Static PNGs for the README/report.

Style rules (kept consistent on purpose):
* every model keeps ONE colour in every figure (LightGBM blue, GraphSAGE orange,
  GCN aqua); at most three coloured series per panel - other models live in tables
* one y-axis per panel (two measures -> two panels, never a dual axis)
* thin marks, solid hairline grid, legends whenever there are 2+ series
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#b5b5b5"
MODEL_COLORS = {"lgbm_AFG": SLOTS[0], "sage_AF": SLOTS[1], "gcn_AF": SLOTS[2]}
CLASS_COLORS = {"licit": SLOTS[0], "illicit": SLOTS[1], "unknown": NEUTRAL}
BLUE_RAMP = {"light": "#84b9f3", "mid": "#257de0", "dark": "#0f4a96"}


def setup() -> None:
    import logging

    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "font.size": 9,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK2,
        "axes.titlesize": 10,
        "axes.titlecolor": INK,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 1.8,
        "lines.solid_capstyle": "round",
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
    })


def _save(fig, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _vline(ax, x, text, ymax_frac=0.95):
    ax.axvline(x, color=INK2, lw=0.8, zorder=1)
    ax.text(x, ax.get_ylim()[1] * ymax_frac, f" {text}", color=INK2, fontsize=7.5, va="top", ha="left")


# ---------------------------------------------------------------------------
# EDA
# ---------------------------------------------------------------------------


def class_counts(df, path, split_bounds=(24.5, 34.5), dark_market=43):
    """df: time_step, illicit, licit, unknown. Two panels: counts and illicit share."""
    setup()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 4.2), sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
    t = df["time_step"].to_numpy()
    a1.bar(t, df["licit"], width=0.7, color=CLASS_COLORS["licit"], label="licit", edgecolor="white", linewidth=0.6)
    a1.bar(t, df["illicit"], width=0.7, bottom=df["licit"], color=CLASS_COLORS["illicit"], label="illicit",
           edgecolor="white", linewidth=0.6)
    a1.set_ylim(0, (df["licit"] + df["illicit"]).max() * 1.32)
    a1.set_ylabel("labelled transactions")
    a1.set_title("Labelled transactions per time step (unknown-label ones not shown)")
    a1.legend(loc="upper left", ncol=2)
    share = df["illicit"] / (df["illicit"] + df["licit"])
    a2.plot(t, share * 100, color=CLASS_COLORS["illicit"], marker="o", ms=3.5)
    a2.set_ylabel("illicit share (%)")
    a2.set_xlabel("time step (~2 weeks each)")
    for ax in (a1, a2):
        ax.set_xlim(0.3, 49.7)
    labels = ["FIT | VAL", "TRAIN | TEST"]
    for b, lab in zip(split_bounds, labels):
        _vline(a1, b, lab)
    _vline(a2, dark_market, "dark market shut down")
    a2.axvline(split_bounds[1], color=INK2, lw=0.8)
    _save(fig, path)


def degree_ecdf(deg_by_class: dict, path):
    """ECDF of the undirected degree for licit vs illicit transactions."""
    setup()
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    for cls in ("licit", "illicit"):
        d = np.sort(deg_by_class[cls])
        ax.step(d, np.arange(1, d.size + 1) / d.size, where="post", color=CLASS_COLORS[cls], label=cls)
    ax.set_xscale("log")
    ax.set_xlabel("number of neighbours (log scale)")
    ax.set_ylabel("share of transactions ≤ x")
    ax.set_title("Neighbour count by class")
    ax.legend(loc="lower right")
    _save(fig, path)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


def f1_bars(rows: list[dict], path, highlight=("lgbm_AFG", "sage_AF")):
    """rows: key, label, f1_mean, f1_std. Horizontal bars, headline models in colour."""
    setup()
    rows = sorted(rows, key=lambda r: r["f1_mean"])
    fig, ax = plt.subplots(figsize=(5.6, 0.32 * len(rows) + 0.8))
    y = np.arange(len(rows))
    colors = [MODEL_COLORS.get(r["key"], NEUTRAL) if r["key"] in highlight else NEUTRAL for r in rows]
    ax.barh(y, [r["f1_mean"] for r in rows], height=0.55, color=colors, xerr=[r["f1_std"] for r in rows],
            error_kw={"ecolor": INK, "elinewidth": 0.8, "capsize": 2})
    for yi, r in zip(y, rows):
        ax.text(r["f1_mean"] + r["f1_std"] + 0.01, yi, f"{r['f1_mean']:.3f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y, [r["label"] for r in rows])
    ax.set_xlim(0, 1)
    ax.set_xlabel("illicit F1 on TEST (time steps 35-49), mean ± std over seeds")
    ax.grid(axis="y", visible=False)
    ax.set_title("Illicit-class F1 by model")
    _save(fig, path)


def per_step(counts, curves: dict, path, dark_market=43):
    """counts: time_step, n_illicit. curves: label -> (color, df[time_step, f1])."""
    setup()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 4.0), sharex=True, gridspec_kw={"height_ratios": [1, 1.8]})
    a1.bar(counts["time_step"], counts["n_illicit"], width=0.6, color=NEUTRAL)
    a1.set_ylabel("illicit\ntransactions")
    a1.set_title("Test period: illicit volume (top) and illicit F1 per time step (bottom)")
    for label, (color, df) in curves.items():
        a2.plot(df["time_step"], df["f1"], color=color, marker="o", ms=4, label=label,
                markeredgecolor="white", markeredgewidth=1.0)
    a2.set_ylim(-0.02, 1.02)
    a2.set_ylabel("illicit F1")
    a2.set_xlabel("time step")
    a2.legend(loc="center right")
    for ax in (a1, a2):
        ax.axvline(dark_market - 0.5, color=INK2, lw=0.8)
    a1.text(dark_market - 0.4, a1.get_ylim()[1] * 0.95, "dark market\nshut down", fontsize=7.5, color=INK2, va="top")
    a2.set_xticks(counts["time_step"])
    _save(fig, path)


def report_panel(rows: list[dict], curves: dict, path, dark_market=43,
                 highlight=("lgbm_AFG", "sage_AF", "gcn_AF")):
    """Compact two-panel figure for the 4-page report.

    rows: key, label, f1_mean, f1_std (left: F1 by model).
    curves: label -> (color, df[time_step, f1]) (right: F1 per test time step).
    """
    setup()
    rows = sorted(rows, key=lambda r: r["f1_mean"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.45), gridspec_kw={"width_ratios": [1, 1.2], "wspace": 0.55})
    y = np.arange(len(rows))
    colors = [MODEL_COLORS.get(r["key"], NEUTRAL) if r["key"] in highlight else NEUTRAL for r in rows]
    a1.barh(y, [r["f1_mean"] for r in rows], height=0.6, color=colors, xerr=[r["f1_std"] for r in rows],
            error_kw={"ecolor": INK, "elinewidth": 0.8, "capsize": 2})
    for yi, r in zip(y, rows):
        a1.text(r["f1_mean"] + r["f1_std"] + 0.015, yi, f"{r['f1_mean']:.2f}", va="center", fontsize=7, color=INK)
    a1.set_yticks(y, [r["label"] for r in rows], fontsize=7.5)
    a1.set_xlim(0, 1)
    a1.set_xlabel("illicit F1, TEST steps 35-49 (mean ± std)", fontsize=7.5)
    a1.grid(axis="y", visible=False)
    a1.set_title("(a) Illicit F1 by model", fontsize=9)

    for label, (color, df) in curves.items():
        a2.plot(df["time_step"], df["f1"], color=color, marker="o", ms=3.5, lw=1.5, label=label,
                markeredgecolor="white", markeredgewidth=0.8)
    a2.set_ylim(-0.03, 1.03)
    a2.set_xlabel("test time step", fontsize=7.5)
    a2.set_ylabel("illicit F1", fontsize=7.5)
    a2.axvline(dark_market - 0.5, color=INK2, lw=0.8)
    a2.text(dark_market - 0.3, 1.0, "dark market\nshut down", fontsize=7, color=INK2, va="top")
    a2.set_xticks(range(35, 50, 2))
    a2.legend(loc="center right", fontsize=7)  # the post-shutdown area is empty: no line hides behind it
    a2.set_title("(b) F1 per time step: every model fails after step 43", fontsize=9)
    _save(fig, path)


def pr_curves(curves: dict, path):
    """curves: label -> (color, y_true, prob)."""
    setup()
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    for label, (color, y, p) in curves.items():
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, color=color, label=label)
    ax.set_xlabel("recall (share of illicit caught)")
    ax.set_ylabel("precision (share of alerts that are illicit)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision-recall on TEST")
    ax.legend(loc="lower left")
    _save(fig, path)


def alerts_curves(curves: dict, path):
    """curves: label -> (color, recalls, alerts_labeled, alerts_all)."""
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharex=True)
    from matplotlib.ticker import FuncFormatter

    for label, (color, r, lab, allv) in curves.items():
        axes[0].plot(r, lab, color=color, marker="o", ms=3.5, label=label)
        axes[1].plot(r, allv, color=color, marker="o", ms=3.5, label=label)
    axes[0].set_title("Alerts among labelled test transactions")
    axes[1].set_title("Alerts among ALL test transactions")
    fmt = FuncFormatter(lambda v, _: f"{v:,.0f}")
    for ax in axes:
        ax.set_xlabel("required recall (share of illicit caught)")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(fmt)
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if str(int(v))[0] in "25" else ""))
    axes[0].set_ylabel("alerts to review (log scale)")
    axes[0].legend(loc="upper left")
    _save(fig, path)


def training_curves(histories: dict, path):
    """histories: label -> (color, history list of {epoch, val_pr_auc}). One panel per model."""
    setup()
    n = len(histories)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (label, (color, hist)) in zip(axes, histories.items()):
        e = [h["epoch"] for h in hist]
        v = [h["val_pr_auc"] for h in hist]
        ax.plot(e, v, color=color)
        best = int(np.argmax(v))
        ax.plot(e[best], v[best], "o", color=color, ms=5, markeredgecolor="white", markeredgewidth=1)
        ax.text(0.97, 0.05, f"best epoch {e[best]}\nVAL PR-AUC {v[best]:.3f}", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=7.5, color=INK2)
        ax.set_title(label)
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("VAL PR-AUC")
    _save(fig, path)


def shap_bar(names: list[str], values: np.ndarray, path, top: int = 15):
    setup()
    order = np.argsort(values)[::-1][:top][::-1]
    fig, ax = plt.subplots(figsize=(5.2, 0.24 * top + 0.8))
    ax.barh(np.arange(order.size), values[order], height=0.55, color=MODEL_COLORS["lgbm_AFG"])
    ax.set_yticks(np.arange(order.size), [names[i] for i in order], fontsize=7.5)
    ax.set_xlabel("mean |SHAP value| on TEST (log-odds)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"LightGBM (AF+G): top {top} features")
    _save(fig, path)


def ego_graph(info: dict, labels: np.ndarray, tx_ids: np.ndarray, path, title: str):
    """Draw a GNNExplainer result: node colour = class, edge width = importance."""
    import networkx as nx

    setup()
    ei, mask, centre = info["edge_index"], info["edge_mask"], info["centre"]
    g = nx.Graph()
    g.add_nodes_from(range(len(labels)))
    weights = {}
    for (u, v), w in zip(ei.T.tolist(), mask.tolist()):
        key = (min(u, v), max(u, v))
        weights[key] = max(weights.get(key, 0.0), w)
    g.add_edges_from(weights)
    pos = nx.spring_layout(g, seed=0, k=0.9 / np.sqrt(max(len(labels), 1)))
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.axis("off")
    wmax = max(weights.values()) if weights else 1.0
    for (u, v), w in weights.items():
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color=INK, alpha=0.15 + 0.75 * w / wmax,
                lw=0.5 + 3.0 * w / wmax, zorder=1)
    cls_name = {1: "illicit", 0: "licit", -1: "unknown"}
    for cls in (-1, 0, 1):
        nodes = [i for i in range(len(labels)) if labels[i] == cls and i != centre]
        if nodes:
            ax.scatter([pos[i][0] for i in nodes], [pos[i][1] for i in nodes], s=40,
                       color=CLASS_COLORS[cls_name[cls]], edgecolor="white", linewidth=1.0, zorder=2,
                       label=cls_name[cls])
    ax.scatter([pos[centre][0]], [pos[centre][1]], s=180, color=CLASS_COLORS[cls_name[int(labels[centre])]],
               edgecolor=INK, linewidth=1.6, zorder=3, label="explained transaction")
    ax.set_title(title, fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), fontsize=7, ncol=4, handletextpad=0.3,
              columnspacing=1.0)
    _save(fig, path)


def robustness(df, path):
    """df: test, level, model_label, color, f1. One panel per perturbation."""
    setup()
    tests = list(dict.fromkeys(df["test"]))
    xlabels = {"feature noise": "noise level (× training std)", "edge dropping": "share of test edges removed",
               "camouflage": "fake edges added per illicit tx"}
    fig, axes = plt.subplots(1, len(tests), figsize=(2.6 * len(tests), 2.5), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, test in zip(axes, tests):
        sub = df[df["test"] == test]
        for label in dict.fromkeys(sub["model_label"]):
            s = sub[sub["model_label"] == label]
            ax.plot(s["level"], s["f1"], color=s["color"].iloc[0], marker="o", ms=4, label=label,
                    markeredgecolor="white", markeredgewidth=1)
        ax.set_title(test)
        ax.set_xlabel(xlabels.get(test, "level"))
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("illicit F1 on TEST")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.08))
    _save(fig, path)


def retraining(df, path, dark_market=43):
    """df: time_step, strategy, f1 (strategies ordered by data freshness)."""
    setup()
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    colors = [BLUE_RAMP["light"], BLUE_RAMP["mid"], BLUE_RAMP["dark"]]
    for color, strat in zip(colors, dict.fromkeys(df["strategy"])):
        s = df[df["strategy"] == strat]
        ax.plot(s["time_step"], s["f1"], color=color, marker="o", ms=4, label=strat,
                markeredgecolor="white", markeredgewidth=1)
    ax.axvline(dark_market - 0.5, color=INK2, lw=0.8)
    ax.text(dark_market - 0.4, 0.98, "dark market\nshut down", fontsize=7.5, color=INK2, va="top")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("time step")
    ax.set_ylabel("illicit F1")
    ax.set_title("LightGBM (AF+G): static model vs retraining as labels arrive")
    ax.legend(loc="lower left")
    _save(fig, path)
