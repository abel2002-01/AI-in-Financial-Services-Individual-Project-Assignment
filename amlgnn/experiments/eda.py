"""Step 1 - exploratory data analysis: what the graph and the labels look like."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import data as D
from .. import plots
from ..config import CFG, FIT_STEPS, TEST_STEPS, TRAIN_STEPS, VAL_STEPS
from ..split import steps_mask
from ..utils import log, md_table, save_json, save_text
from .common import get_data


def run() -> dict:
    d = get_data()
    summary = D.summary(d)

    # per-time-step counts
    src = d.edge_index[0]
    edges_per_step = np.bincount(d.time[src], minlength=50)
    rows = []
    for t in range(1, 50):
        m = d.time == t
        rows.append({"time_step": t, "n_nodes": int(m.sum()), "illicit": int((m & (d.y == 1)).sum()),
                     "licit": int((m & (d.y == 0)).sum()), "unknown": int((m & (d.y == -1)).sum()),
                     "n_edges": int(edges_per_step[t])})
    df = pd.DataFrame(rows)
    df.to_csv(CFG.table_dir / "per_step_counts.csv", index=False)

    # split summary
    split_rows = []
    for name, steps, use in [("FIT", FIT_STEPS, "fit candidates"), ("VAL", VAL_STEPS, "choose params / threshold"),
                             ("TRAIN", TRAIN_STEPS, "refit final model"), ("TEST", TEST_STEPS, "report once")]:
        m = steps_mask(d.time, steps)
        ill, lic = int((m & (d.y == 1)).sum()), int((m & (d.y == 0)).sum())
        split_rows.append({"split": name, "steps": f"{steps[0]}-{steps[1]}", "use": use, "nodes": f"{int(m.sum()):,}",
                           "illicit": f"{ill:,}", "licit": f"{lic:,}",
                           "illicit_share": f"{100 * ill / (ill + lic):.1f}%"})
    save_text(md_table(split_rows, [("split", "Split"), ("steps", "Time steps"), ("use", "Used to"),
                                    ("nodes", "Transactions"), ("illicit", "Illicit"), ("licit", "Licit"),
                                    ("illicit_share", "Illicit share of labelled")]),
              CFG.table_dir / "split_summary.md")

    # degree by class (undirected neighbour count)
    deg = np.bincount(d.edge_index.ravel(), minlength=d.n_nodes)
    deg_by_class = {"licit": np.maximum(deg[d.y == 0], 1), "illicit": np.maximum(deg[d.y == 1], 1)}
    summary.update({
        "splits": split_rows,
        "mean_degree": float(deg.mean()),
        "median_degree_licit": float(np.median(deg[d.y == 0])),
        "median_degree_illicit": float(np.median(deg[d.y == 1])),
        "share_degree1_licit": float((deg[d.y == 0] <= 1).mean()),
        "share_degree1_illicit": float((deg[d.y == 1] <= 1).mean()),
        "illicit_share_by_step": {int(r["time_step"]): r["illicit"] / max(r["illicit"] + r["licit"], 1) for r in rows},
    })
    save_json(summary, CFG.metric_dir / "dataset.json")

    plots.class_counts(df, CFG.fig_dir / "eda_class_counts.png")
    plots.degree_ecdf(deg_by_class, CFG.fig_dir / "eda_degree_ecdf.png")
    log(f"EDA: {summary['nodes']:,} nodes, {summary['edges']:,} edges, {summary['illicit']:,} illicit, "
        f"{summary['licit']:,} licit, {summary['unknown']:,} unknown")
    return summary
