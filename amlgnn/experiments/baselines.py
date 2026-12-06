"""Step 2 - simple, honest baselines on the temporal split.

logreg_AF  logistic regression on all 165 features
rf_AF      random forest on all features (Weber et al.'s strongest model)
lgbm_LF    LightGBM on the 93 local features only
lgbm_AF    LightGBM on all 165 features
lgbm_AFG   LightGBM on all features + our graph features  <- "graph-features GBM"
"""
from __future__ import annotations

from ..config import CFG
from ..split import final_split, selection_split
from ..utils import timer
from .common import feature_matrix, get_data, run_tabular

SPECS = [
    ("logreg_AF", "logreg", "AF"),
    ("rf_AF", "rf", "AF"),
    ("lgbm_LF", "lgbm", "LF"),
    ("lgbm_AF", "lgbm", "AF"),
    ("lgbm_AFG", "lgbm", "AF+G"),
]


def run(only=None) -> None:
    d = get_data()
    sel, fin = selection_split(d), final_split(d)
    for key, kind, feats in SPECS:
        if only and key not in only:
            continue
        X, _ = feature_matrix(feats)
        with timer(f"baseline {key} ({X.shape[1]} features)"):
            run_tabular(key, kind, feats, X, d, sel, fin, CFG.seeds, save_model=(kind == "lgbm"))
