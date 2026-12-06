"""Tabular baselines: logistic regression, random forest and LightGBM.

All three follow the same protocol (see experiments/common.py):
  tune(...)          choose hyper-parameters on FIT -> VAL (seed 0)
  fit_select(...)    fit on FIT with the chosen params, return VAL probabilities
                     (+ the number of boosting rounds for LightGBM)
  fit_final(...)     refit on TRAIN (steps 1-34)
  predict(...)       illicit probability for any feature matrix
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import CFG
from .utils import log

# ---------------------------------------------------------------------------
# Logistic regression (linear, the simplest honest baseline)
# ---------------------------------------------------------------------------


def _logreg(C: float, seed: int):
    return make_pipeline(
        StandardScaler(),  # fitted on the training rows only, inside the pipeline
        LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=seed),
    )


def tune_logreg(Xf, yf, Xv, yv, seed=0) -> dict:
    best = None
    for C in CFG.logreg_C:
        m = _logreg(C, seed).fit(Xf, yf)
        ap = average_precision_score(yv, m.predict_proba(Xv)[:, 1])
        log(f"  logreg C={C}: VAL PR-AUC={ap:.4f}")
        if best is None or ap > best[0]:
            best = (ap, {"C": C})
    return best[1]


# ---------------------------------------------------------------------------
# Random forest (the strongest model in Weber et al., 2019)
# ---------------------------------------------------------------------------


def _rf(params: dict, seed: int):
    return RandomForestClassifier(
        n_estimators=CFG.rf_trees, n_jobs=CFG.n_threads, random_state=seed, **params
    )


def tune_rf(Xf, yf, Xv, yv, seed=0) -> dict:
    best = None
    for params in ParameterGrid(CFG.rf_grid):
        m = _rf(params, seed).fit(Xf, yf)
        ap = average_precision_score(yv, m.predict_proba(Xv)[:, 1])
        log(f"  rf {params}: VAL PR-AUC={ap:.4f}")
        if best is None or ap > best[0]:
            best = (ap, params)
    return best[1]


# ---------------------------------------------------------------------------
# LightGBM (gradient-boosted trees, the "well-tuned GBM")
# ---------------------------------------------------------------------------
LGBM_BASE = {
    "objective": "binary",
    "metric": "average_precision",  # PR-AUC on VAL drives early stopping
    "verbosity": -1,
    "deterministic": True,
    "force_row_wise": True,
    "bagging_freq": 1,
}


def _lgbm_params(params: dict, seed: int) -> dict:
    return {**LGBM_BASE, **params, "seed": seed, "num_threads": CFG.n_threads}


def _dataset(X, y, reference=None):
    return lgb.Dataset(X, label=y, reference=reference, params={"feature_pre_filter": False}, free_raw_data=False)


def sample_lgbm_params(rng: np.random.Generator, pos_weight: float) -> dict:
    """One random configuration from the search space."""
    return {
        "num_leaves": int(rng.choice([15, 31, 63, 127])),
        "learning_rate": float(rng.choice([0.02, 0.05, 0.1])),
        "min_child_samples": int(rng.choice([10, 20, 50, 100])),
        "feature_fraction": float(rng.choice([0.3, 0.5, 0.8])),
        "bagging_fraction": float(rng.choice([0.7, 0.9, 1.0])),
        "lambda_l2": float(rng.choice([0.0, 1.0, 10.0])),
        # 1 = no re-weighting; pos_weight = n_licit / n_illicit (fully balanced)
        "scale_pos_weight": float(rng.choice([1.0, 3.0, round(pos_weight, 2)])),
    }


def lgbm_fit_early_stop(params: dict, Xf, yf, Xv, yv, seed: int):
    """Train on FIT, stop when VAL PR-AUC stops improving. Returns (booster, VAL PR-AUC)."""
    dtrain = _dataset(Xf, yf)
    dval = _dataset(Xv, yv, reference=dtrain)
    booster = lgb.train(
        _lgbm_params(params, seed),
        dtrain,
        num_boost_round=CFG.lgbm_max_rounds,
        valid_sets=[dval],
        valid_names=["val"],
        callbacks=[lgb.early_stopping(CFG.lgbm_early_stop, verbose=False)],
    )
    return booster, float(booster.best_score["val"]["average_precision"])


def tune_lgbm(Xf, yf, Xv, yv, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    pos_weight = float((yf == 0).sum() / max((yf == 1).sum(), 1))
    best = None
    for trial in range(CFG.lgbm_trials):
        params = sample_lgbm_params(rng, pos_weight)
        booster, ap = lgbm_fit_early_stop(params, Xf, yf, Xv, yv, seed)
        log(f"  lgbm trial {trial + 1}/{CFG.lgbm_trials}: VAL PR-AUC={ap:.4f} rounds={booster.best_iteration}")
        if best is None or ap > best[0]:
            best = (ap, params)
    return best[1]


def lgbm_fit_rounds(params: dict, X, y, n_rounds: int, seed: int):
    return lgb.train(_lgbm_params(params, seed), _dataset(X, y), num_boost_round=n_rounds)


# ---------------------------------------------------------------------------
# Uniform interface used by the experiments
# ---------------------------------------------------------------------------


def tune(kind: str, Xf, yf, Xv, yv, seed=0) -> dict:
    return {"logreg": tune_logreg, "rf": tune_rf, "lgbm": tune_lgbm}[kind](Xf, yf, Xv, yv, seed)


def fit_select(kind: str, params: dict, Xf, yf, Xv, yv, seed: int):
    """Fit on FIT, return (VAL probabilities, info). info['n_rounds'] for LightGBM."""
    if kind == "lgbm":
        booster, ap = lgbm_fit_early_stop(params, Xf, yf, Xv, yv, seed)
        prob = booster.predict(Xv, num_iteration=booster.best_iteration)
        return prob, {"n_rounds": int(booster.best_iteration), "val_pr_auc": ap}
    model = (_logreg(params["C"], seed) if kind == "logreg" else _rf(params, seed)).fit(Xf, yf)
    prob = model.predict_proba(Xv)[:, 1]
    return prob, {"val_pr_auc": float(average_precision_score(yv, prob))}


def fit_final(kind: str, params: dict, X, y, seed: int, info: dict):
    if kind == "lgbm":
        return lgbm_fit_rounds(params, X, y, info["n_rounds"], seed)
    if kind == "logreg":
        return _logreg(params["C"], seed).fit(X, y)
    return _rf(params, seed).fit(X, y)


def predict(model, X) -> np.ndarray:
    if isinstance(model, lgb.Booster):
        return model.predict(X)
    return model.predict_proba(X)[:, 1]
