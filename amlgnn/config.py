"""Central configuration: paths, seeds, temporal split and hyper-parameter grids.

Every knob that changes a result lives in this file, so an experiment can be
reproduced (or changed) in one place. `main.py --quick` calls `CFG.set_quick()`,
which shrinks the search spaces and writes to `results_quick/` so a smoke test
never overwrites the real results.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Data source
# ---------------------------------------------------------------------------
# Public mirror of the original Elliptic release (the same files PyTorch Geometric's
# EllipticBitcoinDataset downloads). Kaggle's "ellipticco/elliptic-data-set" holds
# identical CSVs; if you put those CSVs in data/raw/ they are used instead.
DATA_URL = "https://data.pyg.org/datasets/elliptic"
RAW_FILES = {
    # key: (file name, expected size of the .zip in bytes)
    "features": ("elliptic_txs_features.csv", 150_601_883),
    "edges": ("elliptic_txs_edgelist.csv", 1_690_631),
    "classes": ("elliptic_txs_classes.csv", 925_698),
}

# Published statistics of the dataset (Weber et al., 2019), checked after loading.
EXPECTED = {
    "n_nodes": 203_769,
    "n_edges": 234_355,
    "n_illicit": 4_545,
    "n_licit": 42_019,
    "n_steps": 49,
}
N_LOCAL = 93  # local features (time step itself is NOT used as a feature)
N_AGG = 72    # aggregated one-hop neighbourhood features

# ---------------------------------------------------------------------------
# Temporal split (inclusive ranges of time steps). Never use TEST for a decision.
# ---------------------------------------------------------------------------
FIT_STEPS = (1, 24)     # inner training set  (model selection only)
VAL_STEPS = (25, 34)    # inner validation    (hyper-parameters, epochs, threshold)
TRAIN_STEPS = (1, 34)   # final training set  (= FIT + VAL)
TEST_STEPS = (35, 49)   # final test set      (reported once)
DARK_MARKET_STEP = 43   # a large dark market was shut down here (Weber et al.)

# Recall levels at which we report "alert volume at fixed recall".
RECALL_LEVELS = (0.5, 0.6, 0.7, 0.8, 0.9)
HEADLINE_RECALL = 0.8

# Class weights for the neural networks' cross-entropy: [licit, illicit].
# 0.3 / 0.7 is the weighting used by Weber et al. (2019).
GNN_CLASS_WEIGHT = (0.3, 0.7)


@dataclass
class Settings:
    """Run-time settings. `set_quick()` turns this into a fast smoke-test config."""

    quick: bool = False
    seeds: list = field(default_factory=lambda: [0, 1, 2, 3, 4])
    ablation_seeds: list = field(default_factory=lambda: [0, 1, 2])
    n_threads: int = 8  # fixed thread count -> reproducible LightGBM / torch results

    # Logistic regression: inverse regularisation strengths tried on VAL
    logreg_C: tuple = (0.01, 0.1, 1.0, 10.0)
    # Random forest grid
    rf_trees: int = 500
    rf_grid: dict = field(default_factory=lambda: {
        "max_features": ["sqrt", 50],
        "class_weight": [None, "balanced_subsample"],
    })
    # LightGBM random search
    lgbm_trials: int = 30
    lgbm_max_rounds: int = 3000
    lgbm_early_stop: int = 100

    # Graph neural networks
    gnn_grid: dict = field(default_factory=lambda: {
        "hidden": [64, 128],
        "lr": [0.01],
        "dropout": [0.2, 0.5],
    })
    gnn_weight_decay: float = 5e-4
    gnn_max_epochs: int = 500
    gnn_patience: int = 50      # epochs without VAL improvement before stopping
    gnn_eval_every: int = 5     # evaluate on VAL every k epochs

    # Ablation A6 - a fairer chance for the GNNs.
    # (a) the same tuning budget as LightGBM: the main grid + random draws from this space,
    #     with a longer training budget (lr 0.001 needs more epochs). The input transform is one
    #     more hyper-parameter, so VAL - not TEST - decides whether robust inputs are used;
    gnn_search_trials: int = 30
    gnn_search_space: dict = field(default_factory=lambda: {
        "hidden": [32, 64, 128, 256],
        "lr": [0.001, 0.003, 0.01, 0.03],
        "dropout": [0.0, 0.2, 0.5],
        "weight_decay": [0.0, 5e-5, 5e-4],
        "inputs": ["none", "clip", "rank"],
    })
    gnn_search_max_epochs: int = 1000
    gnn_search_patience: int = 100
    # (b) robust input transforms against the feature drift found in A1
    input_transforms: tuple = ("clip", "rank")

    # Explainability / robustness
    n_explain_nodes: int = 3
    explainer_epochs: int = 200
    # Noise sigma = level x training std. The features are heavy-tailed (median IQR ~0.01 vs std ~1),
    # so even small levels move most transactions far outside their usual range.
    noise_levels: tuple = (0.0, 0.02, 0.05, 0.1, 0.3)
    edge_drop_levels: tuple = (0.0, 0.25, 0.5, 1.0)
    camouflage_levels: tuple = (0, 1, 3, 5)

    # Retraining experiment (C2/C3): label delays in time steps
    label_delays: tuple = (0, 5)

    @property
    def results_dir(self) -> Path:
        return ROOT / ("results_quick" if self.quick else "results")

    @property
    def fig_dir(self) -> Path:
        return self.results_dir / "figures"

    @property
    def table_dir(self) -> Path:
        return self.results_dir / "tables"

    @property
    def metric_dir(self) -> Path:
        return self.results_dir / "metrics"

    @property
    def score_dir(self) -> Path:
        return self.results_dir / "scores"

    @property
    def model_dir(self) -> Path:
        return self.results_dir / "models"

    def set_quick(self) -> None:
        """Tiny search spaces: the whole pipeline runs in a few minutes."""
        self.quick = True
        self.seeds = [0]
        self.ablation_seeds = [0]
        self.logreg_C = (0.1, 1.0)
        self.rf_trees = 100
        self.rf_grid = {"max_features": ["sqrt"], "class_weight": [None]}
        self.lgbm_trials = 3
        self.lgbm_max_rounds = 300
        self.lgbm_early_stop = 30
        self.gnn_grid = {"hidden": [64], "lr": [0.01], "dropout": [0.5]}
        self.gnn_max_epochs = 60
        self.gnn_patience = 30
        self.gnn_search_trials = 2
        self.gnn_search_max_epochs = 30
        self.gnn_search_patience = 15
        self.n_explain_nodes = 1
        self.explainer_epochs = 30
        self.noise_levels = (0.0, 0.1)
        self.edge_drop_levels = (0.0, 0.5)
        self.camouflage_levels = (0, 3)
        self.label_delays = (0,)

    def ensure_dirs(self) -> None:
        for d in (self.fig_dir, self.table_dir, self.metric_dir, self.score_dir, self.model_dir):
            d.mkdir(parents=True, exist_ok=True)


DATA_DIR = Path(os.environ.get("AML_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

CFG = Settings()
