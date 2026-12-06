"""Download, load and sanity-check the Elliptic Bitcoin dataset.

The dataset (Weber et al., 2019) is a graph of Bitcoin transactions:

* elliptic_txs_features.csv  - no header. Column 0 = txId, column 1 = time step
  (1..49, about two weeks apart), columns 2..94 = 93 "local" features of the
  transaction, columns 95..166 = 72 "aggregated" features that summarise the
  transaction's one-hop neighbours. All features are anonymised.
* elliptic_txs_classes.csv   - txId, class with "1" = illicit, "2" = licit,
  "unknown" = no label.
* elliptic_txs_edgelist.csv  - txId1, txId2: Bitcoin flowed from txId1 to txId2.

`load()` turns the three files into NumPy arrays (one row per transaction, edges
as row indices) and caches them in data/processed/elliptic.npz.
"""
from __future__ import annotations

import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_URL, EXPECTED, N_AGG, N_LOCAL, PROCESSED_DIR, RAW_DIR, RAW_FILES
from .utils import log

CACHE_FILE = PROCESSED_DIR / "elliptic.npz"
LABEL_ILLICIT, LABEL_LICIT, LABEL_UNKNOWN = 1, 0, -1


@dataclass
class EllipticData:
    """The whole dataset as NumPy arrays (row i = transaction i)."""

    x: np.ndarray           # [N, 165] float32: 93 local + 72 aggregated features
    y: np.ndarray           # [N] int8: 1 illicit, 0 licit, -1 unknown
    time: np.ndarray        # [N] int16: time step 1..49
    tx_id: np.ndarray       # [N] int64: original Elliptic transaction id
    edge_index: np.ndarray  # [2, E] int64: row indices, money flows edge_index[0] -> edge_index[1]

    @property
    def n_nodes(self) -> int:
        return int(self.x.shape[0])

    @property
    def n_edges(self) -> int:
        return int(self.edge_index.shape[1])

    @property
    def labeled(self) -> np.ndarray:
        return self.y >= 0

    @property
    def feature_names(self) -> list[str]:
        return [f"local_{i}" for i in range(1, N_LOCAL + 1)] + [f"agg_{i}" for i in range(1, N_AGG + 1)]

    @property
    def local_idx(self) -> np.ndarray:
        return np.arange(N_LOCAL)

    def index_of(self, tx_id: int) -> int:
        """Row index of an original Elliptic transaction id."""
        hits = np.flatnonzero(self.tx_id == tx_id)
        if hits.size == 0:
            raise KeyError(f"txId {tx_id} not in dataset")
        return int(hits[0])


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def _raw_path(key: str) -> Path:
    """Prefer an extracted CSV (e.g. from Kaggle); otherwise the downloaded .zip."""
    name, _ = RAW_FILES[key]
    csv = RAW_DIR / name
    return csv if csv.exists() else RAW_DIR / f"{name}.zip"


def download(force: bool = False) -> None:
    """Download the three zipped CSVs (~153 MB in total) into data/raw/."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for key, (name, size) in RAW_FILES.items():
        csv, zpath = RAW_DIR / name, RAW_DIR / f"{name}.zip"
        if not force and csv.exists():
            log(f"{name}: found extracted CSV, skipping download")
            continue
        if not force and zpath.exists() and zpath.stat().st_size == size:
            log(f"{name}.zip: already downloaded")
            continue
        url = f"{DATA_URL}/{name}.zip"
        log(f"downloading {url} ({size / 1e6:.1f} MB)")
        urllib.request.urlretrieve(url, zpath)
        got = zpath.stat().st_size
        if got != size:
            raise IOError(f"{zpath} has {got} bytes, expected {size}. Delete it and retry.")
        with zipfile.ZipFile(zpath) as zf:  # integrity check of the archive
            bad = zf.testzip()
            if bad is not None:
                raise IOError(f"corrupt member {bad} in {zpath}")
    log("raw data ready in " + str(RAW_DIR))


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
def _read_raw() -> EllipticData:
    feat_path, cls_path, edge_path = _raw_path("features"), _raw_path("classes"), _raw_path("edges")
    for p in (feat_path, cls_path, edge_path):
        if not p.exists():
            raise FileNotFoundError(f"{p} missing - run `python main.py download` first")

    log(f"reading {feat_path.name} (this takes ~30-60 s the first time)")
    dtypes = {0: np.int64, 1: np.int16} | {c: np.float32 for c in range(2, 2 + N_LOCAL + N_AGG)}
    feats = pd.read_csv(feat_path, header=None, dtype=dtypes)
    if feats.shape[1] != 2 + N_LOCAL + N_AGG:
        raise ValueError(f"expected {2 + N_LOCAL + N_AGG} columns, got {feats.shape[1]}")
    tx_id = feats[0].to_numpy(np.int64)
    time = feats[1].to_numpy(np.int16)
    x = feats.iloc[:, 2:].to_numpy(np.float32)  # time step (column 1) is NOT a feature
    del feats

    # Labels: join on txId (never rely on row order between files).
    classes = pd.read_csv(cls_path, dtype={"txId": np.int64, "class": str})
    mapping = {"1": LABEL_ILLICIT, "2": LABEL_LICIT, "unknown": LABEL_UNKNOWN}
    lab = classes.set_index("txId")["class"].map(mapping)
    if lab.isna().any():
        raise ValueError("unexpected class values: " + str(classes["class"].unique()))
    y = lab.reindex(tx_id).to_numpy()
    if np.isnan(y.astype(float)).any():
        raise ValueError("some transactions have no class row")
    y = y.astype(np.int8)

    # Edges: translate txIds to row indices.
    edges = pd.read_csv(edge_path, dtype=np.int64)
    pos = pd.Index(tx_id)
    src = pos.get_indexer(edges["txId1"].to_numpy())
    dst = pos.get_indexer(edges["txId2"].to_numpy())
    if (src < 0).any() or (dst < 0).any():
        raise ValueError("edge list references unknown transactions")
    edge_index = np.vstack([src, dst]).astype(np.int64)

    return EllipticData(x=x, y=y, time=time, tx_id=tx_id, edge_index=edge_index)


def check(data: EllipticData) -> None:
    """Assert the dataset matches its published statistics."""
    stats = {
        "n_nodes": data.n_nodes,
        "n_edges": data.n_edges,
        "n_illicit": int((data.y == LABEL_ILLICIT).sum()),
        "n_licit": int((data.y == LABEL_LICIT).sum()),
        "n_steps": int(np.unique(data.time).size),
    }
    for k, v in EXPECTED.items():
        if stats[k] != v:
            raise ValueError(f"dataset check failed: {k} = {stats[k]}, expected {v}")
    src, dst = data.edge_index
    if not np.all(data.time[src] == data.time[dst]):
        raise ValueError("found an edge between different time steps")


def load(use_cache: bool = True) -> EllipticData:
    """Load the dataset (from the .npz cache when available)."""
    if use_cache and CACHE_FILE.exists():
        z = np.load(CACHE_FILE)
        data = EllipticData(x=z["x"], y=z["y"], time=z["time"], tx_id=z["tx_id"], edge_index=z["edge_index"])
    else:
        data = _read_raw()
        check(data)
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(CACHE_FILE, x=data.x, y=data.y, time=data.time, tx_id=data.tx_id, edge_index=data.edge_index)
        log(f"cached arrays to {CACHE_FILE}")
    return data


def summary(data: EllipticData) -> dict:
    """Headline numbers used in the README / report."""
    lab = data.labeled
    return {
        "nodes": data.n_nodes,
        "edges": data.n_edges,
        "time_steps": int(np.unique(data.time).size),
        "illicit": int((data.y == 1).sum()),
        "licit": int((data.y == 0).sum()),
        "unknown": int((data.y == -1).sum()),
        "illicit_share_of_labeled": float((data.y[lab] == 1).mean()),
        "features_used": int(data.x.shape[1]),
    }
