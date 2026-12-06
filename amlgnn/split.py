"""Temporal (and, for the leakage ablation only, random) splits.

Why temporal? A bank trains on the past and scores the future. On this graph a
random split also leaks: test transactions sit in the same time-step graphs as
training transactions, so their features and neighbours are seen in training.
The temporal split below is the evaluation protocol for every reported number:

    FIT   = steps 1-24   train candidates            (model selection)
    VAL   = steps 25-34  choose hyper-params/epochs/threshold
    TRAIN = steps 1-34   refit the chosen model
    TEST  = steps 35-49  report once
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import FIT_STEPS, TEST_STEPS, TRAIN_STEPS, VAL_STEPS
from .data import EllipticData


def steps_mask(time: np.ndarray, steps: tuple[int, int]) -> np.ndarray:
    """Boolean mask of nodes whose time step lies in the inclusive range `steps`."""
    lo, hi = steps
    return (time >= lo) & (time <= hi)


@dataclass
class Split:
    """Node masks for one train/evaluation pair (over ALL nodes, labelled or not)."""

    name: str
    train_nodes: np.ndarray  # nodes the model may see while training
    eval_nodes: np.ndarray   # nodes it is evaluated on
    train_labels: np.ndarray  # subset of train_nodes that carry a label (used in the loss)
    eval_labels: np.ndarray   # subset of eval_nodes that carry a label (used in metrics)


def temporal_split(data: EllipticData, train_steps, eval_steps, name: str) -> Split:
    if not train_steps[1] < eval_steps[0]:
        raise ValueError("training period must end before the evaluation period starts")
    tr = steps_mask(data.time, train_steps)
    ev = steps_mask(data.time, eval_steps)
    return Split(name, tr, ev, tr & data.labeled, ev & data.labeled)


def selection_split(data: EllipticData) -> Split:
    """FIT (1-24) -> VAL (25-34): used for every model-selection decision."""
    return temporal_split(data, FIT_STEPS, VAL_STEPS, "fit->val")


def final_split(data: EllipticData) -> Split:
    """TRAIN (1-34) -> TEST (35-49): used once, for the reported numbers."""
    return temporal_split(data, TRAIN_STEPS, TEST_STEPS, "train->test")


def random_splits(data: EllipticData, seed: int, test_frac: float = 0.3, val_frac: float = 0.2):
    """WRONG-ON-PURPOSE random split (ablation A3 only).

    Labelled nodes from all 49 steps are shuffled into train/test, so training
    sees the future. Returns (selection_split, final_split) with the same shape
    as the temporal protocol. Every node stays visible to the GNN (transductive).
    """
    rng = np.random.default_rng(seed)
    lab = np.flatnonzero(data.labeled)
    # stratified shuffle so both splits keep ~10% illicit
    test_idx, train_idx = [], []
    for cls in (0, 1):
        idx = lab[data.y[lab] == cls]
        idx = rng.permutation(idx)
        n_test = int(round(test_frac * idx.size))
        test_idx.append(idx[:n_test])
        train_idx.append(idx[n_test:])
    test_idx, train_idx = np.concatenate(test_idx), np.concatenate(train_idx)
    train_idx = rng.permutation(train_idx)
    n_val = int(round(val_frac * train_idx.size))
    val_idx, fit_idx = train_idx[:n_val], train_idx[n_val:]

    def mask(idx):
        m = np.zeros(data.n_nodes, dtype=bool)
        m[idx] = True
        return m

    all_nodes = np.ones(data.n_nodes, dtype=bool)
    sel = Split("random fit->val", all_nodes, all_nodes, mask(fit_idx), mask(val_idx))
    fin = Split("random train->test", all_nodes, all_nodes, mask(train_idx), mask(test_idx))
    return sel, fin


def induced_subgraph(edge_index: np.ndarray, node_mask: np.ndarray):
    """Keep only nodes in `node_mask` and edges with BOTH ends inside it.

    Returns (edge_index relabelled to 0..n_sub-1, global ids of the kept nodes).
    Training a GNN on the subgraph of the training period guarantees that no
    future node ever takes part in a training forward pass.
    """
    node_ids = np.flatnonzero(node_mask)
    new_id = np.full(node_mask.size, -1, dtype=np.int64)
    new_id[node_ids] = np.arange(node_ids.size)
    src, dst = edge_index
    keep = node_mask[src] & node_mask[dst]
    sub = np.vstack([new_id[src[keep]], new_id[dst[keep]]])
    return sub, node_ids
