"""Graph neural networks (PyTorch Geometric): MLP control, GCN and GraphSAGE.

Each model maps a node's features (and, for GNNs, its neighbours' features) to
two logits [licit, illicit]. Training is full-batch: the whole training-period
graph fits in memory, so every epoch is one forward/backward pass over it.
The loss uses only labelled training nodes; unknown-label nodes still pass
messages to their neighbours.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch_geometric.nn import GCNConv, SAGEConv
from torch_geometric.utils import to_undirected

from .config import CFG
from .data import EllipticData
from .split import induced_subgraph
from .utils import set_seed

# ---------------------------------------------------------------------------
# Graph container
# ---------------------------------------------------------------------------


@dataclass
class Graph:
    x: torch.Tensor           # [n, F] standardised features
    edge_index: torch.Tensor  # [2, E] local node ids, both directions
    y: torch.Tensor           # [n] 1 illicit, 0 licit, -1 unknown
    label_mask: torch.Tensor  # [n] nodes used in the loss / metrics
    node_ids: np.ndarray      # [n] global row ids in EllipticData

    @property
    def labeled_idx(self) -> torch.Tensor:
        return torch.nonzero(self.label_mask).squeeze(1)


def fit_scaler(x: np.ndarray, rows: np.ndarray):
    """Mean/std computed on training-period rows only (no peeking at the future)."""
    mean = x[rows].mean(axis=0)
    std = x[rows].std(axis=0)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def input_transform(x: np.ndarray, rows: np.ndarray, kind: str) -> np.ndarray:
    """Robust input transform for the neural models, fitted on training-period rows only (ablation A6).

    * "clip": winsorise every feature to its training 0.1-99.9th percentile range. A test value
      beyond the training range is treated like the most extreme training value, which is what a
      decision tree does implicitly.
    * "rank": rank-Gauss (quantile transform to a normal distribution). It also removes the heavy
      tails; values outside the training range map to the extremes.
    Returns the transformed copy of the full matrix (all rows), as float32.
    """
    if kind == "clip":
        lo, hi = np.quantile(x[rows], [0.001, 0.999], axis=0)
        return np.clip(x, lo, hi).astype(np.float32)
    if kind == "rank":
        from sklearn.preprocessing import QuantileTransformer

        qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=10**9, random_state=0)
        qt.fit(x[rows])
        return qt.transform(x).astype(np.float32)
    raise ValueError(f"unknown input transform: {kind}")


def make_graph(data: EllipticData, node_mask, label_mask, feat_idx, scaler, x=None, edge_index=None,
               undirected: bool = True) -> Graph:
    """Induced subgraph of `node_mask`, standardised with a pre-fitted scaler.

    `x` / `edge_index` can override the dataset's (robustness experiments).
    """
    x = data.x if x is None else x
    edge_index = data.edge_index if edge_index is None else edge_index
    ei, node_ids = induced_subgraph(edge_index, node_mask)
    mean, std = scaler
    feats = (x[node_ids][:, feat_idx] - mean) / std
    ei_t = torch.from_numpy(ei)
    if undirected and ei_t.numel() > 0:
        ei_t = to_undirected(ei_t, num_nodes=node_ids.size)
    return Graph(
        x=torch.from_numpy(np.ascontiguousarray(feats, dtype=np.float32)),
        edge_index=ei_t,
        y=torch.from_numpy(data.y[node_ids].astype(np.int64)),
        label_mask=torch.from_numpy(label_mask[node_ids].copy()),
        node_ids=node_ids,
    )


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def dropout(h: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    """Inverted dropout, numerically the same idea as F.dropout.

    On CPU, F.dropout's Bernoulli sampler takes ~0.2 s for the 136k x 128 hidden
    matrix and dominated the epoch time; a uniform draw + comparison is ~3x faster.
    """
    if not training or p <= 0.0:
        return h
    keep = torch.rand_like(h) >= p
    return h * keep / (1.0 - p)


class MLP(nn.Module):
    """Same depth/width as the GNNs but ignores edges: the 'no graph' control."""

    def __init__(self, in_dim: int, hidden: int, dropout: float):
        super().__init__()
        self.lin1, self.lin2, self.dropout = nn.Linear(in_dim, hidden), nn.Linear(hidden, 2), dropout

    def embed(self, x, edge_index=None):
        return F.relu(self.lin1(x))

    def forward(self, x, edge_index=None):
        h = dropout(self.embed(x, edge_index), self.dropout, self.training)
        return self.lin2(h)


class GCN(nn.Module):
    """Kipf & Welling (2017): h_i' = W * sum_j h_j / sqrt(d_i d_j) over neighbours j and i itself."""

    def __init__(self, in_dim: int, hidden: int, dropout: float):
        super().__init__()
        self.conv1, self.conv2, self.dropout = GCNConv(in_dim, hidden), GCNConv(hidden, 2), dropout

    def embed(self, x, edge_index):
        return F.relu(self.conv1(x, edge_index))

    def forward(self, x, edge_index):
        h = dropout(self.embed(x, edge_index), self.dropout, self.training)
        return self.conv2(h, edge_index)


class SAGE(nn.Module):
    """Hamilton et al. (2017): h_i' = W1 * h_i + W2 * mean_j h_j (own features kept separate)."""

    def __init__(self, in_dim: int, hidden: int, dropout: float):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden, aggr="mean")
        self.conv2 = SAGEConv(hidden, 2, aggr="mean")
        self.dropout = dropout

    def embed(self, x, edge_index):
        return F.relu(self.conv1(x, edge_index))

    def forward(self, x, edge_index):
        h = dropout(self.embed(x, edge_index), self.dropout, self.training)
        return self.conv2(h, edge_index)


ARCHS = {"mlp": MLP, "gcn": GCN, "sage": SAGE}


def build_model(arch: str, in_dim: int, hp: dict) -> nn.Module:
    return ARCHS[arch](in_dim, hp["hidden"], hp["dropout"])


# ---------------------------------------------------------------------------
# Training / inference
# ---------------------------------------------------------------------------


@torch.no_grad()
def predict(model: nn.Module, g: Graph) -> np.ndarray:
    """Illicit probability for every node of graph g."""
    model.eval()
    return torch.softmax(model(g.x, g.edge_index), dim=-1)[:, 1].numpy()


@torch.no_grad()
def embed(model: nn.Module, g: Graph) -> np.ndarray:
    model.eval()
    return model.embed(g.x, g.edge_index).numpy()


def train(arch: str, hp: dict, g_train: Graph, g_val: Graph | None = None, *, seed: int,
          class_weight=None, fixed_epochs: int | None = None, max_epochs: int | None = None,
          patience: int | None = None):
    """Train one model.

    * with g_val: early stopping on VAL PR-AUC (checked every `gnn_eval_every`
      epochs, patience `gnn_patience`); the best checkpoint is restored.
    * with fixed_epochs: train exactly that many epochs (final refit on TRAIN).
    * `max_epochs` / `patience` override the config (the wider search in ablation A6),
      and `hp` may carry its own "weight_decay" (default: `gnn_weight_decay`).
    Returns (model, info) with info['best_epoch'] and the training history.
    """
    set_seed(seed)
    model = build_model(arch, g_train.x.shape[1], hp)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp.get("weight_decay", CFG.gnn_weight_decay))
    patience = CFG.gnn_patience if patience is None else patience
    weight = None if class_weight is None else torch.tensor(class_weight, dtype=torch.float32)
    idx = g_train.labeled_idx
    y_train = g_train.y[idx]
    if g_val is not None:
        val_idx = g_val.labeled_idx.numpy()
        y_val = g_val.y.numpy()[val_idx]

    n_epochs = fixed_epochs if fixed_epochs is not None else (max_epochs or CFG.gnn_max_epochs)
    best_ap, best_epoch, best_state, history = -1.0, 0, None, []
    for epoch in range(1, n_epochs + 1):
        model.train()
        opt.zero_grad()
        out = model(g_train.x, g_train.edge_index)
        loss = F.cross_entropy(out[idx], y_train, weight=weight)
        loss.backward()
        opt.step()

        if fixed_epochs is None and g_val is not None and epoch % CFG.gnn_eval_every == 0:
            ap = float(average_precision_score(y_val, predict(model, g_val)[val_idx]))
            history.append({"epoch": epoch, "loss": loss.item(), "val_pr_auc": ap})
            if ap > best_ap:
                best_ap, best_epoch, best_state = ap, epoch, copy.deepcopy(model.state_dict())
            elif epoch - best_epoch >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    info = {"best_epoch": best_epoch if best_state is not None else n_epochs,
            "val_pr_auc": best_ap if best_state is not None else None, "history": history}
    return model, info
