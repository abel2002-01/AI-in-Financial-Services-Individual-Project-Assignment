"""Explainability: SHAP reason codes for LightGBM, GNNExplainer for GraphSAGE.

* TreeSHAP (built into LightGBM: `predict(X, pred_contrib=True)`) splits each
  prediction (in log-odds) into one additive contribution per feature plus a
  bias term. The largest positive contributions are the alert's "reason codes".
* GNNExplainer (Ying et al., 2019) learns soft masks over the edges and node
  features of a node's computation graph that preserve the GNN's prediction:
  which neighbours/transactions and which features mattered.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import torch

from .models_gnn import Graph


def shap_values(booster: lgb.Booster, X: np.ndarray) -> np.ndarray:
    """[n, n_features + 1] contributions in log-odds; last column = bias (expected value)."""
    return booster.predict(X, pred_contrib=True)


def reason_codes(contrib_row: np.ndarray, x_row: np.ndarray, names: list[str], k: int = 3) -> list[dict]:
    """Top-k features pushing this transaction TOWARDS 'illicit'."""
    c = contrib_row[:-1]
    order = np.argsort(-c)[:k]
    return [{"feature": names[i], "value": float(x_row[i]), "contribution": float(c[i])} for i in order]


def gnn_explain(model: torch.nn.Module, g: Graph, node: int, epochs: int = 200, num_hops: int = 2, seed: int = 0):
    """Explain the prediction for local node `node` of graph `g`.

    A 2-layer GNN only looks 2 hops away, so we explain on the 2-hop subgraph
    (identical prediction, much faster). Returns a dict with the subgraph,
    the edge-importance mask and the per-feature importance of the centre node.
    """
    from torch_geometric.explain import Explainer, GNNExplainer
    from torch_geometric.utils import k_hop_subgraph

    subset, sub_ei, mapping, _ = k_hop_subgraph(node, num_hops, g.edge_index, relabel_nodes=True,
                                                num_nodes=g.x.shape[0])
    x_sub = g.x[subset]
    centre = int(mapping[0])
    torch.manual_seed(seed)
    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=epochs),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(mode="multiclass_classification", task_level="node", return_type="raw"),
    )
    exp = explainer(x_sub, sub_ei, index=centre)
    with torch.no_grad():
        model.eval()
        p_sub = torch.softmax(model(x_sub, sub_ei), -1)[centre, 1].item()
    return {
        "subset": subset.numpy(),                 # local ids (in g) of the subgraph nodes
        "edge_index": sub_ei.numpy(),             # subgraph edges (relabelled)
        "centre": centre,                         # centre position inside the subgraph
        "edge_mask": exp.edge_mask.detach().numpy(),
        "feature_mask": exp.node_mask[centre].detach().numpy(),
        "prob": p_sub,
    }
