"""Hand-crafted graph features for the gradient-boosting baseline ("G").

A GNN *learns* how to combine a node's neighbourhood. The fair baseline gives a
tree model the same neighbourhood information as *engineered columns*:

* structure: in-degree, out-degree, PageRank, 2-hop in/out reach, mean neighbour degree
* neighbour aggregates of the 93 local features:
  mean over in-neighbours (who paid me), mean over out-neighbours (whom I paid),
  and mean over the undirected 2-hop neighbourhood.

Labels are never used (that would leak the target). Every quantity is computed
inside a node's own time step: edges never cross time steps and PageRank is run
per step, so a node's features do not change if future time steps are added or
deleted (tests/test_no_leakage.py checks exactly this).
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import scipy.sparse as sp

STRUCT_NAMES = ["g_in_degree", "g_out_degree", "g_pagerank", "g_in_2hop", "g_out_2hop", "g_mean_nbr_degree"]


def adjacency(edge_index: np.ndarray, n: int) -> sp.csr_matrix:
    """Binary directed adjacency: A[i, j] = 1 if money flows i -> j."""
    src, dst = edge_index
    a = sp.csr_matrix((np.ones(src.size, dtype=np.float32), (src, dst)), shape=(n, n))
    a.sum_duplicates()
    a.data[:] = 1.0
    return a


def _row_sum(m) -> np.ndarray:
    return np.asarray(m.sum(axis=1)).ravel()


def _no_diag(m: sp.csr_matrix) -> sp.csr_matrix:
    m = (m - sp.diags(m.diagonal())).tocsr()
    m.eliminate_zeros()
    return m


def _row_mean(m: sp.csr_matrix, x: np.ndarray) -> np.ndarray:
    """Mean of x over each row's neighbours (0 for nodes without neighbours)."""
    deg = _row_sum(m)
    inv = np.divide(1.0, deg, out=np.zeros_like(deg, dtype=np.float64), where=deg > 0)
    return np.asarray(sp.diags(inv) @ (m @ x))


def pagerank_per_step(edge_index: np.ndarray, time: np.ndarray, alpha: float = 0.85) -> np.ndarray:
    """PageRank computed separately inside every time step.

    Scores are multiplied by the number of nodes in the step (mean = 1), so they
    are comparable across steps of different size.
    """
    n = time.size
    pr = np.zeros(n, dtype=np.float64)
    src, dst = edge_index
    edge_t = time[src]
    for t in np.unique(time):
        nodes = np.flatnonzero(time == t)
        m = edge_t == t
        g = nx.DiGraph()
        g.add_nodes_from(nodes.tolist())
        g.add_edges_from(zip(src[m].tolist(), dst[m].tolist()))
        p = nx.pagerank(g, alpha=alpha, tol=1e-10, max_iter=1000)
        pr[nodes] = np.fromiter((p[v] for v in nodes.tolist()), dtype=np.float64, count=nodes.size) * nodes.size
    return pr


def compute_graph_features(x_local: np.ndarray, time: np.ndarray, edge_index: np.ndarray):
    """Return (G [N, 6 + 3*93] float32, column names)."""
    n, n_local = x_local.shape
    a = adjacency(edge_index, n)          # out-edges
    at = a.T.tocsr()                       # in-edges
    u = ((a + at) > 0).astype(np.float32)  # undirected
    u = _no_diag(u.tocsr())

    in_deg, out_deg, deg_u = _row_sum(at), _row_sum(a), _row_sum(u)
    mean_nbr_deg = _row_mean(u, deg_u[:, None]).ravel()
    out_2hop = _row_sum(_no_diag(a @ a) > 0)
    in_2hop = _row_sum(_no_diag(at @ at) > 0)
    u2 = (_no_diag(u @ u) > 0).astype(np.float32)
    pr = pagerank_per_step(edge_index, time)

    x = x_local.astype(np.float64)
    in_mean = _row_mean(at, x)
    out_mean = _row_mean(a, x)
    hop2_mean = _row_mean(u2, x)

    struct = np.column_stack([in_deg, out_deg, pr, in_2hop, out_2hop, mean_nbr_deg])
    g = np.hstack([struct, in_mean, out_mean, hop2_mean]).astype(np.float32)
    names = (
        STRUCT_NAMES
        + [f"g_in_mean_local_{i}" for i in range(1, n_local + 1)]
        + [f"g_out_mean_local_{i}" for i in range(1, n_local + 1)]
        + [f"g_2hop_mean_local_{i}" for i in range(1, n_local + 1)]
    )
    return g, names
