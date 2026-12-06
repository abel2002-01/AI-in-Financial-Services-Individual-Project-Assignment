"""Leakage tests: prove that nothing from the future reaches training.

These need the dataset (`python main.py download`); they are skipped otherwise.
"""
import numpy as np
import pytest

from amlgnn import data as D
from amlgnn.config import FIT_STEPS, N_LOCAL, TEST_STEPS, TRAIN_STEPS, VAL_STEPS
from amlgnn.graph_features import compute_graph_features
from amlgnn.models_gnn import fit_scaler
from amlgnn.split import final_split, induced_subgraph, selection_split, steps_mask

needs_data = pytest.mark.skipif(not D.CACHE_FILE.exists(), reason="run `python main.py download` first")


def test_split_boundaries_are_ordered():
    assert FIT_STEPS[0] == TRAIN_STEPS[0] and VAL_STEPS[1] == TRAIN_STEPS[1]
    assert FIT_STEPS[1] + 1 == VAL_STEPS[0]
    assert TRAIN_STEPS[1] < TEST_STEPS[0]


@pytest.fixture(scope="module")
def data():
    return D.load()


@needs_data
def test_dataset_matches_published_statistics(data):
    D.check(data)  # 203,769 nodes, 234,355 edges, 4,545 illicit, 42,019 licit, 49 steps


@needs_data
def test_no_edge_crosses_time_steps(data):
    src, dst = data.edge_index
    assert np.all(data.time[src] == data.time[dst])


@needs_data
def test_split_masks_are_disjoint_and_past_before_future(data):
    for sp in (selection_split(data), final_split(data)):
        assert not np.any(sp.train_nodes & sp.eval_nodes)
        assert data.time[sp.train_nodes].max() < data.time[sp.eval_nodes].min()
        assert np.all(data.y[sp.train_labels] >= 0) and np.all(data.y[sp.eval_labels] >= 0)


@needs_data
def test_training_subgraph_contains_no_future_node(data):
    sp = final_split(data)
    ei, ids = induced_subgraph(data.edge_index, sp.train_nodes)
    assert data.time[ids].max() <= TRAIN_STEPS[1]
    assert ei.size == 0 or ei.max() < ids.size


@needs_data
def test_graph_features_do_not_depend_on_the_future(data):
    """Delete every test-period transaction: training nodes' graph features must not change."""
    full, _ = compute_graph_features(data.x[:, :N_LOCAL], data.time, data.edge_index)
    keep = steps_mask(data.time, TRAIN_STEPS)
    ei, ids = induced_subgraph(data.edge_index, keep)
    past, _ = compute_graph_features(data.x[ids][:, :N_LOCAL], data.time[ids], ei)
    np.testing.assert_allclose(full[ids], past, rtol=1e-5, atol=1e-6)


@needs_data
def test_scaler_is_fitted_on_training_rows_only(data):
    sp = final_split(data)
    mean, std = fit_scaler(data.x, sp.train_nodes)
    x2 = data.x.copy()
    x2[sp.eval_nodes] += 1000.0  # change the future drastically
    mean2, std2 = fit_scaler(x2, sp.train_nodes)
    np.testing.assert_array_equal(mean, mean2)
    np.testing.assert_array_equal(std, std2)
