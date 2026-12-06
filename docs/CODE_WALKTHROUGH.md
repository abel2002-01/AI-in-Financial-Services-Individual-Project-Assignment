# Code walkthrough

This document goes through the code file by file. It shows how one transaction travels from the raw CSVs to an alert, and where each assignment requirement is implemented. Open the files side by side with this text.

## 1. The big picture

```
main.py  (CLI: download | eda | baselines | gnn | ablations | analysis | rai | demo | report | all)
   │
   ├── amlgnn/data.py            download + parse + sanity-check  ──► data/processed/elliptic.npz
   ├── amlgnn/split.py           FIT/VAL/TRAIN/TEST masks, induced subgraphs, (random split for A3)
   ├── amlgnn/graph_features.py  per-time-step graph features "G" for the GBM
   ├── amlgnn/models_tabular.py  logistic regression, random forest, LightGBM (+ tuning)
   ├── amlgnn/models_gnn.py      MLP, GCN, GraphSAGE, the training loop
   ├── amlgnn/metrics.py         precision/recall/F1, PR-AUC, threshold, alerts at recall, per-step
   ├── amlgnn/explain.py         TreeSHAP reason codes, GNNExplainer
   ├── amlgnn/robustness.py      feature noise, edge dropping, camouflage, latency timing
   ├── amlgnn/plots.py           every figure
   └── amlgnn/experiments/       one module per pipeline step (uses everything above)
          common.py   ◄── THE PROTOCOL (tune → threshold on VAL → refit → test once)
          eda.py, baselines.py, gnn.py, ablations.py, analysis.py, rai.py, demo.py
```

Outputs go to `results/`:

| Folder | Content |
|---|---|
| `results/metrics/runs/<model>.json` | everything about one model: tuned parameters and, per seed, the threshold, rounds or epochs, VAL F1 and all TEST metrics |
| `results/metrics/*.json` | ablation, analysis and RAI numbers |
| `results/scores/<model>__s<seed>.npz` | the illicit probability of every test-period transaction, so analysis never needs to retrain |
| `results/models/` | saved LightGBM model files and GNN weights |
| `results/tables/*.md` | every table as Markdown |
| `results/figures/*.png` | every figure |
| `results/RESULTS.md` | all tables in one document |

## 2. Following one transaction through the pipeline

Take transaction `txId = 96929263` (time step 40, illicit):

1. **`data.load()`** reads its row from `elliptic_txs_features.csv`. Column 0 → `tx_id`, column 1 → `time` (40), columns 2–166 → `x[i]` (165 floats). Its class `"1"` → `y[i] = 1`. Each edgelist row that mentions it becomes a pair of row indices in `edge_index`.
2. **`split.final_split()`** gives `time 40 ∈ TEST (35–49)`, so the row is in `fin.eval_nodes` and, being labelled, in `fin.eval_labels`. No training ever touches it.
3. **`graph_features.compute_graph_features()`** builds its 285 graph columns from the *time-step-40 graph only*: in/out degree, PageRank inside step 40, 2-hop counts, and the means of its neighbours' local features.
4. **LightGBM (AF+G)**: `feature_matrix("AF+G")` gives the 450-column row; `booster.predict` returns, say, 0.97. The threshold (chosen on VAL) is, say, 0.34, so this is an **ALERT**.
5. **GraphSAGE**: `make_graph(...)` builds the induced subgraph of all test-period transactions, standardised with the TRAIN scaler. One forward pass gives the probabilities of every node, including ours.
6. **metrics**: if it is flagged it counts as a TP in F1; in "alerts at recall" it counts as one alert to review.
7. **explain**: `shap_values` splits the LightGBM score into per-feature contributions (reason codes); `gnn_explain` finds which edges of its 2-hop neighbourhood GraphSAGE relied on.

## 3. File by file

### `main.py`
The command-line interface. `--quick` calls `CFG.set_quick()` (1 seed, tiny search spaces, output to `results_quick/`) so you can test everything in a few minutes. `--only` restricts a step, for example `python main.py gnn --only sage`. `--threads` sets the CPU threads.

### `amlgnn/config.py`
Every knob in one place:
- the data URL and expected file sizes
- `EXPECTED` dataset counts (the sanity check)
- the split boundaries and `DARK_MARKET_STEP = 43`
- the recall levels for alert volume
- the GNN class weights
- the `Settings` dataclass: seeds, search spaces, epochs, robustness levels, and the A6 settings (`gnn_search_space`, `gnn_search_trials = 30`, `gnn_search_max_epochs = 1000`, `gnn_search_patience = 100`, `input_transforms`)

`DATA_DIR` can be moved with the `AML_DATA_DIR` environment variable.

### `amlgnn/data.py`
- `download()`: fetches the three zipped CSVs from the public mirror, checks byte sizes and zip integrity. If you put Kaggle's CSVs in `data/raw/`, those are used instead.
- `_read_raw()`: parses the features (time step kept separately, *not* as a feature), **joins labels on txId** (never by row order) and maps edge txIds to row indices.
- `check()`: asserts the published counts and that no edge crosses time steps.
- `load()`: returns an `EllipticData` (arrays `x, y, time, tx_id, edge_index`), cached as a 140 MB `.npz` that loads in under a second.

### `amlgnn/split.py`
- `steps_mask(time, (lo, hi))`: a boolean mask of a time range.
- `Split`: four masks. `train_nodes` / `eval_nodes` (all nodes, labelled or not) and `train_labels` / `eval_labels` (only labelled ones, used in the loss and metrics).
- `selection_split` (FIT → VAL) and `final_split` (TRAIN → TEST). `temporal_split` *refuses* a split where training does not end before evaluation starts.
- `random_splits`: the deliberately leaky split used only in ablation A3.
- `induced_subgraph(edge_index, mask)`: keeps the nodes in the mask and the edges between them, and relabels them 0..n-1. This is what keeps future nodes out of GNN training.

### `amlgnn/graph_features.py`
`compute_graph_features(x_local, time, edge_index)` builds the 285 "G" columns with sparse matrices (`scipy.sparse`):
- `A` (out-edges), `Aᵀ` (in-edges), `U` (undirected, no self-loops)
- degrees are row sums; 2-hop reach is the non-zeros of `A·A` (diagonal removed)
- neighbour means are `D⁻¹·A·X` (row-normalised adjacency times features)
- `pagerank_per_step` runs networkx PageRank separately inside each time step and multiplies by the number of nodes, so values are comparable across steps (mean 1)

It takes about 2 seconds on the whole dataset.

### `amlgnn/metrics.py`
- `at_threshold`: the confusion counts and P/R/F1 at one threshold
- `ranking`: PR-AUC and ROC-AUC
- `best_f1_threshold`: scans the precision-recall curve for the F1-maximising threshold. **Only ever called on VAL.**
- `alerts_at_recall`: walks down the ranked list until the target recall is reached and counts alerts, among labelled transactions and among all of them (`prob_unlabeled`)
- `per_step`: P/R/F1 per time step (the drift analysis)
- `full_report`: everything we report for one model on TEST

### `amlgnn/models_tabular.py`
All three tabular models share one interface: `tune`, `fit_select`, `fit_final`, `predict`.
- **Logistic regression**: a pipeline (scaler + `LogisticRegression(class_weight="balanced")`), C chosen on VAL.
- **Random forest**: 500 trees; grid over `max_features` × `class_weight`.
- **LightGBM**: `sample_lgbm_params` draws a random configuration; `lgbm_fit_early_stop` trains on FIT with early stopping on VAL average precision; `tune_lgbm` keeps the best of 30. `fit_final` retrains on TRAIN for exactly the number of rounds early stopping found. Settings `deterministic=True`, `force_row_wise=True` and a fixed thread count make runs reproducible.

### `amlgnn/models_gnn.py`
- `Graph`: tensors `x, edge_index, y, label_mask`, plus `node_ids` (the global row of each local node).
- `fit_scaler(x, rows)`: mean and std over training-period rows only.
- `make_graph(data, node_mask, label_mask, feat_idx, scaler)`: induced subgraph, then standardise, then make the edges undirected.
- `input_transform(x, rows, kind)`: the robust inputs of ablation A6, fitted on training rows only. `"clip"` winsorises each feature to its training 0.1–99.9th percentiles; `"rank"` is a rank-Gauss (quantile) transform. Either way, a test value beyond the training range is treated like the most extreme training value, as a tree would treat it.
- `dropout()`: the same as standard inverted dropout but about 3× faster on CPU for the 136k × 128 hidden matrix (it was the bottleneck).
- `MLP`, `GCN`, `SAGE`: 2 layers each. `embed()` returns the hidden layer (used by the hybrid ablation A4), `forward()` returns logits.
- `train(arch, hp, g_train, g_val, seed, class_weight, fixed_epochs)`: full-batch training with weighted cross-entropy on labelled nodes only. With `g_val` it evaluates VAL PR-AUC every 5 epochs, keeps the best weights and stops after 50 epochs without improvement. With `fixed_epochs` it trains exactly that long (the final refit). `max_epochs`, `patience` and an `hp["weight_decay"]` override the defaults (used by the wider A6 search).
- `predict`, `embed`: inference helpers.

### `amlgnn/experiments/common.py`: the protocol
- `get_data`, `get_graph_features`: cached once per process.
- `feature_matrix("LF" | "AF" | "AF+G")`: the inputs for the tabular models.
- `run_tabular(...)` and `run_gnn(...)` implement the **protocol** (section 3.2 of the guide): tune (seed 0), then for each seed fit on FIT, pick the threshold on VAL, refit on TRAIN, score TEST, save the scores and a run JSON.
- `GraphSet`: the four graphs (FIT, VAL, TRAIN, TEST) with their scalers, built once and reused across seeds. `GraphSet(..., transform="clip" | "rank")` adds the A6 input transform, fitted on FIT rows for the selection graphs and on TRAIN rows for the final graphs, exactly like the scaler.
- `run_gnn(..., train_kw=...)` passes a different training budget (max epochs, patience) to every fit.
- `evaluate_scores`: metrics on labelled TEST nodes; unknown-label nodes are counted in "alerts among all".
- `load_gnn`: rebuilds a trained GNN from its weights for analysis, RAI and the demo.

### `amlgnn/experiments/*.py`: the steps

| Step | What it does | Main outputs |
|---|---|---|
| `eda.py` | per-step counts, split table, degree by class | `split_summary.md`, `eda_class_counts.png`, `eda_degree_ecdf.png` |
| `baselines.py` | LR(AF), RF(AF), LightGBM on LF, AF, AF+G | `runs/*.json`, scores, `lgbm_*__s0.txt` |
| `gnn.py` | for MLP, GCN, SAGE: tune on AF, 5 seeds AF, 3 seeds LF (`--only sage_LF` reruns just the LF part with the saved tuning) | `tuning/*.json`, `runs/*.json`, weights |
| `ablations.py` | A2 threshold & class weights, A3 random split, A4 hybrid, A5 retraining; A6 "a fairer chance for the GNNs": `gnn_inputs` (clip / rank-Gauss inputs for MLP, GCN, GraphSAGE) and `gnn_search_gcn` / `gnn_search_sage` (30 configurations each, the same budget as LightGBM; resumable after a crash). The two searches are in `OPTIONAL`: they run only when named with `--only`, and they were not run for the reported results | `ablation_*.md`, `ablation_retraining.png`, `ablation_gnn_search_*.json` |
| `analysis.py` | main table; A1 plus `feature_drift` (why the aggregated features hurt neural networks); alerts at recall plus `alert_cliff` (which illicit transactions lie in each recall band); per-step drift; PR curves; training curves; error analysis; latency; the two-panel report figure; `RESULTS.md` | most tables and figures, `report_main.png` |
| `rai.py` | SHAP (groups, top features, reason codes), GNNExplainer, robustness, and `segments` (fairness proxy: false-alarm rates for licit transactions next to a known illicit one, and by number of neighbours); then rewrites `RESULTS.md` so it includes these tables | `shap_*`, `reason_codes.md`, `gnnexplainer*`, `robustness*`, `segment_audit.md` |
| `demo.py` | the alert card for one test transaction | console output + `demo_tx<id>.png` |

### `amlgnn/explain.py`
- `shap_values(booster, X)`: LightGBM's built-in TreeSHAP (`pred_contrib=True`). One contribution per feature plus a bias column; they add up to the model's log-odds.
- `reason_codes(...)`: the top-k features pushing towards "illicit".
- `gnn_explain(model, g, node)`: cuts the node's 2-hop subgraph (a 2-layer GNN sees nothing further), then runs PyG's `Explainer` with `GNNExplainer`. It returns edge importances and feature importances.

### `amlgnn/robustness.py`
- `feature_noise`: Gaussian noise (σ = level × training std) on test-period rows.
- `drop_edges`: removes a share of test-period edges.
- `camouflage`: each illicit test transaction gets k extra edges to random licit or unknown transactions in its time step.
- `time_it`: median wall time in milliseconds.

### `amlgnn/plots.py`
One function per figure, with a shared style:
- one colour per model across all figures (LightGBM blue, GraphSAGE orange, GCN aqua)
- at most 3 coloured series per panel
- never two y-axes on one panel

### `tests/`
- `test_metrics.py`: hand-checked examples, including the floating-point edge case of `alerts_at_recall`.
- `test_no_leakage.py`: the split is ordered and disjoint; no edge crosses time steps; the training subgraph has no future node; **graph features of training nodes are identical with or without the future** (the strongest leakage test); the scaler ignores the future.

### `report/build_docx.py`
Converts `report/REPORT.md` into `REPORT.docx` (python-docx) and an HTML/PDF preview (headless Edge) used to check the 4-page limit.

## 4. Where each requirement of the brief is met

| Requirement (brief) | Where |
|---|---|
| GCN or GraphSAGE | `models_gnn.py` (both, plus the MLP control) |
| versus a graph-features GBM | `graph_features.py` + `lgbm_AFG` in `baselines.py` |
| temporal split, mandatory | `split.py`, the protocol in `experiments/common.py`, `tests/test_no_leakage.py` |
| illicit-class F1 | `metrics.at_threshold`; `main_results.md` |
| alert volume at fixed recall | `metrics.alerts_at_recall`; `alerts_at_recall.md`, `alerts_vs_recall.png` |
| industry precedent and challenges | guide §1.3 and §7; report §1 |
| honest simple baseline | LR, RF, LightGBM, all with the same protocol |
| ablations | A1–A6 (`analysis.lf_vs_af`, `ablations.py`) |
| error analysis | `analysis.error_analysis`, `per_step_analysis` |
| responsible-AI check | `rai.py`; guide §9; report §5 |
| reproducible repository, fixed seeds | `requirements.txt` (pinned), `config.Settings.seeds`, deterministic LightGBM/torch, README |
| model card | `report/MODEL_CARD.md` (and a short version in the report) |
| 5-minute demo | `python main.py demo`, `docs/DEMO_SCRIPT.md` |
