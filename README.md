<div align="center">

# Anti-Money Laundering with Graph Neural Networks<br>on the Elliptic Bitcoin Graph

**Can a graph neural network detect illicit Bitcoin transactions better than a well-tuned<br>gradient-boosting model, when the evaluation respects time?**

**Abel Adissu Tsegaye**<br>
*Project 3 · AI in Financial Services (Selected Topics in AI, MSc) · Addis Ababa University · December 2026*

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)
![PyG](https://img.shields.io/badge/PyTorch%20Geometric-2.8-3C2179)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-2E7D32)
![Hardware](https://img.shields.io/badge/hardware-CPU%20only-6E7781)

[Report](report/REPORT.md) · [Model card](report/MODEL_CARD.md) · [All results](results/RESULTS.md) · [Detailed guide](docs/GUIDE.md) · [Code walkthrough](docs/CODE_WALKTHROUGH.md) · [Demo script](docs/DEMO_SCRIPT.md)

</div>

---

## Overview

Banks and payment firms must flag transactions that may launder criminal money, and every alert costs an analyst's time. Laundering is relational: funds move through chains of transactions, so a graph model looks like a natural fit. This project tests that intuition on the [Elliptic Data Set](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) (Weber et al., 2019): 203,769 Bitcoin transactions linked by 234,355 payment flows over 49 time steps. 4,545 transactions are labelled illicit, 42,019 licit, and the remaining 77% are unknown.

Two graph neural networks (GCN and GraphSAGE) are compared with logistic regression, a random forest, an MLP that ignores the edges, and LightGBM with hand-made graph features. Every model follows the same protocol:

- **A strict temporal split.** Models train on time steps 1–34 and are scored once on 35–49. Every hyper-parameter, epoch count and decision threshold is chosen on a validation window inside the training period.
- **The brief's metrics.** Illicit-class F1, and the operational metric: how many alerts analysts must review to catch a given share of illicit transactions.
- **Five seeds per model**, six ablations, an error analysis and a responsible-AI assessment with explanations, robustness tests, a false-alarm audit and a model card.

## Key findings

> [!IMPORTANT]
> **LightGBM with hand-made graph features beats both GNNs** (illicit F1 0.826, against 0.603 for GraphSAGE and 0.549 for GCN). With better input preprocessing the GNNs close much of the gap but still finish below it, and an MLP that never sees an edge does as well as GraphSAGE.

<p align="center">
  <img src="results/figures/report_main.png" width="920" alt="Left: illicit F1 by model on the test period, LightGBM with graph features highest at 0.83. Right: F1 per time step for LightGBM, GraphSAGE and GCN, all collapsing to near zero after the dark-market shutdown at step 43.">
</p>

1. **The graph-features GBM is the best model.** It leads GraphSAGE by more than 0.2 F1 under the main protocol. Ablation A6 shows that most of this gap comes from input preprocessing. With rank-Gauss inputs, which validation also prefers, GraphSAGE reaches 0.770 and GCN 0.718 (seeds 0–2), still below LightGBM's 0.829 on the same seeds. This agrees with Weber et al. (2019), where a random forest also beat the GCN.
2. **Message passing adds little on this data.** With the same rank-Gauss inputs, an MLP scores 0.789, level with GraphSAGE. Removing every test-period edge changes GraphSAGE's decision for only 2.1% of transactions. Graph information helps more when it is engineered: our 285 graph features add +0.041 F1 to LightGBM.
3. **The temporal split is essential.** A random split leaks future information and inflates F1 from 0.829 to 0.958 for LightGBM and from 0.585 to 0.908 for GraphSAGE (seeds 0–2). It would also hide most of the gap between the two.
4. **Concept drift dominates everything.** After a dark market shut down at time step 43, LightGBM's F1 falls from 0.917 (steps 35–42) to 0.030 (steps 43–49), and every other model collapses the same way. Retraining at every step helps only if labels arrive immediately; with a realistic five-step label delay the gain disappears.
5. **Alert volume has a cliff.** LightGBM catches 70% of the illicit test transactions with 766 alerts among labelled transactions, at 99% precision. The remaining cases, many from after the shutdown, are ranked among licit transactions, so reaching 80% recall takes 2,581 alerts.
6. **Each model breaks in its own way.** LightGBM is fragile to feature noise: noise with σ = 2% of a standard deviation drops its F1 from 0.829 to 0.156. GraphSAGE resists noise, but three fake edges per illicit transaction drop it from 0.634 to 0.458. A false-alarm audit finds no guilt by association, although GraphSAGE's false alarms concentrate on transactions with 2–4 neighbours.

### Headline results

Test period: time steps 35–49 (16,670 labelled transactions, 6.5% illicit). F1 is the mean ± std over 5 seeds; the other columns are means. The full tables, with ROC-AUC and the local-feature variants, are in [results/RESULTS.md](results/RESULTS.md).

| Model | Features | Illicit F1 | Precision | Recall | PR-AUC | Alerts for 80% recall<br><sub>labelled / all test tx</sub> |
|:---|:---|---:|---:|---:|---:|---:|
| **LightGBM** | **AF + G** | **0.826 ± 0.004** | **0.947** | 0.732 | **0.810** | **2,581** / 26,478 |
| LightGBM | AF | 0.785 ± 0.009 | 0.840 | **0.738** | 0.804 | 2,844 / 27,543 |
| Random forest | AF | 0.750 ± 0.023 | 0.766 | 0.736 | 0.798 | 3,160 / 30,227 |
| GraphSAGE | AF | 0.603 ± 0.045 | 0.680 | 0.546 | 0.624 | 3,561 / **22,694** |
| MLP (no edges) | AF | 0.570 ± 0.012 | 0.528 | 0.625 | 0.500 | 3,962 / 26,198 |
| GCN | AF | 0.549 ± 0.108 | 0.642 | 0.483 | 0.533 | 4,433 / 25,307 |
| Logistic regression | AF | 0.406 ± 0.000 | 0.383 | 0.433 | 0.279 | 3,625 / 28,131 |

<sub>**AF**: the dataset's 165 features (93 local + 72 one-hop aggregates). **G**: 285 graph features computed within each time step, without labels (degrees, PageRank, 2-hop reach, and neighbour means of the local features). **Alerts**: the number of transactions an analyst must review to catch 80% of the illicit ones; lower is better.</sub>

<p align="center">
  <img src="results/figures/alerts_vs_recall.png" width="720" alt="Alerts needed to reach recall 0.5 to 0.9, on a log scale, for LightGBM, GraphSAGE and GCN. LightGBM needs the fewest alerts up to 70% recall, then jumps sharply at 80%.">
</p>

---

## Method

### Problem formulation

Each node is a Bitcoin transaction and each directed edge a flow of coins. The task is node classification: the model outputs P(illicit) for every transaction, and an alert is raised when the score passes a threshold chosen on validation data. Unknown transactions take part in message passing but are excluded from the loss and from every metric.

### Leakage-free temporal protocol

| Window | Time steps | Role | Transactions | Illicit | Licit | Illicit share |
|:---|:---:|:---|---:|---:|---:|---:|
| FIT | 1–24 | fit candidate models | 108,950 | 2,219 | 21,387 | 9.4% |
| VAL | 25–34 | choose hyper-parameters, epochs and threshold | 27,315 | 1,243 | 5,045 | 19.8% |
| TRAIN | 1–34 | refit the chosen model | 136,265 | 3,462 | 26,432 | 11.6% |
| TEST | 35–49 | score once and report | 67,504 | 1,083 | 15,587 | 6.5% |

- GNNs train on the subgraph induced by the training steps, so no future node enters a training forward pass.
- Scalers are fitted on training rows only, and graph features are computed inside each time step. The dataset has no edges across time steps, and the time step is never used as a feature.
- 11 unit tests in [tests/](tests/) check the split, the training subgraph, the scaler and the graph features. For example, the graph features of a training node must be identical whether or not the test-period nodes exist.
- The illicit share falls from 19.8% on VAL to 6.5% on TEST, so the VAL-chosen threshold is set too low for TEST. It is kept, because moving it after seeing TEST would leak. Threshold-free metrics (PR-AUC and alerts at fixed recall) are reported alongside F1.

### Models

| Model | Configuration |
|:---|:---|
| Logistic regression | balanced class weights |
| Random forest | 500 trees; the strongest model in Weber et al. (2019) |
| LightGBM | 30-configuration random search; trained on local features (LF), on AF, and on AF + G |
| MLP | same depth and width as the GNNs but ignores the edges, to isolate the value of message passing |
| GCN | Kipf & Welling (2017); 2 layers |
| GraphSAGE | Hamilton et al. (2017); 2 layers, mean aggregation, hidden size 128, dropout 0.2 |

The neural models are tuned on VAL, trained with a class-weighted loss, and early-stopped on VAL PR-AUC. The graph features **G** give the trees the same 2-hop information that a 2-layer GNN sees: in- and out-degree, PageRank, 2-hop reach, mean neighbour degree, and the means of the local features over in-neighbours, out-neighbours and the 2-hop neighbourhood.

### Ablations

| | Question | Finding |
|:---|:---|:---|
| **A1** | Local features only, or all features? | The aggregated features drift strongly (10.1% of test rows lie beyond 10 std, against 2.7% in training). They help LightGBM (+0.043) and GCN (+0.161) but hurt the MLP (−0.171) and GraphSAGE (−0.055). |
| **A2** | Does the threshold or the class weighting matter? | A fixed threshold of 0.5 would change LightGBM's F1 by only 0.006. Class weighting changes GraphSAGE's F1 by less than 0.01. |
| **A3** | How much does a random split inflate results? | LightGBM goes from 0.829 to 0.958 and GraphSAGE from 0.585 to 0.908. |
| **A4** | Do GraphSAGE embeddings help LightGBM? | LightGBM on AF + embeddings reaches 0.804, above LightGBM on AF (0.787) but below the hand-made graph features. |
| **A5** | Does retraining every time step help? | Only with immediate labels (PR-AUC 0.812 → 0.908). With a five-step label delay the gain disappears (0.826). |
| **A6** | Do robust input transforms rescue the GNNs? | Rank-Gauss inputs lift GraphSAGE from 0.585 to 0.770, GCN from 0.497 to 0.718 and the MLP from 0.564 to 0.789. LightGBM still leads. |

<sub>A2–A6 use seeds 0–2. Per-seed values and every intermediate table are in [results/RESULTS.md](results/RESULTS.md).</sub>

---

## Responsible AI

**Explainability.** Every LightGBM alert comes with TreeSHAP reason codes. Across the test period, 48% of the model's evidence (by |SHAP|) comes from the transaction's own features, 31% from our neighbour-mean features and 21% from the dataset's aggregated features. GraphSAGE decisions are explained with GNNExplainer, which highlights the neighbours and features that drive each score.

**Robustness** (test period, seed 0):

| Perturbation | LightGBM (AF + G) F1 | GraphSAGE (AF) F1 |
|:---|---:|---:|
| None | 0.829 | 0.634 |
| Gaussian feature noise, σ = 2% of a feature's std | **0.156** | 0.639 |
| All edges removed | 0.820 | 0.677 |
| 3 camouflage edges per illicit transaction | 0.820 | **0.458** |

The features are heavy-tailed, so a σ of 2% of the standard deviation is about twice a typical feature's interquartile range. A data-quality incident of that size would sharply cut LightGBM's recall.

**Fairness proxy.** The dataset has no demographic or geographic attributes, so false-alarm rates were audited by position in the graph. At 80% recall, licit transactions next to a known illicit one are flagged *less* often than others (0.4× for LightGBM, 0.7× for GraphSAGE), so there is no guilt by association. GraphSAGE, however, flags 22.8% of licit transactions with 2–4 neighbours, against 12.5% of those with at most one. LightGBM's rate is flat (9–11%).

**Latency.** On a CPU, LightGBM scores a single transaction in about 0.13 ms, after about 58 ms to compute the graph features for a whole time step. GraphSAGE needs about 0.85 ms per transaction on its 2-hop subgraph.

The [model card](report/MODEL_CARD.md) covers intended use, out-of-scope uses, ethical considerations and a failure-mode analysis.

## Limitations

- **Drift.** After the shutdown at step 43 every model nearly stops detecting illicit transactions. A deployed model needs monitoring and timely labels; the models here cannot recognise behaviour unlike their training period.
- **Labels.** The labels come from Elliptic's heuristics, and 77% of transactions are unlabelled. Patterns the heuristics miss are invisible to every model.
- **Anonymised features.** Reason codes name features such as `local_53` whose meaning is not public, so analysts cannot map them to business terms without the data owner.
- **Fairness.** Group fairness cannot be measured on this data; the graph-position audit is only a proxy.
- **Scope of the GNN tests.** The robustness tests use GraphSAGE with standardised inputs. The stronger rank-Gauss variant from A6 would need to be tested again.

---

## Reproducing the results

### 1. Set up the environment

Python **3.12** on a CPU is enough; no GPU is needed. Allow about 1.5 GB of disk space for packages and data. Tested with Python 3.12.10 on Windows 11.

```bash
git clone https://github.com/abel2002-01/AI-in-Financial-Services-Individual-Project-Assignment.git
cd AI-in-Financial-Services-Individual-Project-Assignment
```

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install --no-cache-dir -r requirements.txt
```

**Linux / macOS**

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # Linux: CPU-only torch
pip install -r requirements.txt
```

### 2. Download the data

```bash
python main.py download
```

This downloads the three zipped CSVs of the Elliptic dataset (~153 MB) from the public mirror used by PyTorch Geometric, verifies the published statistics (203,769 transactions, 234,355 edges, 4,545 illicit, 42,019 licit, 49 time steps) and caches the arrays in `data/processed/elliptic.npz`.

> [!NOTE]
> The data is not redistributed in this repository. As an alternative, download `elliptic_txs_features.csv`, `elliptic_txs_classes.csv` and `elliptic_txs_edgelist.csv` from [Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) into `data/raw/`; they are picked up automatically.

### 3. Run the pipeline

| Command | What it does | Time |
|:---|:---|---:|
| `python main.py eda` | dataset statistics and figures | 15 s |
| `python main.py baselines` | logistic regression, random forest, LightGBM on LF / AF / AF + G (tuned, 5 seeds) | 47 min |
| `python main.py gnn` | MLP, GCN, GraphSAGE (tuned; 5 seeds on AF, 3 on LF) | 70 min |
| `python main.py ablations` | ablations A2–A6 | 90 min |
| `python main.py analysis` | all tables and figures, drift, error analysis, latency, `results/RESULTS.md` | 20 s |
| `python main.py rai` | SHAP reason codes, GNNExplainer, robustness tests, false-alarm audit | 1.5 min |
| `python main.py all` | every step above, in order | ~3.5 h |
| `python main.py demo` | **live demo**: an alert card and an explanation figure for one test transaction | 10 s |
| `python main.py report` | builds `report/REPORT.docx` and a PDF preview from `report/REPORT.md` | 10 s |
| `python -m pytest` | 11 leakage and metric tests | 20 s |

<sub>Times measured on a laptop with an 8-core Ryzen 7 7735HS, CPU only, 4–8 threads per step, excluding the download.</sub>

<details>
<summary><b>Command-line options</b></summary>

<br>

- `--quick`: one seed and tiny search spaces, written to `results_quick/`. Use it to check that everything works (about 10–15 min for `all`).
- `--threads N`: number of CPU threads (default 8).
- `--tx <txId>` (demo only): explain a specific transaction from time steps 35–49.
- `--only ...`: run part of a step, for example:
  - `python main.py baselines --only lgbm_AFG`
  - `python main.py gnn --only sage` (tuning plus both feature sets), or `--only sage_LF` (local-feature runs, reusing the saved tuning)
  - `python main.py ablations --only threshold class_weight random_split hybrid retraining`
  - `python main.py ablations --only gnn_inputs` (A6). If interrupted, running it again keeps the models already finished.
  - `python main.py rai --only shap gnnexplainer robustness segments`

The three GNN architectures are independent. If your machine has enough memory (about 2.5 GB per process), run them in parallel terminals with `--only mlp`, `--only gcn` and `--only sage`.

An optional extra, not used for the reported results: `python main.py ablations --only gnn_search_sage` (or `gnn_search_gcn`) gives one GNN the same 30-configuration search as LightGBM. It takes 1–2 h and about 3 GB of free memory, and resumes if interrupted.

</details>

### Outputs

| Path | Content |
|:---|:---|
| `results/RESULTS.md` | every table in one file |
| `results/tables/` | individual tables (Markdown and CSV) |
| `results/figures/` | all figures: EDA, main F1, per-step drift, PR curves, alerts vs recall, training curves, SHAP, GNNExplainer, robustness, retraining |
| `results/metrics/runs/<model>.json` | tuned parameters and per-seed metrics for each model |
| `results/scores/<model>__s<seed>.npz` | test-period scores, so the analysis never retrains |
| `results/models/` | `lgbm_AFG__s0.txt` and `sage_AF__s0__*.pt`, used by `rai` and `demo` |

### Reproducibility

- Fixed seeds: 0–4 for the main models and 0–2 for the ablations ([amlgnn/config.py](amlgnn/config.py)). Python, NumPy and PyTorch are seeded in `utils.set_seed`.
- LightGBM runs with `deterministic=True`, `force_row_wise=True` and a fixed thread count; PyTorch runs on CPU with `use_deterministic_algorithms(True)`. Re-running a step reproduces the same numbers.
- Exact package versions are pinned in [requirements.txt](requirements.txt).
- No decision uses the test period, and [tests/test_no_leakage.py](tests/test_no_leakage.py) enforces it.

<details>
<summary><b>Troubleshooting</b></summary>

<br>

| Problem | Fix |
|:---|:---|
| `py` launches Python 3.14 and torch fails to install | create the venv with Python 3.12 explicitly: `py -3.12 -m venv .venv` |
| `MemoryError`, "Unable to allocate" or `RuntimeError: bad allocation` | each step needs about 2–3 GB. Close other heavy programs and run one step at a time. On Windows the cause is usually the commit limit (RAM + page file). Finished runs are saved, so rerun only the missing part with `--only`. |
| Disk almost full | `pip cache purge` frees pip's download cache; install with `--no-cache-dir` |
| `OSError` loading `lib_lightgbm.dll` | install the Microsoft Visual C++ Redistributable (x64) |
| `FileNotFoundError: ... run python main.py download first` | run the download step |
| The demo says the txId is not in the test period | choose a transaction from time steps 35–49, or run `python main.py demo` without `--tx` |

</details>

---

## Repository layout

```
main.py                    command-line entry point
amlgnn/
├── config.py              paths, seeds, split boundaries, search spaces
├── data.py                download, parsing, sanity checks, cache
├── split.py               temporal split, induced subgraphs (and the leaky random split for A3)
├── graph_features.py      per-time-step graph features for the GBM
├── metrics.py             F1, PR-AUC, VAL threshold, alerts at fixed recall, per-step metrics
├── models_tabular.py      logistic regression, random forest, LightGBM
├── models_gnn.py          MLP, GCN, GraphSAGE and their training loop
├── explain.py             TreeSHAP reason codes, GNNExplainer
├── robustness.py          noise, edge-drop and camouflage perturbations; timing
├── plots.py               figures
└── experiments/           one module per pipeline step (common protocol, eda, baselines,
                           gnn, ablations, analysis, rai, demo)
tests/                     leakage and metric tests
docs/                      detailed guide, code walkthrough, demo script
report/                    report (Markdown and Word), model card, report builder
results/                   everything the pipeline produces
```

## Documentation

| Document | Contents |
|:---|:---|
| [docs/GUIDE.md](docs/GUIDE.md) | the full explanation of the problem, data, protocol, models, metrics and results (**start here**) |
| [report/REPORT.md](report/REPORT.md) | the 4-page project report (also as `report/REPORT.docx`) |
| [report/MODEL_CARD.md](report/MODEL_CARD.md) | the model card (Mitchell et al., 2019) |
| [results/RESULTS.md](results/RESULTS.md) | every result table, generated by `python main.py analysis` |
| [docs/CODE_WALKTHROUGH.md](docs/CODE_WALKTHROUGH.md) | every file and function in the code |
| [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) | the 5-minute live demo |

## References

- Weber, M., Domeniconi, G., Chen, J., Weidele, D. K. I., Bellei, C., Robinson, T., & Leiserson, C. E. (2019). *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics.* KDD Workshop on Anomaly Detection in Finance. [arXiv:1908.02591](https://arxiv.org/abs/1908.02591)
- Kipf, T. N., & Welling, M. (2017). *Semi-Supervised Classification with Graph Convolutional Networks.* ICLR.
- Hamilton, W. L., Ying, R., & Leskovec, J. (2017). *Inductive Representation Learning on Large Graphs.* NeurIPS.
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS.
- Ying, R., Bourgeois, D., You, J., Zitnik, M., & Leskovec, J. (2019). *GNNExplainer: Generating Explanations for Graph Neural Networks.* NeurIPS.
- Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions.* NeurIPS.
- Lundberg, S. M., et al. (2020). *From Local Explanations to Global Understanding with Explainable AI for Trees.* Nature Machine Intelligence, 2, 56–67.
- Fey, M., & Lenssen, J. E. (2019). *Fast Graph Representation Learning with PyTorch Geometric.* ICLR Workshop on Representation Learning on Graphs and Manifolds.
- Mitchell, M., et al. (2019). *Model Cards for Model Reporting.* Proceedings of FAT\* 2019.

## Data, licences and AI assistance

- **Dataset.** The Elliptic Data Set was released by Elliptic with the MIT-IBM Watson AI Lab. Use it under the terms published with the dataset on Kaggle. It is not redistributed here.
- **Libraries.** PyTorch, PyTorch Geometric, LightGBM, scikit-learn, NumPy, SciPy, pandas, NetworkX, Matplotlib and python-docx.
- **AI assistance.** The code, experiments and documentation were produced with Claude Code (Anthropic's AI coding assistant) under the author's direction, as described in the report's disclosure section. The author is responsible for them.
