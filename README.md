# Anti-money laundering with graph neural networks on the Elliptic Bitcoin graph

**Project 3, AI in Financial Services (Selected Topics in AI, MSc), Addis Ababa University**

Can a graph neural network (GCN or GraphSAGE) detect illicit Bitcoin transactions better than a well-tuned gradient-boosting model with hand-made graph features? This repository answers the question honestly:

- under a strict **temporal split** (train on time steps 1–34, test on 35–49)
- with the brief's metrics: **illicit-class F1** and **alert volume at fixed recall**
- with ablations, an error analysis and a responsible-AI check

<!-- HEADLINE-START -->
### Headline results

The test period is time steps 35–49. Each number is the mean ± std over 5 seeds. Every model follows the same leakage-free protocol. The full tables are in [results/RESULTS.md](results/RESULTS.md).

| Model | Illicit F1 | Precision | Recall | PR-AUC | Alerts to catch 80% of illicit (labelled / all test tx) |
|---|---:|---:|---:|---:|---:|
| **LightGBM, AF + our graph features** (the graph-features GBM) | **0.826 ± 0.004** | 0.947 | 0.732 | 0.810 | **2,581** / 26,478 |
| LightGBM, AF (165 dataset features) | 0.785 ± 0.009 | 0.840 | 0.738 | 0.804 | 2,844 / 27,543 |
| Random forest, AF | 0.750 ± 0.023 | 0.766 | 0.736 | 0.798 | 3,160 / 30,227 |
| GraphSAGE, AF | 0.603 ± 0.045 | 0.680 | 0.546 | 0.624 | 3,561 / **22,694** |
| MLP (same network, no graph), AF | 0.570 ± 0.012 | 0.528 | 0.625 | 0.500 | 3,962 / 26,198 |
| GCN, AF | 0.549 ± 0.108 | 0.642 | 0.483 | 0.533 | 4,433 / 25,307 |
| Logistic regression, AF | 0.406 ± 0.000 | 0.383 | 0.433 | 0.279 | 3,625 / 28,131 |

**What the results say**

1. **The graph-features GBM beats both GNNs.** Under the main protocol the margin is more than 0.2 F1. Ablation A6 shows that most of it is preprocessing: with rank-Gauss inputs, which validation also prefers, GraphSAGE reaches 0.770 and GCN 0.718 (seeds 0–2), still below LightGBM. This agrees with Weber et al. (2019), where a random forest also beat the GCN.
2. **Message passing adds little on this data.** With the same rank-Gauss inputs, an MLP that ignores the edges scores 0.789, as high as GraphSAGE. On local features with standard inputs it beats GraphSAGE too (0.741 vs 0.659). Removing every test edge changes GraphSAGE's decision for only 2.1% of transactions. Our hand-made graph features, on the other hand, add +0.041 F1 to LightGBM.
3. **The temporal split matters.** A random split, the leaky shortcut, inflates LightGBM's F1 from 0.829 to 0.958 and GraphSAGE's from 0.585 to 0.908 (seeds 0–2). It would also have hidden most of the gap between them.
4. **Drift dominates everything.** After the dark-market shutdown at time step 43, LightGBM's F1 falls from 0.917 (steps 35–42) to 0.030 (steps 43–49). Every other model collapses the same way.
5. **Alert volume:** LightGBM catches 70% of the illicit test transactions with 766 alerts among labelled transactions, at 99% precision. Beyond about 73% recall the remaining illicit transactions (hard cases, many from after the shutdown) are ranked among many licit ones, so reaching 80% takes 2,581 alerts.
6. **Responsible AI:** every LightGBM alert comes with SHAP reason codes. Feature noise with σ = 2% of a standard deviation breaks LightGBM (F1 0.829 → 0.156); because the features are heavy-tailed, that is about twice a typical feature's spread. Three fake edges per illicit transaction break GraphSAGE (0.634 → 0.458). A false-alarm audit finds no guilt by association, but GraphSAGE's false alarms concentrate on transactions with 2–4 neighbours.
<!-- HEADLINE-END -->

**Documents**
- [docs/GUIDE.md](docs/GUIDE.md): the detailed explanation of everything (start here)
- [docs/CODE_WALKTHROUGH.md](docs/CODE_WALKTHROUGH.md): every file and function
- [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md): the 5-minute demo
- [results/RESULTS.md](results/RESULTS.md): all result tables (generated)
- [report/REPORT.md](report/REPORT.md) / `report/REPORT.docx`: the 4-page report
- [report/MODEL_CARD.md](report/MODEL_CARD.md): the model card

---

## 1. Setup

You need Python **3.12** (tested on 3.12.10, Windows 11, CPU only; a GPU is not needed) and about 1.5 GB of disk space (packages plus data).

**Windows (PowerShell)**
```powershell
cd path\to\this\repo
py -3.12 -m venv .venv            # or: python -m venv .venv  (if python is 3.12)
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install --no-cache-dir -r requirements.txt
```

**Linux / macOS**
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # on Linux, see the note on CPU torch below
```

> On Linux, `pip install torch` pulls the large CUDA build. For CPU-only, run first:
> `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`

## 2. Get the data

```powershell
python main.py download
```
This downloads the three zipped CSVs of the Elliptic dataset (~153 MB) from the public mirror used by PyTorch Geometric (`https://data.pyg.org/datasets/elliptic`). It checks their sizes, parses them, verifies the published statistics (203,769 transactions, 234,355 edges, 4,545 illicit, 42,019 licit, 49 time steps) and caches the arrays in `data/processed/elliptic.npz`.

*Alternative:* download `elliptic_txs_features.csv`, `elliptic_txs_classes.csv` and `elliptic_txs_edgelist.csv` from Kaggle ("ellipticco/elliptic-data-set") into `data/raw/`; they are used automatically.

## 3. Run

| Command | What it does | Measured time |
|---|---|---|
| `python main.py eda` | dataset statistics and figures | 15 s |
| `python main.py baselines` | logistic regression, random forest, LightGBM on LF / AF / AF+G (tuned, 5 seeds) | 47 min |
| `python main.py gnn` | MLP, GCN, GraphSAGE (tuned; 5 seeds on AF, 3 on LF) | 70 min |
| `python main.py ablations` | A2 threshold and class weights, A3 random split, A4 hybrid, A5 retraining, A6 robust inputs for the neural models | 90 min |
| `python main.py analysis` | main tables, alerts at recall, drift per time step, error analysis, latency, `results/RESULTS.md` | 20 s |
| `python main.py rai` | SHAP reason codes, GNNExplainer, robustness tests, false-alarm audit by graph position | 1.5 min |
| `python main.py all` | all of the above, in order | about 3.5 h |
| `python main.py demo` | **live demo**: alert card plus an explanation figure for one test transaction | 10 s |
| `python main.py report` | builds `report/REPORT.docx` (+ PDF preview) from `report/REPORT.md` | 10 s |
| `python -m pytest` | 11 leakage and metric tests | 20 s |

Times were measured on a laptop with an 8-core Ryzen 7 7735HS, CPU only, with 4–8 threads per step. The data download (about 153 MB) is extra. The two LightGBM searches (on AF and on AF+G) take most of the baselines step. In the ablations step, the random-split GraphSAGE runs (A3) and the input-transform runs (A6) take about 30 min each.

Useful options:
- `--quick`: 1 seed and tiny search spaces, written to `results_quick/`. Use it to check that everything works (~10–15 min for `all`).
- `--only ...`: run part of a step. Examples:
  - `python main.py baselines --only lgbm_AFG`
  - `python main.py gnn --only sage` (tuning plus both feature sets) or `--only sage_LF` (only the local-feature runs, reusing the saved tuning)
  - `python main.py ablations --only threshold class_weight random_split hybrid retraining`
  - `python main.py ablations --only gnn_inputs` (A6: rank-Gauss and clipped inputs). If it is interrupted, running the same command again keeps the models already finished.
  - Optional, not part of `ablations` or `all`, and not run for the reported results: `python main.py ablations --only gnn_search_sage` or `--only gnn_search_gcn`. Each gives one GNN the same 30-configuration search as LightGBM. It takes roughly 1–2 h and needs about 3 GB of free memory, and if it is interrupted, running it again keeps the configurations already finished.
  - `python main.py rai --only shap gnnexplainer robustness segments`
- `--threads N`: CPU threads (default 8).
- `python main.py demo --tx <txId>`: explain a specific transaction from time steps 35–49.

The three GNN architectures are independent. To save time, run them in separate terminals (`--only mlp`, `--only gcn`, `--only sage`) if your machine has enough memory (about 2.5 GB per process).

## 4. Outputs

| Path | Content |
|---|---|
| `results/RESULTS.md` | every table in one file |
| `results/tables/*.md, *.csv` | individual tables |
| `results/figures/*.png` | all figures (EDA, main F1, per-step drift, PR curves, alerts vs recall, training curves, SHAP, GNNExplainer, robustness, retraining) |
| `results/metrics/runs/<model>.json` | per-model tuned parameters and per-seed metrics |
| `results/scores/<model>__s<seed>.npz` | test-period scores (analysis never retrains) |
| `results/models/` | `lgbm_AFG__s0.txt` and `sage_AF__s0__*.pt`, used by `rai` and `demo` |

## 5. Repository structure

```
main.py                    command-line entry point
amlgnn/
  config.py                paths, seeds, split boundaries, search spaces
  data.py                  download, parse, sanity checks, cache
  split.py                 temporal split, induced subgraphs, (leaky random split for A3)
  graph_features.py        per-time-step graph features for the GBM
  metrics.py               F1, PR-AUC, threshold on VAL, alerts at fixed recall, per-step metrics
  models_tabular.py        logistic regression, random forest, LightGBM
  models_gnn.py            MLP, GCN, GraphSAGE and their training loop
  explain.py               TreeSHAP reason codes, GNNExplainer
  robustness.py            noise / edge-drop / camouflage perturbations, timing
  plots.py                 figures
  experiments/             one module per step: common (the protocol), eda, baselines, gnn,
                           ablations, analysis, rai, demo
tests/                     leakage tests and metric tests
docs/                      GUIDE, CODE_WALKTHROUGH, DEMO_SCRIPT
report/                    REPORT.md (+ .docx), MODEL_CARD.md, build_docx.py
results/                   everything the pipeline produces
```

## 6. Reproducibility

- Fixed seeds: 0–4 for the main models and 0–2 for ablations (`amlgnn/config.py`). Python, NumPy and PyTorch are seeded in `utils.set_seed`.
- LightGBM runs with `deterministic=True`, `force_row_wise=True` and a fixed thread count. PyTorch runs on CPU with `use_deterministic_algorithms(True)`. Re-running a step reproduces the same numbers.
- Exact package versions are pinned in `requirements.txt`.
- No decision uses the test period: hyper-parameters, epochs and thresholds are all chosen on VAL (steps 25–34), and `tests/test_no_leakage.py` checks the split, the subgraphs, the scaler and the graph features.

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `py` launches Python 3.14 and torch fails to install | create the venv with Python 3.12 explicitly (`py -3.12 -m venv .venv`) |
| `MemoryError`, "Unable to allocate" or `RuntimeError: bad allocation` | each step needs about 2–3 GB. Close other heavy programs and run one step at a time; on Windows the cause is usually the commit limit (RAM + page file), not physical RAM. Finished runs are saved, so rerun only the missing part with `--only` |
| disk almost full | `pip cache purge` frees pip's download cache; install with `--no-cache-dir` |
| `OSError` loading `lib_lightgbm.dll` | install the Microsoft Visual C++ Redistributable (x64) |
| `FileNotFoundError: ... run python main.py download first` | run the download step |
| demo says the txId is not in the test period | pick a transaction from time steps 35–49 (or run `python main.py demo` without `--tx`) |

## 8. Publishing to GitHub

The project is a local git repository. To publish it:
```powershell
# 1. commit any local changes first
git add -A
git commit -m "Describe the change"
# 2. create an EMPTY repository on github.com (no README, no .gitignore, no licence), then:
git remote add origin https://github.com/<your-user>/<repo-name>.git
git branch -M main
git push -u origin main
```
On the first push, Git for Windows opens a browser window to sign in to GitHub. `data/` and `.venv/` are not committed: the data is downloaded by `python main.py download`.

## 9. Data, licences and citations

- **Dataset:** Elliptic Data Set (Elliptic, with the MIT-IBM Watson AI Lab), described in Weber et al. (2019), *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics*, KDD Workshop on Anomaly Detection in Finance, arXiv:1908.02591. Use it under the terms published with the dataset (Kaggle page). The data is not redistributed in this repository.
- **Libraries:** PyTorch, PyTorch Geometric (Fey & Lenssen, 2019), LightGBM (Ke et al., 2017), scikit-learn, NumPy, SciPy, pandas, NetworkX, Matplotlib, python-docx.
- **Methods:** GCN (Kipf & Welling, 2017), GraphSAGE (Hamilton et al., 2017), GNNExplainer (Ying et al., 2019), SHAP/TreeSHAP (Lundberg & Lee, 2017; Lundberg et al., 2020).
- **AI assistance:** the code, the experiments and the documentation were produced with Claude Code (Anthropic's AI coding assistant) under the author's direction, as described in the report's disclosure section. The author is responsible for them.
#   A I - i n - F i n a n c i a l - S e r v i c e s - I n d i v i d u a l - P r o j e c t - A s s i g n m e n t  
 