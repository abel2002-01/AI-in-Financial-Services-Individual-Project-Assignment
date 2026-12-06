# Anti-Money Laundering with Graph Neural Networks on the Elliptic Bitcoin Graph

**Student:** Abel Adissu Tsegaye · **ID:** GSR/7389/18 · Selected Topics in AI (MSc), AI in Financial Services, Project 3 · Addis Ababa University · December 2026 · **Code:** github.com/abel2002-01/AI-in-Financial-Services-Individual-Project-Assignment

## 1. Problem and industry link

Money laundering hides the criminal origin of funds by moving them through layers of transactions. Regulated firms must monitor payments and report suspicious ones, and every alert costs analyst time. This project serves finance's job of **moving money (payments)**, on its risk side: keeping criminal funds out of the payment system, as anti-money-laundering law requires. **Industry precedent:** HSBC adopted Google Cloud's *AML AI*, which scores risk from transactions and relationships instead of fixed rules. HSBC reports finding 2–4× more suspicious activity than its previous system with 60% fewer alerts (vendor-reported figures; Google Cloud; HSBC). Elliptic, a blockchain-analytics firm, released the dataset used here together with the first GCN study (Weber et al., 2019). **Formulation:** node classification on a transaction graph. Each node is a Bitcoin transaction, each directed edge a flow of coins, and the model outputs P(illicit) for every transaction. An alert is raised when the score passes a threshold chosen on validation data.

| Challenge (most important first) | Why it applies here | How the design handles it |
|---|---|---|
| **C2** drift and adversaries | a dark market shut down at step 43; launderers adapt | temporal split; F1 per time step; feature-drift check (A1); retraining (A5); camouflage attack (§5) |
| **C3** delayed and biased labels | 77% of nodes unlabelled; labels come late, from Elliptic's heuristics | unknown nodes pass messages but stay out of loss and metrics; label-delay experiment (A5) |
| **C1** imbalance, asymmetric costs | 9.8% of labelled transactions are illicit; a missed launderer costs more than a false alarm | class-weighted loss; PR-AUC; threshold chosen on VAL; alert volume at fixed recall |
| **C5** explainability and fairness | every suspicious-activity report must be justified; false alarms hurt legitimate users | TreeSHAP reason codes; GNNExplainer; false-alarm audit by segment (§5) |
| **C6** latency and scale | transactions must be scored as they arrive | per-time-step graph features; latency measured (§4) |

C4 (low signal-to-noise) matters less: before the shutdown the best model reaches F1 0.92.

## 2. Data and baseline

**Data.** The Elliptic dataset has 203,769 transactions and 234,355 edges over 49 time steps about two weeks apart; no edge crosses time steps. Each transaction has 93 local and 72 aggregated (one-hop) anonymised features (AF = 165). 4,545 transactions are illicit, 42,019 licit and the rest unknown. The time step is not used as a feature.

**Leakage-free temporal protocol.** We train on steps 1–34 and test on steps 35–49, the split Weber et al. used. Every choice is made inside the training period:
1. Hyper-parameters, the number of boosting rounds or epochs (by early stopping on validation PR-AUC) and the **decision threshold** (maximising validation F1) are chosen on FIT = steps 1–24 → VAL = steps 25–34.
2. The chosen model is refit on steps 1–34 and scored once on TEST.

The illicit share falls from 19.8% on VAL to 6.5% on TEST, so a VAL-tuned threshold is set too low for TEST (A2). We keep it, because moving the threshold after seeing TEST would leak. We also report threshold-free metrics, PR-AUC and alert volume at fixed recall, which match how a bank sets its threshold in practice: by analyst capacity.

GNNs train on the **induced subgraph of the training steps**, so no future node takes part in a training forward pass. Scalers are fitted on training rows, and graph features are computed per time step. Unit tests verify all of this. One example: the graph features of training nodes are identical whether or not the test-period nodes exist.

**Baselines** (same protocol, 5 seeds):
- logistic regression with balanced class weights
- random forest (500 trees), the strongest model in Weber et al.
- **LightGBM** tuned by a 30-configuration random search, on the 93 local features (LF), on AF, and on **AF+G**

AF+G is the *graph-features GBM*. G adds 285 per-time-step graph features (labels never used): in- and out-degree, PageRank, 2-hop reach, mean neighbour degree, and means of the local features over in-neighbours, out-neighbours and the 2-hop neighbourhood. It gives the trees the same 2-hop information a 2-layer GNN sees.

## 3. Method and experiments

**Models (PyTorch Geometric):**
- **GCN** (Kipf & Welling, 2017): averages a node with its neighbours.
- **GraphSAGE** (Hamilton et al., 2017): keeps a separate weight for the node's own features, and is inductive, so it scores unseen graphs.
- an **MLP** of the same size that ignores edges, as the "is the graph useful?" control.

All three have 2 layers, ReLU and dropout, are trained full-batch with 0.3 : 0.7 class-weighted cross-entropy and Adam (learning rate 0.01, weight decay 5·10⁻⁴), use undirected message passing, and stop early on VAL PR-AUC. Hidden size {64, 128} × dropout {0.2, 0.5} is tuned on FIT → VAL. Unknown-label nodes pass messages but are excluded from the loss.

**Metrics:** illicit precision, recall and **F1** at the VAL threshold; PR-AUC and ROC-AUC; and **alert volume at fixed recall**, the number of transactions analysts must review to catch a given share of illicit ones, counted among labelled and among all test transactions.

**Ablations:**
- A1: LF vs AF features
- A2: VAL-tuned vs 0.5 threshold, and class weighting
- A3: random vs temporal split
- A4: LightGBM + GraphSAGE embeddings, Weber et al.'s hybrid
- A5: retraining every step with a 0- or 5-step label delay
- A6: a fairer chance for the GNNs: robust input transforms (clipping, rank-Gauss), fitted on training rows only

**Error analysis:** F1 per time step, which illicit transactions each model catches or misses, and latency.

## 4. Results

**Table 1.** TEST = time steps 35–49, mean ± std over 5 seeds. The alert columns give the transactions analysts must review to reach the stated recall, counted among labelled / among all test-period transactions.

| Model | Illicit F1 | Precision | Recall | PR-AUC | Alerts for 70% recall | Alerts for 80% recall |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression (AF) | 0.406 ± 0.000 | 0.383 | 0.433 | 0.279 | 2,420 / 18,628 | 3,625 / 28,131 |
| Random forest (AF) | 0.750 ± 0.023 | 0.766 | 0.736 | 0.798 | 768 / 3,182 | 3,160 / 30,227 |
| LightGBM (AF) | 0.785 ± 0.009 | 0.840 | 0.738 | 0.804 | 765 / 2,825 | 2,844 / 27,543 |
| **LightGBM (AF+G), graph-features GBM** | **0.826 ± 0.004** | 0.947 | 0.732 | 0.810 | 766 / 2,856 | 2,581 / 26,478 |
| MLP (AF), no graph | 0.570 ± 0.012 | 0.528 | 0.625 | 0.500 | 1,675 / 9,480 | 3,962 / 26,198 |
| GCN (AF) | 0.549 ± 0.108 | 0.642 | 0.483 | 0.533 | 2,237 / 13,349 | 4,433 / 25,307 |
| GraphSAGE (AF) | 0.603 ± 0.045 | 0.680 | 0.546 | 0.624 | 1,892 / 11,017 | 3,561 / 22,694 |

![Figure 1. (a) Illicit F1 by model. (b) F1 per test time step for the three headline models; the vertical line marks the dark-market shutdown.](../results/figures/report_main.png){w=6.8}

**Main result: the graph-features GBM wins, and most of the GNNs' deficit is preprocessing.** LightGBM on AF+G is the best model: F1 0.826 ± 0.004 at 0.947 precision. Under the protocol fixed before seeing results, GraphSAGE (0.603 ± 0.045) and GCN (0.549 ± 0.108) stay below the random forest. GCN is unstable: seeds 0, 3 and 4 reach 0.62–0.63, the level Weber et al. report, but seed 1 scores 0.53 and seed 2 stops at epoch 25 with 0.35. Ablation A6 finds the main cause: the features are heavy-tailed. With rank-Gauss inputs fitted on training rows, which validation also prefers, GraphSAGE reaches 0.770 and GCN 0.718 (seeds 0–2), still below LightGBM. Message passing adds nothing reliable. With the same inputs, an MLP that ignores the edges scores 0.789, level with LightGBM on the same AF features (0.785). The graph helps as tree features instead: ours add +0.041 F1 to LightGBM and carry 31% of its SHAP importance. The graph is sparse (mean degree 2.3; 54% of illicit transactions have at most one neighbour). This matches Weber et al., where the random forest beat the GCN.

**Alert volume.** LightGBM reaches 70% recall with 766 labelled alerts at 99% precision; GraphSAGE needs 1,892. Beyond about 73% recall the trees hit a cliff. The remaining illicit transactions are hard pre-shutdown cases and, in the last 20%, mostly (63%) post-shutdown ones, ranked among thousands of licit transactions. Reaching 80% recall takes 22,700–30,200 alerts among all test-period transactions for every model in Table 1.

**Drift (C2) and label delay (C3).** Before the dark-market shutdown LightGBM scores F1 0.917 (steps 35–42); after it, 0.030 (steps 43–49). Every model collapses the same way, and 98% of the post-shutdown illicit transactions are missed by both LightGBM and GraphSAGE. Model choice matters far less than this shift.

**Table 2.** Ablations (TEST F1 unless stated; A2–A6 use seeds 0–2, so their baselines differ slightly from Table 1).

| Ablation | Result |
|---|---|
| A1: LF → AF features | LightGBM 0.742 → 0.785, but MLP 0.741 → 0.570 and GraphSAGE 0.659 → 0.603 (GCN 0.388 → 0.549). The aggregated features drift: 10.1% of test rows have a value beyond 10 training std (2.7% in training). This hurts neural networks with standardised inputs, not trees (see A6). |
| A2: threshold tuned on VAL vs 0.5 | random forest 0.750 vs 0.817, LightGBM 0.826 vs 0.832, neural models within ±0.012. VAL is 19.8% illicit, TEST 6.5%: thresholds do not transfer across prevalence shift. |
| A2: class weights | GraphSAGE none / 0.3 : 0.7 / balanced: 0.589 / 0.585 / 0.580; LightGBM `scale_pos_weight` 1 / 9.64: 0.829 / 0.823. The tuned threshold absorbs the weighting. |
| A3: random vs temporal split | LightGBM 0.829 → **0.958**, GraphSAGE 0.585 → **0.908**. The leaky split inflates both and shrinks the gap from 0.24 to 0.05. |
| A4: LightGBM (AF) + GraphSAGE embeddings | 0.787 → 0.804, but PR-AUC 0.803 → 0.786; still below AF+G (0.826). |
| A5: retrain LightGBM (AF+G) every step | PR-AUC 0.812 → 0.908 with immediate labels, but only 0.826 with a 5-step label delay; F1 after step 43 only 0.031 → 0.098. |
| A6: robust inputs, main hyper-parameters | Rank-Gauss inputs lift the MLP 0.564 → **0.789**, GraphSAGE 0.585 → **0.770** and GCN 0.497 → **0.718**, and remove GCN's instability (± 0.113 → ± 0.009). Clipping alone helps little: the problem is the heavy tails, not only out-of-range values. VAL PR-AUC prefers rank-Gauss for all three. After step 43 every model still scores ≤ 0.03. |
| A6: tuning budget (GNNs 4 configurations, LightGBM 30) | VAL PR-AUC varies by at most 0.022 within each GNN's grid (0.009 across LightGBM's 30 configurations), but by up to 0.10 between input transforms (GCN): the inputs mattered more than the search budget. |

**Error analysis.** Of the 1,083 illicit test transactions (seed 0), both models catch 571, LightGBM alone 223 and GraphSAGE alone only 2. The 287 missed by both include 166 of the 169 post-shutdown cases. Missed cases have more illicit labelled neighbours than caught ones (47% vs 32%): new illicit clusters. LightGBM raises 38 false alarms at its threshold, GraphSAGE 151. Scoring is fast: about 0.02 ms per transaction for LightGBM, including the graph features (C6).

## 5. Responsible-AI check

**Explainability (C5).** Every LightGBM alert gets TreeSHAP reason codes, for example `local_53 = −0.49 (+2.61 log-odds)`. The |SHAP| mass is 48% local features, 31% our neighbour means, 21% Elliptic's aggregates and 0.4% structure. The features are anonymised, so codes must be mapped to business meaning before they can support a SAR. A false alarm in step 44 has the same top reasons as true alerts, so analysts must check context. GNNExplainer shows which edges a GraphSAGE alert relies on, but removing every edge changes only 2.1% of GraphSAGE's decisions.

**Robustness (seed 0, perturbing TEST only).** Gaussian noise with σ equal to 2% of a feature's standard deviation drops LightGBM's F1 from 0.829 to 0.156. That is small next to the standard deviation, but the features are heavy-tailed: σ is about twice a typical feature's interquartile range (≈ 0.01), the narrow band where the trees split. GraphSAGE is unaffected (0.639). Three camouflage edges per illicit transaction, to random licit or unknown ones, drop GraphSAGE from 0.634 to 0.458, while LightGBM keeps 0.820 (somewhat optimistic, because Elliptic's aggregates cannot be recomputed). Removing edges hurts neither model.

![Figure 2. Robustness on TEST (seed-0 models): illicit F1 under feature noise, edge dropping and camouflage edges. Each model fails on a different perturbation.](../results/figures/robustness.png){w=6.0}

**Fairness and harm.** The data has no demographic or geographic attributes, so group fairness cannot be measured. As a proxy we audited who receives the false alarms (seed 0). There is no guilt by association: at 80% recall, legitimate transactions next to a known illicit one are flagged less often than other legitimate ones (0.4× the rate for LightGBM, 0.7× for GraphSAGE). GraphSAGE's false alarms do depend on graph position, though: it flags 22.8% of legitimate transactions with 2–4 neighbours against 12.5% of those with at most one, while LightGBM's rate is flat (9–11%). The main harm is false positives: frozen funds and the "de-risking" of whole customer groups. The model therefore only ranks transactions for analysts, who decide. A bank deployment must repeat this audit by segment, country and corridor, and offer an appeal route.

**How could it fail, who would notice, what happens then?**

| Failure | Who would notice | What happens, and the mitigation |
|---|---|---|
| Drift, as after step 43: recall falls to almost zero, silently | nobody at first; then monitoring of the alert rate and confirmed-case rate; finally auditors | missed laundering, fines. Mitigation: drift monitoring, fast labels plus retraining (A5), rules as a backstop |
| Data-quality shift (rounding, units, a pipeline bug) | feature-distribution checks; a sudden drop in alert volume | LightGBM goes quiet (noise σ = 2% of a std: F1 0.83 → 0.16). Mitigation: input validation, PSI alarms, fallback rules |
| Camouflage edges added by launderers | red-team tests; investigators | GraphSAGE is evaded (0.63 → 0.46). Mitigation: do not rely on the GNN alone; adversarial tests before each release |
| False positives on legitimate users | customers; complaints teams | frozen funds, de-risking. Mitigation: human review, reason codes, an appeal route |

## 6. Model card (summary; full card in `report/MODEL_CARD.md`)

| Field | Content |
|---|---|
| Model | LightGBM (AF+G): 450 features, 127 leaves, learning rate 0.05, 317–464 trees by early stopping. Recommended. GraphSAGE (AF) is the graph-native alternative. |
| Intended use | ranking Bitcoin transactions for review by AML analysts; decision support only |
| Out of scope | automatic blocking or freezing; judgements about people; other blockchains or bank data without revalidation |
| Data | Elliptic; trained on steps 1–34, tested on 35–49; 77% unlabelled; labels from Elliptic's heuristics |
| Performance | F1 0.826 ± 0.004, precision 0.947, PR-AUC 0.810; 766 labelled alerts for 70% recall; F1 0.917 before and 0.030 after step 43 |
| Limitations | drift; delayed and biased labels; anonymised features; fragile to small feature noise |
| Ethics | false positives harm users; no protected attributes, so false alarms were audited by graph position instead (no guilt by association); human in the loop; appeal route |

## References

Weber M. et al. (2019) Anti-Money Laundering in Bitcoin: Experimenting with GCNs for Financial Forensics, KDD-ADF workshop, arXiv:1908.02591 · Elliptic Data Set, kaggle.com/datasets/ellipticco/elliptic-data-set · Kipf T., Welling M. (2017) GCN, ICLR · Hamilton W. et al. (2017) GraphSAGE, NeurIPS · Ke G. et al. (2017) LightGBM, NeurIPS · Lundberg S., Lee S.-I. (2017) SHAP, NeurIPS · Lundberg S. et al. (2020) TreeSHAP, Nature Machine Intelligence · Ying R. et al. (2019) GNNExplainer, NeurIPS · Mitchell M. et al. (2019) Model Cards for Model Reporting, ACM Conf. on Fairness, Accountability and Transparency · Fey M., Lenssen J. (2019) PyTorch Geometric · Paszke A. et al. (2019) PyTorch, NeurIPS · Pedregosa F. et al. (2011) scikit-learn, JMLR · other libraries: NumPy, SciPy, pandas, NetworkX, Matplotlib, python-docx · Google Cloud, *Fighting money launderers with artificial intelligence at HSBC*, cloud.google.com/blog/topics/financial-services/how-hsbc-fights-money-launderers-with-artificial-intelligence (accessed 6 Dec 2026) · HSBC, *Harnessing the power of AI to fight financial crime*, hsbc.com/news-and-views/views/hsbc-views/harnessing-the-power-of-ai-to-fight-financial-crime (accessed 6 Dec 2026).

**AI-assistance disclosure.** I used Claude Code (Anthropic's AI coding assistant, model Claude Opus 5.5) extensively. Working from the assignment brief and an experimental plan I approved, it wrote the code, ran the experiments and drafted this report and the repository documentation. I reran the unit tests and the demo on my machine, checked the reported numbers against the files in `results/`, and studied the code so that I can explain every step. I am responsible for all code and claims.
