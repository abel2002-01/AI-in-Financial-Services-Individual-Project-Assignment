# Model card: AML transaction-risk scorer (Elliptic, LightGBM AF+G and GraphSAGE)

*Format after Mitchell et al. (2019), "Model Cards for Model Reporting".*

## Model details
- **Models:**
  - **LightGBM (AF+G)**: gradient-boosted trees on 165 dataset features plus 285 per-time-step graph features. This is the recommended model. Its tuned settings are 127 leaves, learning rate 0.05, feature fraction 0.3 and no class weighting, with 317–464 trees chosen by early stopping, depending on the seed.
  - **GraphSAGE (AF)**: a 2-layer graph neural network with mean aggregation, hidden size 128 and dropout 0.2, kept as the graph-native alternative.
- **Developed by:** Abel Adissu Tsegaye (MSc, Addis Ababa University), for the course project *AI in Financial Services*, Project 3.
- **Version / date:** 1.0, December 2026. Code: this repository (`amlgnn/`), seeds 0–4.
- **Training:** steps 1–34 of the Elliptic dataset. Hyper-parameters, rounds or epochs, and the alert threshold were chosen on steps 25–34 (VAL) after fitting on steps 1–24.
- **Output:** P(illicit) in [0, 1] per transaction, and an alert if P ≥ the VAL-chosen threshold. For LightGBM each alert comes with SHAP reason codes.

## Intended use
- **Primary use:** ranking Bitcoin transactions for **human review** by AML analysts (triage). It is a decision-support tool.
- **Users:** compliance and AML investigation teams, and model-risk and validation teams.
- **Out of scope:**
  - automatic blocking or freezing of funds without human review
  - judgements about individuals
  - use on other blockchains or on bank-account data without retraining and revalidation
  - use after the illicit ecosystem changes without monitoring (see the limitations)

## Data
- **Source:** the Elliptic Data Set (Weber et al., 2019): 203,769 transactions, 234,355 directed edges, 49 time steps (~2 weeks apart).
- **Labels:** 4,545 illicit and 42,019 licit transactions; 157,205 are unknown. Labels come from Elliptic's heuristics.
- **Features:** 93 local plus 72 one-hop aggregated, all anonymised. The time step is not used as a feature.
- **Pre-processing:** standardisation (GNN) fitted on training rows only; graph features computed inside each time step; no labels used as features. Ablation A6 also tests clipping and a rank-Gauss transform for the GNNs, both fitted on training rows only.

## Metrics (TEST = time steps 35–49, mean ± std over 5 seeds)

| Metric | LightGBM (AF+G), recommended | GraphSAGE (AF) |
|---|---:|---:|
| Illicit F1 at the VAL-chosen threshold | **0.826 ± 0.004** | 0.603 ± 0.045 |
| Precision / recall at that threshold | 0.947 / 0.732 | 0.680 / 0.546 |
| PR-AUC (average precision) | 0.810 ± 0.003 | 0.624 ± 0.034 |
| ROC-AUC | 0.945 ± 0.003 | 0.899 ± 0.004 |
| Alerts to catch 70% of illicit (labelled / all test transactions) | 766 / 2,856 | 1,892 / 11,017 |
| Alerts to catch 80% of illicit (labelled / all test transactions) | 2,581 / 26,478 | 3,561 / 22,694 |
| F1 before / after the dark-market shutdown (steps 35–42 / 43–49) | 0.917 / 0.030 | 0.684 / 0.013 |
| Scoring latency, one transaction (CPU) | about 0.1 ms (graph features: about 60 ms per time step) | about 1 ms (2-hop subgraph) |

Baselines on the same protocol: random forest 0.750 ± 0.023, LightGBM without graph features 0.785 ± 0.009, logistic regression 0.406. All numbers come from `results/RESULTS.md`.

## Evaluation highlights
- **Leakage-free temporal evaluation:** trained on steps 1–34; every choice made on steps 25–34; TEST (35–49) scored once. 11 automated tests check the split, the training subgraph, the scaler and the graph features.
- **Best model:** LightGBM (AF+G) beats the random forest (0.750), LightGBM without graph features (0.785) and both GNNs (GraphSAGE 0.603, GCN 0.549). An MLP that ignores the edges beats GraphSAGE on local features (0.741 vs 0.659).
- **A fairer chance for the GNNs (ablation A6, seeds 0–2):** with rank-Gauss inputs, which validation also prefers, GraphSAGE reaches 0.770 and GCN 0.718, still below LightGBM (0.829 on the same seeds). An MLP with the same inputs reaches 0.789, so the edges add nothing.
- **Random vs temporal split:** a random split would report F1 0.958 instead of 0.829 (seeds 0–2). The honest temporal number is the one that matters.
- **Retraining:** retraining every time step helps the ranking (PR-AUC 0.812 → 0.908) only if labels arrive immediately. With a realistic 5-step label delay the gain disappears (0.826).
- **Drift:** F1 is 0.917 before step 43 and 0.030 after. The model does not detect the new illicit behaviour that follows the dark-market shutdown.
- **Threshold transfer:** VAL is 19.8% illicit and TEST 6.5%, so the VAL-chosen threshold is too low for TEST. A fixed 0.5 would give 0.832 instead of 0.826. Thresholds must be recalibrated with fresh labels.
- **Explanations:** 48% of LightGBM's evidence (|SHAP|) comes from the transaction's own features, 31% from our neighbour-mean features and 21% from the dataset's aggregated features.
- **Robustness:**
  - LightGBM resists edge removal and camouflage edges, but noise with σ = 2% of a feature's standard deviation drops its F1 from 0.829 to 0.156. The features are heavy-tailed, so this σ is about twice a typical feature's interquartile range.
  - GraphSAGE resists noise, but 3 camouflage edges per illicit transaction drop it from 0.634 to 0.458.

## Limitations
- **Drift:** after the dark-market shutdown at time step 43 every model essentially stops detecting illicit transactions. Scores must be monitored over time, and the model is not reliable on behaviour unlike its training period.
- **Labels:** the labels encode Elliptic's heuristics; patterns those heuristics miss are invisible to the model. 77% of transactions are unlabelled.
- **Anonymised features:** reason codes name features like `local_53` whose meaning is not public, so analysts must map them to business meaning in a real deployment.
- **Robustness:** LightGBM depends on fine thresholds of heavy-tailed features. Small feature noise (a data-quality incident) can sharply reduce its recall.
- **Graph camouflage:** extra edges to licit transactions lower the GNN's recall; the dataset's precomputed aggregated features cannot be recomputed, so this was only partly tested.
- **GraphSAGE inputs:** the GraphSAGE described here uses standardised inputs. A deployed GNN should use rank-Gauss inputs (A6: 0.770 vs 0.585 on seeds 0–2), and its robustness tests would then have to be repeated: it may become as sensitive to feature noise as LightGBM.

## Ethical considerations
- **False positives harm legitimate users:** frozen funds, account closures, "de-risking" of whole groups. Alerts must go to a human, and decisions must be explainable and open to appeal.
- **Fairness:** the dataset has no demographic or geographic attributes, so group fairness cannot be measured here. As a proxy, we audited false-alarm rates for licit test transactions by graph position (`results/tables/segment_audit.md`, seed 0):
  - **No guilt by association.** At 80% recall, licit transactions next to a known illicit one are flagged less often than other licit ones: 0.4× the rate for LightGBM (AF+G), 0.7× for GraphSAGE. At the deployed thresholds there are only 1–3 such false alarms per model.
  - **GraphSAGE's errors depend on graph position.** At 80% recall it flags 22.8% of licit transactions with 2–4 neighbours, against 12.5% of those with at most one. LightGBM's rate is flat (9–11%).
  - In a bank deployment the same audit must be run across customer segments, countries and corridors, before launch and regularly after.
- **Feedback loops:** investigators only label what is alerted, so the model can entrench its own blind spots. Mitigation: a share of random review, and periodic relabelling of unknown transactions.
- **Privacy:** blockchain data is public but pseudonymous. Combining scores with identity data (KYC) must follow data-protection law.

## How could it fail, who would notice, what happens then?
| Failure | Who would notice | What happens / mitigation |
|---|---|---|
| New laundering pattern (drift) → silent drop in recall | No one immediately; monitoring of alert rate and confirmed-case rate per period; later auditors or regulators | missed laundering, fines and reputational damage → drift monitoring, periodic retraining, rules as a backstop |
| Upstream data change (feature scale or units) | data-quality checks (feature distributions), sudden alert-volume change | alerts collapse or flood → input validation, PSI monitoring, automatic fallback to rules |
| Adversarial camouflage | investigators, red-team tests | sophisticated launderers evade → adversarial testing, features that are robust to added edges |
| False alarms on legitimate users | customers, complaints teams | harm to innocent users → human review, reason codes, an appeal process |
