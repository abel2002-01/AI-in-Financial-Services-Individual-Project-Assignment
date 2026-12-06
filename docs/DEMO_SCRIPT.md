# 5-minute demo script

**Goal:** in 5 minutes, show that you understand the problem, that your evaluation is honest (temporal split), what the result is, and how the model's alerts can be explained and could fail. Practise once with a timer.

## Before the session (5 minutes of setup)

1. Open a terminal in the project folder and run `.venv\Scripts\activate`.
2. Run `python main.py demo` once. It takes about 10 s and makes sure everything is cached. It always picks the same transaction, 96929263 (time step 40). To show another one, use `python main.py demo --tx <txId>` with any txId from steps 35–49.
3. Open these files in tabs, in this order:
   1. `results/figures/eda_class_counts.png`
   2. `results/figures/main_f1.png`
   3. `results/figures/per_step_f1.png`
   4. `results/figures/alerts_vs_recall.png`
   5. `results/figures/demo_tx<id>.png` (created by the demo)
   6. `results/figures/robustness.png`
   7. `results/RESULTS.md`
4. **Backup:** if the live command fails, show the saved demo figure and the reason-code table in `results/tables/reason_codes.md`.

## Timeline

<!-- TIMELINE-START -->
| Time | Show | Say (in your own words) |
|---|---|---|
| **0:00–0:30** | the README headline table | "Project 3: anti-money laundering on the Elliptic Bitcoin graph. Question: does a graph neural network beat a well-tuned gradient-boosting model that is given hand-made graph features? This serves the job of keeping the payment system safe and compliant. The industry precedent is HSBC with Google Cloud's AML AI: model-based risk scoring that found 2–4 times more suspicious activity with about 60% fewer alerts." |
| **0:30–1:15** | `eda_class_counts.png` | "204,000 transactions, 234,000 money-flow edges, 49 time steps two weeks apart. Only 23% are labelled, and 9.8% of those are illicit. The illicit share swings over time, and a dark market shut down at step 43. So I use a **temporal split**: train on steps 1–34, test on 35–49. Every choice, including the alert threshold, is made on steps 25–34. Eleven automated tests check that no future information leaks in." |
| **1:15–2:15** | `main_f1.png`, then `alerts_vs_recall.png` | "LightGBM with our graph features reaches illicit F1 **0.826**. GraphSAGE reaches **0.603** and GCN **0.549**. Most of that gap turned out to be preprocessing: with rank-Gauss inputs, which validation also prefers, GraphSAGE reaches 0.77. But an MLP that ignores the edges reaches 0.79 with the same inputs, so the graph itself adds nothing, and LightGBM still wins, as in Weber et al. In alert terms: LightGBM catches 70% of illicit transactions with 766 alerts at 99% precision; the main GraphSAGE needs 2.5 times as many." |
| **2:15–3:00** | `per_step_f1.png` | "The real problem is drift. LightGBM has an F1 of 0.92 before step 43 and 0.03 after it, and every model collapses the same way. After the dark market's shutdown, illicit behaviour changed. And with a random split instead of a temporal one, LightGBM would report 0.96 instead of 0.83, and GraphSAGE 0.91 instead of 0.59: almost a tie. That is the leakage the brief warns about." |
| **3:00–4:15** | terminal: `python main.py demo` | "Here is one test transaction scored live: number 96929263 in step 40. Both models raise an alert. The reason codes are SHAP contributions: local_53 pushed the score up by 2.2 log-odds. The figure shows GNNExplainer's view: which neighbours and edges mattered. One caveat: the features are anonymised, so a real deployment must map them to business meaning before an analyst can use them." |
| **4:15–5:00** | `robustness.png`, then the failure table in `MODEL_CARD.md` | "How could it fail? I tested it. Noise of 2% of a feature's standard deviation switches LightGBM off, from 0.83 to 0.16 F1. Because the features are heavy-tailed, that is about twice a feature's typical spread: a data-quality incident. Three fake edges per illicit transaction cut GraphSAGE from 0.63 to 0.46: that's a cheap camouflage attack. The worst failure is silent drift: nobody notices until auditors do. So the model only ranks alerts for humans, and the alert rate and the confirmed-case rate are monitored every period. Thank you." |
<!-- TIMELINE-END -->

## If you are short on time
Drop the robustness slide; keep the temporal split, the main result, the dark-market drift and the live alert.

## Likely questions
See [GUIDE.md §11](GUIDE.md#11-questions-you-may-be-asked) for questions and answers.
