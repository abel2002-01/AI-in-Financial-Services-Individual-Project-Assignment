| Strategy (LightGBM AF+G) | TEST F1 | PR-AUC | F1 steps 35-42 | F1 steps 43-49 |
|:---|---:|---:|---:|---:|
| static: trained once on steps 1-34 | 0.829 | 0.812 | 0.919 | 0.031 |
| retrain every step, labels 5 steps late | 0.825 | 0.826 | 0.908 | 0.033 |
| retrain every step, labels immediate | 0.841 | 0.908 | 0.921 | 0.098 |
