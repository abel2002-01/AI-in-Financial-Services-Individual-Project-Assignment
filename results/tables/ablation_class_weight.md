| Model | Imbalance handling | TEST F1 @ VAL-tuned thr | TEST F1 @ 0.5 | TEST PR-AUC |
|:---|---:|---:|---:|---:|
| GraphSAGE (AF) | class weights none (1 : 1) | 0.589 ± 0.033 | 0.598 ± 0.042 | 0.617 ± 0.025 |
| GraphSAGE (AF) | class weights 0.3 : 0.7 (main) | 0.585 ± 0.038 | 0.587 ± 0.034 | 0.608 ± 0.031 |
| GraphSAGE (AF) | class weights balanced (0.552 : 5.319) | 0.580 ± 0.019 | 0.561 ± 0.018 | 0.559 ± 0.037 |
| LightGBM (AF+G) | scale_pos_weight 1.0 (main, tuned) | 0.829 ± 0.001 | 0.832 | 0.810 ± 0.003 |
| LightGBM (AF+G) | scale_pos_weight 9.64 | 0.823 ± 0.012 | 0.831 ± 0.002 | 0.806 ± 0.002 |
