| Model | VAL-tuned threshold (mean) | TEST F1 @ VAL-tuned | TEST F1 @ 0.5 | Difference |
|:---|---:|---:|---:|---:|
| Logistic regression (AF) | 0.962 | 0.406 ± 0.000 | 0.331 | +0.075 |
| Random forest (AF) | 0.251 | 0.750 ± 0.023 | 0.817 ± 0.003 | -0.067 |
| LightGBM (AF+G), graph-features GBM | 0.207 | 0.826 ± 0.004 | 0.832 ± 0.001 | -0.006 |
| MLP (AF), no graph | 0.304 | 0.570 ± 0.012 | 0.577 ± 0.024 | -0.007 |
| GCN (AF) | 0.441 | 0.549 ± 0.108 | 0.536 ± 0.096 | +0.012 |
| GraphSAGE (AF) | 0.609 | 0.603 ± 0.045 | 0.605 ± 0.042 | -0.001 |
