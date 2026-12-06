| Model | F1 with LF (93 local) | F1 with AF (165 = local + aggregated) | Gain from AF |
|:---|---:|---:|---:|
| LightGBM | 0.742 ± 0.017 | 0.785 ± 0.009 | +0.043 |
| MLP (no graph) | 0.741 ± 0.019 | 0.570 ± 0.012 | -0.171 |
| GCN | 0.388 ± 0.019 | 0.549 ± 0.108 | +0.161 |
| GraphSAGE | 0.659 ± 0.014 | 0.603 ± 0.045 | -0.055 |
