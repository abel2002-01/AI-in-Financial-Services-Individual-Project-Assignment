| Model | Inputs | VAL PR-AUC | TEST F1 (3 seeds) | F1 per seed | TEST PR-AUC | F1 steps 35-42 | F1 steps 43-49 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| MLP (AF), no graph | standardised (main) | 0.900 | 0.564 ± 0.004 | 0.559 / 0.567 / 0.567 | 0.499 ± 0.069 | 0.650 | 0.019 |
| MLP (AF), no graph | clipped to the training range (0.1-99.9th percentile) | 0.915 | 0.634 ± 0.007 | 0.635 / 0.641 / 0.625 | 0.610 ± 0.015 | 0.725 | 0.022 |
| MLP (AF), no graph | rank-Gauss (quantile transform) | 0.958 | 0.789 ± 0.003 | 0.793 / 0.785 / 0.789 | 0.789 ± 0.002 | 0.875 | 0.021 |
| GCN (AF) | standardised (main) | 0.853 | 0.497 ± 0.113 | 0.617 / 0.529 / 0.345 | 0.472 ± 0.157 | 0.566 | 0.002 |
| GCN (AF) | clipped to the training range (0.1-99.9th percentile) | 0.887 | 0.475 ± 0.060 | 0.500 / 0.533 / 0.392 | 0.500 ± 0.157 | 0.549 | 0.015 |
| GCN (AF) | rank-Gauss (quantile transform) | 0.954 | 0.718 ± 0.009 | 0.710 / 0.731 / 0.713 | 0.756 ± 0.011 | 0.806 | 0.031 |
| GraphSAGE (AF) | standardised (main) | 0.953 | 0.585 ± 0.038 | 0.634 / 0.579 / 0.542 | 0.608 ± 0.031 | 0.663 | 0.014 |
| GraphSAGE (AF) | clipped to the training range (0.1-99.9th percentile) | 0.955 | 0.589 ± 0.054 | 0.658 / 0.527 / 0.582 | 0.628 ± 0.061 | 0.665 | 0.026 |
| GraphSAGE (AF) | rank-Gauss (quantile transform) | 0.966 | 0.770 ± 0.005 | 0.763 / 0.772 / 0.775 | 0.792 ± 0.006 | 0.857 | 0.021 |
