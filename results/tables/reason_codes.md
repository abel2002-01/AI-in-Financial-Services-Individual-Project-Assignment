Decision threshold (chosen on VAL): 0.230. Reason = feature=value (SHAP contribution in log-odds; + pushes towards illicit).

| Case | txId | Step | True label | Score | Top-3 reason codes |
|:---|---:|---:|---:|---:|---:|
| true alert | 70335036 | 35 | illicit | 1.000 | local_53=-0.49 (+2.61); local_55=-0.47 (+1.45); local_2=-0.13 (+1.18) |
| true alert | 70361272 | 35 | illicit | 1.000 | local_53=-0.49 (+2.57); local_55=-0.47 (+1.24); local_90=-0.69 (+1.12) |
| true alert | 70335041 | 35 | illicit | 1.000 | local_53=-0.49 (+2.68); local_55=-0.47 (+1.42); local_90=-0.69 (+1.15) |
| missed illicit | 45002057 | 40 | illicit | 0.203 | local_53=-0.49 (+1.85); agg_70=-0.18 (+1.25); local_55=-0.47 (+0.95) |
| missed illicit | 29035758 | 37 | illicit | 0.143 | local_53=-0.48 (+1.13); local_55=-0.46 (+0.69); local_47=-0.24 (+0.59) |
| false alarm | 105809538 | 44 | licit | 1.000 | local_53=-0.49 (+2.34); local_55=-0.47 (+1.28); local_90=-0.69 (+1.17) |
