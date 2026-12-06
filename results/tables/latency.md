| CPU, 8 threads, time step 35 | Whole step (ms) | Per transaction in batch (ms) | Single transaction (ms) |
|:---|---:|---:|---:|
| graph features G for one time step (5,507 tx) | 58.2 | 0.0106 | - |
| LightGBM (AF+G) scoring | 42.5 | 0.0077 | 0.13 |
| GraphSAGE scoring (full-step graph / 2-hop subgraph) | 5.6 | 0.0010 | 0.85 |
