| txId | Step | GraphSAGE score | Score with all edges removed | Nodes in 2-hop graph | Other nodes: illicit / licit / unknown | Most important neighbour is | Top-3 features (mask) | Figure |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 96929263 | 40 | 1.00 | 0.56 | 5 | 2 illicit / 1 licit / 1 unknown | licit | agg_55, agg_19, local_52 | figures/gnnexplainer_tx96929263.png |
| 72004593 | 42 | 0.99 | 0.86 | 54 | 48 illicit / 1 licit / 4 unknown | unknown | agg_43, agg_65, agg_45 | figures/gnnexplainer_tx72004593.png |
| 69756172 | 35 | 0.93 | 0.80 | 15 | 10 illicit / 0 licit / 4 unknown | unknown | agg_43, local_54, agg_46 | figures/gnnexplainer_tx69756172.png |

Across all labelled test transactions, removing every edge changes GraphSAGE's decision for 2.1% of them; the mean absolute score change for illicit ones is 0.137.
