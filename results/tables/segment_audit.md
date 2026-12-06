| Model (seed 0) | Operating point | False alarms | Rate, all licit | Next to a known illicit tx (n=279) | No illicit neighbour | Ratio | ≤1 neighbour | 2-4 neighbours | 5+ neighbours |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LightGBM (LF): no neighbour information | deployed threshold | 191 | 1.23% | 1.08% (3) | 1.23% (188) | 0.9x | 1.53% (96) | 1.02% (80) | 1.00% (15) |
| LightGBM (LF): no neighbour information | 80% recall (what-if) | 2,288 | 14.68% | 5.73% (16) | 14.84% (2,272) | 0.4x | 14.67% (918) | 15.22% (1,191) | 11.89% (179) |
| LightGBM (AF+G): neighbour features | deployed threshold | 38 | 0.24% | 0.72% (2) | 0.24% (36) | 3.0x | 0.24% (15) | 0.28% (22) | 0.07% (1) |
| LightGBM (AF+G): neighbour features | 80% recall (what-if) | 1,687 | 10.82% | 4.30% (12) | 10.94% (1,675) | 0.4x | 11.21% (701) | 10.81% (846) | 9.30% (140) |
| GraphSAGE (AF): message passing | deployed threshold | 151 | 0.97% | 0.36% (1) | 0.98% (150) | 0.4x | 0.53% (33) | 1.48% (116) | 0.13% (2) |
| GraphSAGE (AF): message passing | 80% recall (what-if) | 2,729 | 17.51% | 11.47% (32) | 17.62% (2,697) | 0.7x | 12.53% (784) | 22.76% (1,781) | 10.90% (164) |
