# V5 0.1 s re-evaluation

Protocol: `Delta t = 0.1 s`, policy interval 0.5 s, unchanged physical
mission horizon, `B = 20 MHz`, and data rate in `MB/s`. The 84-row
machine-readable table is in `summary.csv`; detailed trajectories and per-run
metrics are under this directory.

## E5 complete pipelines

| Method | Profile | Complete | Feasible | T (s) | tau (s) | J (s) | Outage (s) | Visits | Upload (MB) | Scope |
|---|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---|
| Communication-oriented TSP+CA-TD3 | High | yes | yes | 165.9 | 95.6 | 261.5 | 2.2 | 6 | 1500.0 | closed-loop actor + MapGuide assistance |
| Communication-oriented TSP+CA-TD3 | Low | yes | no | 201.9 | 55.8 | 257.7 | 13.9 | 6 | 450.0 | closed-loop actor + MapGuide assistance |
| Communication-oriented TSP+CA-TD3 | Medium | yes | yes | 135.5 | 70.5 | 206.0 | 2.2 | 6 | 900.0 | closed-loop actor + MapGuide assistance |
| DRL-SA | High | no | no | 1000.0 | 145.6 | - | 24.9 | 4 | 1000.0 | closed-loop eval-best actor |
| DRL-SA | Low | no | no | 500.0 | 57.5 | - | 4.4 | 5 | 390.0 | closed-loop eval-best actor |
| DRL-SA | Medium | no | no | 1000.0 | 43.7 | - | 4.2 | 2 | 300.0 | closed-loop eval-best actor |
| DRM-HO (PRIGA+CA-TD3) | High | yes | yes | 216.5 | 103.0 | 319.5 | 3.4 | 6 | 1500.0 | closed-loop eval-best actor |
| DRM-HO (PRIGA+CA-TD3) | Low | yes | no | 165.9 | 42.4 | 208.3 | 9.4 | 6 | 450.0 | closed-loop eval-best actor |
| DRM-HO (PRIGA+CA-TD3) | Medium | yes | yes | 210.9 | 70.1 | 281.0 | 2.8 | 6 | 900.0 | closed-loop eval-best actor |
| Distance-TSP+TD3 | High | no | no | 1000.0 | 50.4 | - | 153.9 | 2 | 420.0 | closed-loop eval-best actor |
| Distance-TSP+TD3 | Low | yes | no | 166.2 | 51.5 | 217.7 | 7.4 | 6 | 450.0 | closed-loop eval-best actor |
| Distance-TSP+TD3 | Medium | no | no | 1000.0 | 53.5 | - | 2.5 | 3 | 420.0 | closed-loop eval-best actor |
| EEGA+TD3 | High | no | no | 1000.0 | 50.4 | - | 153.9 | 2 | 420.0 | closed-loop eval-best actor |
| EEGA+TD3 | Low | yes | yes | 175.5 | 47.2 | 222.7 | 3.8 | 6 | 450.0 | closed-loop eval-best actor |
| EEGA+TD3 | Medium | no | no | 1000.0 | 53.5 | - | 2.5 | 3 | 420.0 | closed-loop eval-best actor |
| MCO-A* adaptation | High | yes | no | 345.5 | 214.1 | 559.6 | 42.7 | 6 | 1500.0 | deterministic planner rerun at B=20 MHz and resampled to 0.1 s |
| MCO-A* adaptation | Low | yes | yes | 187.0 | 68.5 | 255.5 | 5.7 | 6 | 450.0 | deterministic planner rerun at B=20 MHz and resampled to 0.1 s |
| MCO-A* adaptation | Medium | yes | no | 263.0 | 132.6 | 395.6 | 26.2 | 6 | 900.0 | deterministic planner rerun at B=20 MHz and resampled to 0.1 s |
| SA-D3QN | High | no | no | 129.1 | 70.4 | - | 24.6 | 3 | 585.7 | closed-loop eval-best actor |
| SA-D3QN | Low | yes | yes | 165.3 | 53.8 | 219.1 | 3.3 | 6 | 450.0 | closed-loop eval-best actor |
| SA-D3QN | Medium | yes | no | 252.9 | 109.7 | 362.6 | 6.6 | 6 | 900.0 | closed-loop eval-best actor |
| Yang-style+TD3 | High | no | no | 1000.0 | 92.0 | - | 16.6 | 3 | 790.0 | closed-loop eval-best actor |
| Yang-style+TD3 | Low | no | no | 500.0 | 33.0 | - | 10.8 | 5 | 390.0 | closed-loop eval-best actor |
| Yang-style+TD3 | Medium | no | no | 1000.0 | 73.5 | - | 8.7 | 4 | 600.0 | closed-loop eval-best actor |

## E2 inspection-order comparison

| Method | Profile | Complete | Feasible | T (s) | tau (s) | J (s) | Outage (s) | Visits | Upload (MB) | Scope |
|---|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---|
| Distance-TSP+CA-TD3 | High | no | no | 1000.0 | 50.4 | - | 153.9 | 2 | 420.0 | closed-loop eval-best actor |
| Distance-TSP+CA-TD3 | Low | yes | no | 166.2 | 51.5 | 217.7 | 7.4 | 6 | 450.0 | closed-loop eval-best actor |
| Distance-TSP+CA-TD3 | Medium | no | no | 1000.0 | 53.5 | - | 2.5 | 3 | 420.0 | closed-loop eval-best actor |
| EEAP-PSO | High | yes | yes | 165.9 | 95.6 | 261.5 | 2.2 | 6 | 1500.0 | closed-loop actor + MapGuide assistance |
| EEAP-PSO | Low | yes | yes | 146.8 | 50.3 | 197.1 | 2.6 | 6 | 450.0 | closed-loop actor + MapGuide assistance |
| EEAP-PSO | Medium | yes | yes | 135.5 | 70.5 | 206.0 | 2.2 | 6 | 900.0 | closed-loop actor + MapGuide assistance |
| EEGA-style GA | High | yes | yes | 165.9 | 95.6 | 261.5 | 2.2 | 6 | 1500.0 | closed-loop actor + MapGuide assistance |
| EEGA-style GA | Low | yes | no | 189.5 | 60.1 | 249.6 | 15.4 | 6 | 450.0 | closed-loop actor + MapGuide assistance |
| EEGA-style GA | Medium | yes | yes | 135.5 | 70.5 | 206.0 | 2.2 | 6 | 900.0 | closed-loop actor + MapGuide assistance |
| Proposed PRIGA | High | yes | yes | 216.5 | 103.0 | 319.5 | 3.4 | 6 | 1500.0 | closed-loop eval-best actor |
| Proposed PRIGA | Low | yes | no | 165.9 | 42.4 | 208.3 | 9.4 | 6 | 450.0 | closed-loop eval-best actor |
| Proposed PRIGA | Medium | yes | yes | 210.9 | 70.1 | 281.0 | 2.8 | 6 | 900.0 | closed-loop eval-best actor |
| SA-D3QN (distance-only SA) | High | yes | yes | 165.9 | 95.6 | 261.5 | 2.2 | 6 | 1500.0 | closed-loop actor + MapGuide assistance |
| SA-D3QN (distance-only SA) | Low | yes | no | 201.9 | 55.8 | 257.7 | 13.9 | 6 | 450.0 | closed-loop actor + MapGuide assistance |
| SA-D3QN (distance-only SA) | Medium | yes | yes | 135.5 | 70.5 | 206.0 | 2.2 | 6 | 900.0 | closed-loop actor + MapGuide assistance |
| Yang-style | High | yes | yes | 197.4 | 110.5 | 307.9 | 2.6 | 6 | 1500.0 | closed-loop actor + MapGuide assistance |
| Yang-style | Low | yes | yes | 130.5 | 39.8 | 170.3 | 2.2 | 6 | 450.0 | closed-loop actor + MapGuide assistance |
| Yang-style | Medium | yes | yes | 140.5 | 77.3 | 217.8 | 2.2 | 6 | 900.0 | closed-loop actor + MapGuide assistance |

## E3 A2G observability ablation

| Method | Profile | Complete | Feasible | T (s) | tau (s) | J (s) | Outage (s) | Visits | Upload (MB) | Scope |
|---|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---|
| E3 A2G-blind | High | no | no | 1000.0 | 50.4 | - | 153.9 | 2 | 420.0 | closed-loop eval-best actor |
| E3 A2G-blind | Low | yes | no | 166.2 | 51.5 | 217.7 | 7.4 | 6 | 450.0 | closed-loop eval-best actor |
| E3 A2G-blind | Medium | no | no | 1000.0 | 53.5 | - | 2.5 | 3 | 420.0 | closed-loop eval-best actor |
| E3 A2G-visible | High | yes | no | 587.2 | 122.5 | 709.7 | 361.1 | 6 | 1500.0 | closed-loop eval-best actor |
| E3 A2G-visible | Low | no | no | 500.0 | 35.3 | - | 21.7 | 3 | 240.0 | closed-loop eval-best actor |
| E3 A2G-visible | Medium | yes | yes | 206.2 | 88.8 | 295.0 | 4.2 | 6 | 900.0 | closed-loop eval-best actor |
