# V5 0.1 s re-evaluation

Protocol: `Delta t = 0.1 s`, policy interval 0.1 s, 0.5 s, unchanged physical
mission horizon, `B = 20 MHz`, and data rate in `MB/s`. The 84-row
machine-readable table is in `summary.csv`; detailed trajectories and per-run
metrics are under this directory.

## E5 complete pipelines

| Method | Profile | Complete | Feasible | T (s) | tau (s) | J (s) | Outage (s) | Visits | Upload (MB) | Scope |
|---|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---|
| Communication-oriented TSP+CA-TD3 | High | yes | yes | 165.9 | 95.6 | 261.5 | 2.2 | 6 | 1500.0 | closed-loop actor + MapGuide assistance |
| Communication-oriented TSP+CA-TD3 | Low | yes | no | 161.2 | 58.0 | 219.2 | 11.5 | 6 | 450.0 | closed-loop actor + MapGuide assistance |
| Communication-oriented TSP+CA-TD3 | Medium | yes | yes | 135.5 | 70.5 | 206.0 | 2.2 | 6 | 900.0 | closed-loop actor + MapGuide assistance |
| DRL-SA | High | no | no | 1000.0 | 0.0 | - | 6.5 | 0 | 0.0 | closed-loop eval-best actor |
| DRL-SA | Low | no | no | 500.0 | 11.7 | - | 3.6 | 1 | 90.0 | closed-loop eval-best actor |
| DRL-SA | Medium | no | no | 1000.0 | 0.0 | - | 0.4 | 0 | 0.0 | closed-loop eval-best actor |
| DRM-HO (PRIGA+CA-TD3) | High | yes | yes | 222.9 | 105.7 | 328.6 | 3.4 | 6 | 1500.0 | closed-loop eval-best actor |
| DRM-HO (PRIGA+CA-TD3) | Low | yes | no | 163.8 | 44.9 | 208.7 | 9.2 | 6 | 450.0 | closed-loop eval-best actor |
| DRM-HO (PRIGA+CA-TD3) | Medium | yes | yes | 203.3 | 69.1 | 272.4 | 2.9 | 6 | 900.0 | closed-loop eval-best actor |
| Distance-TSP+TD3 | High | no | no | 1000.0 | 51.1 | - | 3.8 | 2 | 420.0 | closed-loop eval-best actor |
| Distance-TSP+TD3 | Low | yes | no | 152.2 | 50.8 | 203.0 | 7.2 | 6 | 450.0 | closed-loop eval-best actor |
| Distance-TSP+TD3 | Medium | no | no | 1000.0 | 52.7 | - | 2.5 | 3 | 420.0 | closed-loop eval-best actor |
| EEGA+TD3 | High | no | no | 1000.0 | 51.1 | - | 3.8 | 2 | 420.0 | closed-loop eval-best actor |
| EEGA+TD3 | Low | yes | yes | 168.1 | 45.7 | 213.8 | 3.9 | 6 | 450.0 | closed-loop eval-best actor |
| EEGA+TD3 | Medium | no | no | 1000.0 | 52.7 | - | 2.5 | 3 | 420.0 | closed-loop eval-best actor |
| MCO-A* adaptation | High | yes | no | 345.5 | 214.1 | 559.6 | 42.7 | 6 | 1500.0 | deterministic planner rerun at B=20 MHz and resampled to 0.1 s |
| MCO-A* adaptation | Low | yes | yes | 187.0 | 68.5 | 255.5 | 5.7 | 6 | 450.0 | deterministic planner rerun at B=20 MHz and resampled to 0.1 s |
| MCO-A* adaptation | Medium | yes | no | 263.0 | 132.6 | 395.6 | 26.2 | 6 | 900.0 | deterministic planner rerun at B=20 MHz and resampled to 0.1 s |
| SA-D3QN | High | no | no | 121.1 | 64.9 | - | 23.7 | 3 | 582.1 | closed-loop eval-best actor |
| SA-D3QN | Low | no | no | 500.0 | 0.0 | - | 1.7 | 0 | 0.0 | closed-loop eval-best actor |
| SA-D3QN | Medium | no | no | 1000.0 | 19.7 | - | 2.0 | 1 | 180.0 | closed-loop eval-best actor |
| Yang-style+TD3 | High | no | no | 1000.0 | 88.8 | - | 16.3 | 3 | 790.0 | closed-loop eval-best actor |
| Yang-style+TD3 | Low | no | no | 500.0 | 33.6 | - | 10.7 | 5 | 390.0 | closed-loop eval-best actor |
| Yang-style+TD3 | Medium | no | no | 1000.0 | 36.5 | - | 3.4 | 2 | 300.0 | closed-loop eval-best actor |

## E2 inspection-order comparison

| Method | Profile | Complete | Feasible | T (s) | tau (s) | J (s) | Outage (s) | Visits | Upload (MB) | Scope |
|---|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---|
| Distance-TSP+CA-TD3 | High | no | no | 1000.0 | 51.1 | - | 3.8 | 2 | 420.0 | closed-loop eval-best actor |
| Distance-TSP+CA-TD3 | Low | yes | no | 152.2 | 50.8 | 203.0 | 7.2 | 6 | 450.0 | closed-loop eval-best actor |
| Distance-TSP+CA-TD3 | Medium | no | no | 1000.0 | 52.7 | - | 2.5 | 3 | 420.0 | closed-loop eval-best actor |
| EEAP-PSO | High | yes | yes | 165.9 | 95.6 | 261.5 | 2.2 | 6 | 1500.0 | closed-loop actor + MapGuide assistance |
| EEAP-PSO | Low | yes | yes | 146.8 | 50.3 | 197.1 | 2.6 | 6 | 450.0 | closed-loop actor + MapGuide assistance |
| EEAP-PSO | Medium | yes | yes | 135.5 | 70.5 | 206.0 | 2.2 | 6 | 900.0 | closed-loop actor + MapGuide assistance |
| EEGA-style GA | High | yes | yes | 165.9 | 95.6 | 261.5 | 2.2 | 6 | 1500.0 | closed-loop actor + MapGuide assistance |
| EEGA-style GA | Low | yes | no | 156.5 | 63.1 | 219.6 | 12.1 | 6 | 450.0 | closed-loop actor + MapGuide assistance |
| EEGA-style GA | Medium | yes | yes | 135.5 | 70.5 | 206.0 | 2.2 | 6 | 900.0 | closed-loop actor + MapGuide assistance |
| Proposed PRIGA | High | yes | yes | 222.9 | 105.7 | 328.6 | 3.4 | 6 | 1500.0 | closed-loop eval-best actor |
| Proposed PRIGA | Low | yes | no | 163.8 | 44.9 | 208.7 | 9.2 | 6 | 450.0 | closed-loop eval-best actor |
| Proposed PRIGA | Medium | yes | yes | 203.3 | 69.1 | 272.4 | 2.9 | 6 | 900.0 | closed-loop eval-best actor |
| SA-D3QN (distance-only SA) | High | yes | yes | 165.9 | 95.6 | 261.5 | 2.2 | 6 | 1500.0 | closed-loop actor + MapGuide assistance |
| SA-D3QN (distance-only SA) | Low | yes | no | 161.2 | 58.0 | 219.2 | 11.5 | 6 | 450.0 | closed-loop actor + MapGuide assistance |
| SA-D3QN (distance-only SA) | Medium | yes | yes | 135.5 | 70.5 | 206.0 | 2.2 | 6 | 900.0 | closed-loop actor + MapGuide assistance |
| Yang-style | High | yes | yes | 197.4 | 110.5 | 307.9 | 2.6 | 6 | 1500.0 | closed-loop actor + MapGuide assistance |
| Yang-style | Low | yes | no | 812.2 | 51.6 | 863.8 | 11.5 | 6 | 450.0 | closed-loop actor + MapGuide assistance |
| Yang-style | Medium | yes | yes | 140.5 | 77.3 | 217.8 | 2.2 | 6 | 900.0 | closed-loop actor + MapGuide assistance |

## E3 A2G observability ablation

| Method | Profile | Complete | Feasible | T (s) | tau (s) | J (s) | Outage (s) | Visits | Upload (MB) | Scope |
|---|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---|
| E3 A2G-blind | High | no | no | 1000.0 | 51.1 | - | 3.8 | 2 | 420.0 | closed-loop eval-best actor |
| E3 A2G-blind | Low | yes | no | 152.2 | 50.8 | 203.0 | 7.2 | 6 | 450.0 | closed-loop eval-best actor |
| E3 A2G-blind | Medium | no | no | 1000.0 | 52.7 | - | 2.5 | 3 | 420.0 | closed-loop eval-best actor |
| E3 A2G-visible | High | no | no | 1000.0 | 0.0 | - | 0.3 | 0 | 0.0 | closed-loop eval-best actor |
| E3 A2G-visible | Low | no | no | 500.0 | 35.0 | - | 21.6 | 3 | 240.0 | closed-loop eval-best actor |
| E3 A2G-visible | Medium | no | no | 1000.0 | 0.0 | - | 1.0 | 0 | 0.0 | closed-loop eval-best actor |
