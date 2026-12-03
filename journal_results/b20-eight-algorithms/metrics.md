# B20 eight-algorithm E5 results

All values below come from the frozen `paper-final-v1` protocol with 20 MHz bandwidth and eight inspection points. Learning results were replayed from `eval_best`; deterministic results were read from their validated run bundles.

| Method | Load | Best ep. | T (s) | tau (s) | T+tau (s) | Max contiguous outage (s) | Cumulative outage (s) | Visits | Upload (MB) | Complete | QoS | Order |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| DRM-HO | low | 100 | 524.3 | 25.7 | 550.0 | 6.071486 | 64.400480 | 8/8 | 450.0/450.0 | True | False | 1, 8, 6, 5, 2, 7, 3, 4 |
| DRM-HO | medium | 25 | 393.6 | 48.0 | 441.6 | 2.479393 | 50.935217 | 8/8 | 900.0/900.0 | True | True | 2, 7, 3, 4, 5, 6, 1, 8 |
| DRM-HO | high | 700 | 392.6 | 79.3 | 471.9 | 2.452470 | 49.777177 | 8/8 | 1500.0/1500.0 | True | True | 2, 7, 3, 4, 5, 6, 1, 8 |
| Communication-TSP + CA-TD3 | low | 225 | 468.7 | 25.2 | 493.9 | 1.258663 | 61.340731 | 8/8 | 450.0/450.0 | True | True | 1, 8, 6, 5, 7, 2, 3, 4 |
| Communication-TSP + CA-TD3 | medium | 400 | 500.9 | 47.5 | 548.4 | 2.963018 | 65.171858 | 8/8 | 900.0/900.0 | True | True | 1, 8, 6, 3, 2, 7, 5, 4 |
| Communication-TSP + CA-TD3 | high | 75 | 498.4 | 81.2 | 579.6 | 1.298570 | 64.728273 | 8/8 | 1500.0/1500.0 | True | True | 1, 8, 6, 3, 2, 7, 5, 4 |
| Distance-TSP + CA-TD3 | low | 250 | 447.6 | 25.9 | 473.5 | 1.386335 | 52.410040 | 8/8 | 450.0/450.0 | True | True | 1, 2, 7, 3, 4, 5, 6, 8 |
| Distance-TSP + CA-TD3 | medium | 400 | 448.6 | 49.6 | 498.2 | 1.390178 | 49.484169 | 8/8 | 900.0/900.0 | True | True | 1, 2, 7, 3, 4, 5, 6, 8 |
| Distance-TSP + CA-TD3 | high | 25 | 466.6 | 79.6 | 546.2 | 1.458718 | 50.874696 | 8/8 | 1500.0/1500.0 | True | True | 1, 2, 7, 3, 4, 5, 6, 8 |
| MCO-A* + EEAP-PSO | low | None | 459.2 | 26.2 | 485.4 | 4.153719 | 82.553490 | 8/8 | 450.0/450.0 | True | True | 8, 6, 1, 2, 7, 3, 5, 4 |
| MCO-A* + EEAP-PSO | medium | None | 459.2 | 49.5 | 508.7 | 4.153719 | 82.553490 | 8/8 | 900.0/900.0 | True | True | 8, 6, 1, 2, 7, 3, 5, 4 |
| MCO-A* + EEAP-PSO | high | None | 459.2 | 79.0 | 538.2 | 4.153719 | 82.553490 | 8/8 | 1500.0/1500.0 | True | True | 8, 6, 1, 2, 7, 3, 5, 4 |
| EEGA + TD3 | low | 575 | 451.7 | 25.7 | 477.4 | 1.975785 | 53.387703 | 8/8 | 450.0/450.0 | True | True | 1, 2, 7, 3, 4, 5, 6, 8 |
| EEGA + TD3 | medium | 75 | 449.9 | 49.6 | 499.5 | 1.846827 | 53.355666 | 8/8 | 900.0/900.0 | True | True | 1, 2, 7, 3, 4, 5, 6, 8 |
| EEGA + TD3 | high | 350 | 542.4 | 80.2 | 622.6 | 4.206742 | 74.765152 | 8/8 | 1500.0/1500.0 | True | True | 6, 1, 2, 7, 3, 4, 5, 8 |
| CAPUD-inspired PPO | low | 25 | 340.8 | 26.1 | 366.9 | 4.771112 | 57.886701 | 8/8 | 450.0/450.0 | True | True | 1, 8, 6, 5, 2, 7, 3, 4 |
| CAPUD-inspired PPO | medium | 650 | 352.9 | 49.1 | 402.0 | 4.490372 | 61.405021 | 8/8 | 900.0/900.0 | True | True | 2, 7, 3, 4, 5, 6, 1, 8 |
| CAPUD-inspired PPO | high | 425 | 351.8 | 79.0 | 430.8 | 3.326913 | 57.286669 | 8/8 | 1500.0/1500.0 | True | True | 2, 7, 3, 4, 5, 6, 1, 8 |
| SA-D3QN | low | 750 | 416.7 | 26.5 | 443.2 | 7.926392 | 85.336038 | 8/8 | 450.0/450.0 | True | False | 1, 8, 6, 5, 2, 7, 3, 4 |
| SA-D3QN | medium | 525 | 415.9 | 52.6 | 468.5 | 8.379490 | 86.194189 | 8/8 | 900.0/900.0 | True | False | 1, 8, 6, 5, 2, 7, 3, 4 |
| SA-D3QN | high | 75 | 446.8 | 81.5 | 528.3 | 8.199633 | 89.037503 | 8/8 | 1500.0/1500.0 | True | False | 1, 8, 6, 5, 2, 7, 3, 4 |
| Wu A* + PSO | low | None | 356.8 | 25.6 | 382.4 | 2.884234 | 49.089305 | 8/8 | 450.0/450.0 | True | True | 1, 2, 7, 3, 4, 5, 6, 8 |
| Wu A* + PSO | medium | None | 356.8 | 48.1 | 404.9 | 2.884234 | 49.089305 | 8/8 | 900.0/900.0 | True | True | 1, 2, 7, 3, 4, 5, 6, 8 |
| Wu A* + PSO | high | None | 356.8 | 78.7 | 435.5 | 2.884234 | 49.089305 | 8/8 | 1500.0/1500.0 | True | True | 1, 2, 7, 3, 4, 5, 6, 8 |

## Interpretation guard

- Infeasible here means the contiguous-outage QoS budget was violated, or the run did not complete the required upload.
- `mission_complete` and `qos_feasible` are separate fields.
- MCO-A* and Wu A* freeze one deterministic route per load; their flight time and outage trajectory can therefore repeat across load levels while transmission delay changes.
