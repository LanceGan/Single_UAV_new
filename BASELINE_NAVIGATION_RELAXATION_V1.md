# Baseline navigation relaxation v1

This variant removes the strongest target-following prior from non-DRM-HO
learners while leaving DRM-HO unchanged.

| Method | Heading residual initialization | Heading cone | Minimum cruise speed |
|---|---|---:|---:|
| DRM-HO | zero | ±30° | 10 m/s |
| Distance-TSP + CA-TD3 | random | ±45° | 5 m/s |
| EEGA + TD3 | random | ±45° | 5 m/s |
| CAPUD-inspired PPO | random | ±45° | 5 m/s |
| SA-D3QN | discrete actions | ±45° action mask | discrete 10/20 m/s |

The random initialization uses the normal `nn.Linear` initialization rather
than setting the heading-residual output layer to zero.

Short-run output root:

```text
journal_results/e5-v15-baseline-navigation-relaxation-short-run-v1/full-mission-gates-v1
```

## 2 MHz bandwidth estimate

The code uses:

```text
R(B, SINR) = B log2(1 + SINR_linear) / 8
```

Therefore, for the same trajectory and fading samples:

```text
R(2 MHz) = 0.2 R(10 MHz)
```

Using the completed DRM-HO short-run eval-best averages:

| Level | Mean rate at 10 MHz | Estimated mean rate at 2 MHz | Total upload time at 2 MHz |
|---|---:|---:|---:|
| Low | 10.271 MB/s | 2.054 MB/s | 219.1 s for 450 MB |
| Medium | 10.577 MB/s | 2.116 MB/s | 425.4 s for 900 MB |
| High | 10.802 MB/s | 2.160 MB/s | 694.3 s for 1500 MB |

These are estimates from the existing 10 MHz trajectories, not results from a
2 MHz simulation.
