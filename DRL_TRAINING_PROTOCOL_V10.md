# DRL training protocol v10 - heading cones (superseded)

> Historical protocol. The active DRM-HO guidance revision is
> `DRL_TRAINING_PROTOCOL_V11.md`.

- Profile version: `e5-official-v10-heading-cones`
- Simulation protocol: `paper-final-v4-final-six`
- Training seed: `1`
- Episodes: `3000`
- Evaluation interval: `25`
- Action: `[speed, heading]`
- Acceptance: endpoint within `10 m`

## Heading parameterization

The physical action presented to the World remains an absolute heading in
radians. Every learning profile uses the previously successful navigation
parameterization.

| Pipeline | Parameterization | Limit |
|---|---|---:|
| DRM-HO + CA-TD3 | target-bearing residual | `30°` |
| Distance-TSP + CA-TD3 | target-bearing residual | `30°` |
| EEGA + TD3 | target-bearing residual | `30°` |
| CAPUD | target-bearing residual | `20°` |
| SA-D3QN | discrete target-bearing action mask | `30°` |

The residual heading head is zero-initialized. Thus the policy initially points
toward the active waypoint and learns communication-aware deviations only
within the specified cone.

The fully absolute-heading v8 run and the DRM `±180°` residual experiment were
both rejected after deterministic evaluations remained at 0/8 inspection
points. The rejected DRM run was stopped at about episode 35 and is retained
under:

```text
journal_results/e5-final-six-gates-v5-mixed-heading/
```

## Shared reward

```text
progress_weight = 4
outage_risk_weight = 20
contiguous_outage_weight = 100
upload_delay_weight = 10
```

A2G-specific terms:

```text
DRM-HO:             upload_rate_weight=5, a2g_potential_weight=10
Distance + CA-TD3:  upload_rate_weight=5, a2g_potential_weight=0
G2A-only baselines: upload_rate_weight=0, a2g_potential_weight=0
```

## DRM-HO look-ahead

DRM-HO samples eight directions on a five-step, 10 m ring and exposes:

```text
best-A2G direction x, y
best-A2G normalized quality
safest-G2A direction x, y
safest-G2A normalized outage probability
```

Together with the eight current-state features, the DRM-HO state dimension is
`14`.
