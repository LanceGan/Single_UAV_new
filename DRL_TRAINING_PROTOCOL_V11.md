# DRL training protocol v11 - DRM-HO guided reward (superseded)

> Historical protocol. The active common-guidance configuration is
> `DRL_TRAINING_PROTOCOL_V12.md`.

- Profile version: `e5-official-v11-drm-guided-no-lookahead`
- Simulation protocol: `paper-final-v4-final-six`
- Training seed: `1`
- Episodes: `3000`
- Evaluation interval: `25`
- Action: `[speed, heading]`
- Acceptance: endpoint within `10 m`

## Heading parameterization

| Pipeline | Parameterization | Limit |
|---|---|---:|
| DRM-HO + CA-TD3 | target-bearing residual | `30°` |
| Distance-TSP + CA-TD3 | target-bearing residual | `30°` |
| EEGA + TD3 | target-bearing residual | `30°` |
| CAPUD | target-bearing residual | `20°` |
| SA-D3QN | discrete target-bearing action mask | `30°` |

## DRM-HO change

DRM-HO no longer uses a local radio-map look-ahead in the observation. The
profile returns to the 8D current-state input:

```text
UAV x, y
target-minus-UAV x, y
pending payload
current contiguous outage usage
current A2G mean SNR
current G2A outage probability
```

The A2G and G2A maps remain available to DRM-HO through reward shaping and the
lower-level World transition/evaluation. This removes the expensive local ring
query from every policy step while preserving map-aware guidance.

## Reward

DRM-HO uses stronger communication guidance than the other learners:

```text
progress_weight = 4
outage_risk_weight = 40
contiguous_outage_weight = 200
a2g_potential_weight = 20
upload_delay_weight = 10
upload_rate_weight = 10
```

Other learning profiles retain:

```text
progress_weight = 4
outage_risk_weight = 20
contiguous_outage_weight = 100
upload_delay_weight = 10
```

Distance + CA-TD3 keeps `upload_rate_weight=5` and no A2G potential; G2A-only
baselines keep both A2G reward terms at zero.
