# DRL training protocol v12 - common guidance and stronger boundaries

- Profile version: `e5-official-v12-common-guidance`
- Simulation protocol: `paper-final-v4-final-six`
- Seed: `1`
- Episodes: `3000`
- Evaluation interval: `25`

## Common learning interface

All learning profiles now use:

```text
outage_risk_weight = 40
contiguous_outage_weight = 200
upload_delay_weight = 10
```

Continuous learners use a 10 m/s minimum cruise speed outside the 10 m goal
radius. SA-D3QN already has legal moving speeds of 10 and 20 m/s.

Heading parameterization:

| Pipeline | Parameterization |
|---|---|
| DRM-HO | target-bearing residual `±30°` |
| Distance-TSP + CA-TD3 | target-bearing residual `±30°` |
| EEGA + TD3 | target-bearing residual `±30°` |
| CAPUD | target-bearing residual `±30°` |
| SA-D3QN | target-bearing action mask `±30°` |

DRM-HO remains the only A2G-aware/local-DRM method and uses:

```text
a2g_potential_weight = 20
upload_rate_weight = 10
```

Distance-TSP + CA-TD3 remains A2G-visible but uses only the common
`upload_rate_weight=5`. G2A-only baselines keep both A2G shaping terms at zero.

## Boundary handling

The World now applies:

- a soft 50 m boundary safety margin;
- a significant penalty at the margin;
- a much stronger out-of-bounds quadratic penalty;
- an additional 2 s boundary-event penalty;
- final coordinate clipping only as a safety fallback.

## DRM-HO

DRM-HO keeps the 8D current-state input and no local map look-ahead. The stronger
G2A/A2G guidance is now combined with the common 10 m/s cruise floor to avoid
the previously observed 8–11 m/s slow-flight regime.
