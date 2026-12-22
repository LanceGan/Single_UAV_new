# v15 Formal Experiment Readiness Check

## Frozen runtime

- `SIMULATION_PROTOCOL_VERSION=v15`
- Protocol: `paper-final-v13-absolute-high-exploration-3000ep-seed42`
- Profiles:
  `e5-official-v15-priga2-hotspots-3000ep-seed42-paper-lookahead-absolute-heading-high-exploration`
- Episodes: 3000
- Seed: 42
- Geometry: unchanged v14 start/end and 8 inspection points
- Bandwidth: 2 MHz
- QoS: maximum probability-weighted contiguous G2A outage <= 5 s
- Payloads:
  - Low `[42, 57, 25, 34, 44, 23, 39, 36]`
  - Medium `[73, 60, 136, 125, 55, 104, 63, 84]`
  - High `[102, 104, 154, 135, 129, 130, 118, 128]`

## Official matrix

Distance-TSP+CA-TD3 is excluded. The v15 runner generates 15 jobs:

| Algorithm | Low | Medium | High |
|---|---|---|---|
| DRM-HO | `[1,8,6,5,3,2,7,4]` | `[1,8,6,5,4,7,2,3]` | `[1,8,6,5,4,7,2,3]` |
| MCO-A*+EEAP-PSO | `[8,6,1,2,7,3,5,4]` | `[7,2,1,8,6,5,3,4]` | `[8,6,1,2,7,3,5,4]` |
| EEGA-TD3 | `[5,4,3,7,2,1,6,8]` | `[4,5,3,7,2,1,6,8]` | `[5,4,3,7,2,1,6,8]` |
| CAPUD-PPO | `[1,2,7,3,4,5,6,8]` | `[1,2,7,3,4,5,6,8]` | `[1,2,7,3,4,5,6,8]` |
| SA-D3QN | `[1,8,6,5,2,7,3,4]` | `[1,8,6,5,2,7,3,4]` | `[1,8,6,5,2,7,3,4]` |

## Unified action and exploration settings

- DRM-HO, EEGA-TD3, CAPUD-PPO, CA-TD3: absolute full-circle heading
  \([-\\pi,\\pi]\), no target-bearing residual cone.
- SA-D3QN: full-circle 8 headings x 4 speeds, heading mask 180 degrees.
- TD3 family: scheduled adaptive noise, heading 0.35 -> 0.15 rad, speed
  1.5 -> 0.75 m/s, decay over 65% episodes, stagnation boost up to 2x.
- CAPUD-PPO: policy-internal `policy_std`; initial log-std `[-1.2, 0.15]`,
  floor `[-1.5, -0.4]`, entropy coefficient 0.02; no duplicate auxiliary
  progress reward.
- SA-D3QN: episode-based epsilon 1 -> 0.15 over 65% episodes, then 0.15.

## Validation performed

- Unit/integration suite: 598 passed, 14 skipped.
- v15 plan-only launcher: 15 jobs, five frameworks, Distance absent.
- v15 low-level runtime smoke passed for DRM-HO, EEGA-TD3, CAPUD-PPO, SA-D3QN.
- MCO-A* v15 Low planning completed and wrote a complete protocol-v15 result.
- v14 behavior remains the default when `SIMULATION_PROTOCOL_VERSION` is unset.

## Launch command

```bash
SIMULATION_PROTOCOL_VERSION=v15 python run_final_e5.py \
  --output_root journal_results/e5-official-v15-absolute-high-exploration-v1 \
  --plan_only
```

Remove `--plan_only` to start. No v15 formal training has been started yet.
