# E5 final-six three-machine assignment

The executable formal command sheet is `E5_FORMAL_TRAINING_PLAN_V11.md`.

- Profile: `e5-official-v11-drm-guided-no-lookahead`
- Output root: `journal_results/e5-official-v11-drm-guided-no-lookahead`
- Protocol: `paper-final-v4-final-six`
- Learning episodes: `3000`
- Evaluation interval: `25`
- Seed: `1`

## Final main table

| Pipeline | Order layer | Executor | Instances |
|---|---|---|---:|
| DRM-HO | PRIGA | CA-TD3 | 3 |
| Distance-TSP + CA-TD3 | exact distance TSP | CA-TD3 | 3 |
| MCO-A* + EEAP-PSO | EEAP-PSO | MCO-A* | 3 |
| EEGA + TD3 | EEGA-style GA | TD3 | 3 |
| CAPUD | exact G2A-aware TSP | CAPUD-inspired PPO | 3 |
| SA-D3QN | distance-only SA | D3QN | 3 |

Total: 15 learning instances and 3 deterministic MCO instances.

Communication-oriented TSP + CA-TD3 and Wu A* + PSO are not part of the
formal main table.

## Common contract

- `acceptance_radius_m=10`
- `arrival_mode=endpoint`
- `delta_t_s=0.1`
- `mission_horizon_s=1000`
- `P_out>=0.5` defines outage
- `Cmax<=5 s`
- `qos_enforcement=continue`
- All learners start from random initialization.
- No teacher, MapGuide, BC, target-bearing pretraining, or anchor.
- Best-state rollback is disabled.
- Continuous learners use zero-initialized target-bearing residual headings.
- DRM-HO, Distance, and EEGA use `±30°`; CAPUD uses `±20°`.
- SA-D3QN uses a `±30°` target-bearing action mask and keeps hover available
  only near the goal.
- DRM-HO uses the 8D current-state input without local map look-ahead and
  stronger A2G/G2A reward guidance than the other learners.

Shared reward:

```text
progress_weight = 4
outage_risk_weight = 20
contiguous_outage_weight = 100
upload_delay_weight = 10
```

A2G-specific terms:

```text
DRM-HO:               upload_rate_weight=5, a2g_potential_weight=10
Distance + CA-TD3:    upload_rate_weight=5, a2g_potential_weight=0
G2A-only baselines:   upload_rate_weight=0, a2g_potential_weight=0
```

`upload_delay_weight` is retained for every learner because it shapes the
pending-upload part of `T + tau`; it does not reveal A2G SNR or rate.

DRM-HO uses a 14D state. Its ten-metre map ring is compressed into the
best-A2G direction/quality and safest-G2A direction/outage quality rather than
the former 16 raw look-ahead samples.

## Machine split

| Machine | Pipelines | Instances | Concurrency |
|---|---|---:|---:|
| Win1 | DRM-HO, CAPUD | 6 | max 3 CUDA |
| Win2 | Distance-TSP + CA-TD3, SA-D3QN | 6 | max 3 CPU |
| Mac | EEGA + TD3, MCO-A* + EEAP-PSO | 6 | max 6 CPU |

Do not split one pipeline's three load levels across machines.

## Frozen order generation

Generate the frozen order cache for the output root used by each machine before
launching its workers:

```bash
python3 run_final_e5.py \
  --output_root journal_results/e5-official-v11-drm-guided-no-lookahead \
  --levels low medium high \
  --plan_only
```

Win1 and Win2 replace the output root with their `/win1` and `/win2`
subdirectories; Mac uses the root shown above. The generation is deterministic
for the fixed protocol and seed. A stale protocol, profile version, cache
schema, source fingerprint, load vector, or map hash must be rejected.

## Machine commands

Win1:

```bash
python run_final_e5.py \
  --output_root journal_results/e5-official-v11-drm-guided-no-lookahead/win1 \
  --pipeline drm_ho \
  --pipeline capud_g2a_tsp_ppo \
  --levels low medium high \
  --parallel 3 \
  --device cuda
```

Win2:

```bash
python run_final_e5.py \
  --output_root journal_results/e5-official-v11-drm-guided-no-lookahead/win2 \
  --pipeline distance_tsp_ca_td3 \
  --pipeline sa_d3qn \
  --levels low medium high \
  --parallel 3 \
  --device cpu
```

Mac:

```bash
python3 run_final_mac_queue.py --workers 6
```

Mac's queue is EEGA + TD3 and MCO-A* + EEAP-PSO.

## Short gate before formal launch

The next gate must cover:

- DRM-HO: Low/Medium/High, 100 episodes.
- Distance + CA-TD3: Low/Medium/High, 100 episodes.
- EEGA + TD3: Low/Medium/High, 100 episodes.
- CAPUD: Low/Medium/High, 100 episodes.
- SA-D3QN: Low/Medium/High, 100 episodes.
- MCO-A* + EEAP-PSO: deterministic complete-mission validation at all loads.

The gate checks protocol/profile consistency, 8-point progress, upload ledger,
`T`, `tau`, `T+tau`, complete contiguous-outage computation, `Cmax`, and
positive-episode `eval_best`. Baseline QoS failures are retained rather than
repaired.

Launch the 15 learning gates with:

```bash
python3 run_e5_navigation_gate.py \
  --gate-root journal_results/e5-drm-guidance-gate-v1/learning \
  --level low --level medium --level high \
  --parallel 6
```

Launch the three deterministic MCO validations with:

```bash
python3 run_final_e5.py \
  --output_root journal_results/e5-drm-guidance-gate-v1/mco \
  --pipeline mco_astar_eeap_pso \
  --levels low medium high \
  --parallel 3
```
