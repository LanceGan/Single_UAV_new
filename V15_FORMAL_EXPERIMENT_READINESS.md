# v15 Formal Experiment Readiness Check

## Frozen runtime

- `SIMULATION_PROTOCOL_VERSION=v15`
- Protocol: `paper-final-v13-relative-high-exploration-3000ep-seed1`
- Profiles:
  `e5-official-v15-priga2-hotspots-3000ep-seed1-paper-lookahead-relative-heading-high-exploration-v4`
- Episodes: 3000
- Seed: 1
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
| MCO-A*+EEAP-PSO | `[8,6,1,2,7,3,5,4]` | `[7,2,1,8,6,5,3,4]` | `[7,2,1,8,6,5,3,4]` |
| EEGA-TD3 | `[2,7,3,4,5,1,6,8]` | `[4,3,7,2,5,1,6,8]` | `[1,6,8,5,7,2,3,4]` |
| CAPUD-PPO | `[1,2,7,3,4,5,6,8]` | `[1,2,7,3,4,5,6,8]` | `[1,2,7,3,4,5,6,8]` |
| SA-D3QN | `[1,8,6,5,2,7,3,4]` | `[1,8,6,5,2,7,3,4]` | `[1,8,6,5,2,7,3,4]` |

## Unified action and exploration settings

- DRM-HO, EEGA-TD3, CAPUD-PPO, CA-TD3: v14
  `target_bearing_residual` heading with a ±30° residual cone.
- SA-D3QN: v15 8-heading x 4-speed action schema with the v14 ±30°
  target-bearing heading mask.
- TD3 family: scheduled adaptive noise, heading 0.35 -> 0.15 rad, speed
  1.5 -> 0.75 m/s, decay over 65% episodes, stagnation boost up to 2x.
- CAPUD-PPO: policy-internal `policy_std`; initial log-std `[-1.2, 0.15]`,
  floor `[-1.5, -0.4]`, entropy coefficient 0.02; no duplicate auxiliary
  progress reward.
- SA-D3QN: episode-based epsilon 1 -> 0.15 over 65% episodes, then 0.15.

## V14-to-V15 configuration delta

| Area | V14 | V15 |
|---|---|---|
| Training budget and seed | 1000 episodes, seed 1 | 3000 episodes, seed 1 |
| Payloads | V14 Low/Medium/High | Low unchanged; v15 replaces Medium and High with the hotspot distributions above |
| Heading | Continuous learners use target-bearing residual ±30°; SA-D3QN uses a 30° target-bearing mask | First attempt used absolute full-circle heading and failed with 0/8 visits; current v4 restores the V14 heading settings while retaining the 8x4 discrete grid |
| Continuous exploration | `guided` with `guide_prob=0`, equivalent to the default linear noise schedule | `scheduled_adaptive`: angle 0.35 -> 0.15 rad, speed 1.5 -> 0.75 m/s over 65% episodes, plus stagnation boost up to 2x |
| DRM-HO state | 8D current state, no local map look-ahead | 12D state with 8 directions x 5 look-ahead samples |
| DRM-HO speed floor | 10 m/s remote floor with upload-tightening slowdown available at 5 m/s | 10 m/s remote floor; upload-tightening slowdown disabled |
| DRM-HO A2G weights | potential 20, upload margin 100, upload rate 10 | potential 5, upload margin 20, upload rate 5 |
| CAPUD-PPO | legacy post-sample noise and legacy auxiliary reward scale | on-policy `policy_std` and unified auxiliary reward scale; shared dense/terminal reward parameters remain identical to EEGA-TD3 and SA-D3QN, while retaining CAPUD's method-specific G2A zone/outage auxiliary reward |
| SA-D3QN | hover + 16 headings x {10, 20} m/s, 30° mask | hover + 8 headings x {5, 10, 15, 20} m/s, episode epsilon schedule, v14 30° mask |

The failed absolute-heading attempt began in
`journal_results/e5-official-v15-absolute-high-exploration-v1`. Its continuous
actors initialize near `0 rad`, while the start-to-first-inspection-point
bearing is about 16°; under the configured exploration, deterministic
evaluations remained at the timeout with `0/8` inspection points and `0 MB`
uploaded. The same failure was already visible in the earlier
`e5-final-six-gates-v4-absolute-heading` short gate. The relative-heading v4
profiles are therefore the only v15 profiles eligible for new training.

## Three-machine assignment

All machines must use the unified-reward-v4 commit or a newer commit on
`feat/final-mac` and set `SIMULATION_PROTOCOL_VERSION=v15`. Do not split one
pipeline's Low/Medium/High jobs across machines. Old
`e5-official-v15-absolute-high-exploration-v1` outputs are retained as failed
provenance and must not be resumed or mixed with the relative-heading run.
Each machine uses its own output root:

| Machine | Pipelines | Jobs | Output root | Concurrency |
|---|---|---:|---|---|
| Mac | DRM-HO | 3 learning | `journal_results/e5-official-v15-relative-heading-seed1-speedfloor10-unified-reward-v1/mac` | 3 CPU workers |
| Win1 | CAPUD-PPO, SA-D3QN | 6 learning | `journal_results/e5-official-v15-relative-heading-seed1-speedfloor10-unified-reward-v1/win1` | 3 CUDA workers |
| Win2 | EEGA-TD3, MCO-A*+EEAP-PSO | 3 learning + 3 deterministic | `journal_results/e5-official-v15-relative-heading-seed1-speedfloor10-unified-reward-v1/win2` | 3 CPU workers |

Mac must not be assigned CAPUD, EEGA, SA-D3QN, or MCO-A*. Win1 must pull the
unified-reward-v4 commit before starting SA-D3QN so that both the restored
30° mask and live TensorBoard reward curve are present.

Mac (DRM-HO):

```bash
SIMULATION_PROTOCOL_VERSION=v15 PYTHONUNBUFFERED=1 python3 run_final_e5.py \
  --output_root journal_results/e5-official-v15-relative-heading-seed1-speedfloor10-unified-reward-v1/mac \
  --pipeline drm_ho \
  --levels low medium high \
  --parallel 3 \
  --device cpu
```

Win1 (CAPUD-PPO and SA-D3QN):

```bat
set SIMULATION_PROTOCOL_VERSION=v15
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set NUMEXPR_NUM_THREADS=1
python run_final_e5.py ^
  --output_root journal_results/e5-official-v15-relative-heading-seed1-speedfloor10-unified-reward-v1/win1 ^
  --pipeline capud_g2a_tsp_ppo ^
  --pipeline sa_d3qn ^
  --levels low medium high ^
  --parallel 3 ^
  --device cuda
```

Win2 (EEGA-TD3 and MCO-A*+EEAP-PSO):

```bat
set SIMULATION_PROTOCOL_VERSION=v15
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set NUMEXPR_NUM_THREADS=1
python run_final_e5.py ^
  --output_root journal_results/e5-official-v15-relative-heading-seed1-speedfloor10-unified-reward-v1/win2 ^
  --pipeline eega_td3 ^
  --pipeline mco_astar_eeap_pso ^
  --levels low medium high ^
  --parallel 3 ^
  --device cpu
```

Each machine may first add `--plan_only` and verify that its
`matrix_manifest.json` contains only its assigned jobs and that
`pending_count` equals the job count in the table above.

## Validation performed

- Unit/integration suite: 599 passed, 14 skipped.
- Unified-reward v4 short-gate plan: 4 learning pipelines x 3 levels = 12
  jobs, each with 100 episodes and evaluation interval 5.
- v15 plan-only launcher: 15 jobs, five frameworks, Distance absent.
- v15 low-level runtime smoke passed for DRM-HO, EEGA-TD3, CAPUD-PPO, SA-D3QN.
- MCO-A* v15 Low planning completed and wrote a complete protocol-v15 result.
- v14 behavior remains the default when `SIMULATION_PROTOCOL_VERSION` is unset.

## Historical seed42 short-gate outcome (superseded)

The 100-episode short gate was stopped early after the remaining outcomes were
stable. Eight jobs reached episode 100; the three DRM-HO jobs and EEGA-TD3
High were stopped at episode 88, 88, 91, and 92 respectively, with all logs
and checkpoints retained under
`journal_results/e5-v15-relative-heading-short-100ep-v1`.

| Algorithm | Level | Best ep. | Visits | Upload | `T` | `tau` | Outage | Outcome |
|---|---|---:|---:|---:|---:|---:|---:|---|
| DRM-HO | Low | 85 | 8/8 | 300/300 MB | 930.0 | 113.7 | 2.95 s | mission + QoS pass |
| DRM-HO | Medium | 50 | 8/8 | 700/700 MB | 1000.0 | 258.8 | 5.14 s | endpoint/timeout and QoS fail |
| DRM-HO | High | 15 | 8/8 | 1000/1000 MB | 981.5 | 370.7 | 6.33 s | mission pass, QoS fail |
| EEGA-TD3 | Low | 5 | 8/8 | 300/300 MB | 711.7 | 109.6 | 14.80 s | mission pass, QoS fail |
| EEGA-TD3 | Medium | 5 | 5/8 | 416.0 MB | 1000.0 | 157.7 | 21.26 s | fail |
| EEGA-TD3 | High | 5 | 5/8 | 609.1 MB | 1000.0 | 234.9 | 15.99 s | fail |
| CAPUD-PPO | Low | 15 | 8/8 | 300/300 MB | 421.8 | 111.6 | 19.04 s | mission pass, QoS fail |
| CAPUD-PPO | Medium | 40 | 4/8 | 317.0 MB | 255.6 | 119.4 | 25.36 s | fail |
| CAPUD-PPO | High | 100 | 4/8 | 465.9 MB | 291.2 | 177.8 | 20.27 s | fail |
| SA-D3QN | Low | 30 | 8/8 | 300/300 MB | 790.9 | 114.4 | 10.79 s | mission pass, QoS fail |
| SA-D3QN | Medium | 90 | 8/8 | 700/700 MB | 722.9 | 256.3 | 5.81 s | mission pass, QoS fail |
| SA-D3QN | High | 15 | 7/8 | 859.4 MB | 599.9 | 327.5 | 9.45 s | fail |

DRM-HO Low is the only short-gate level that already satisfies both the full
mission and the QoS constraint. DRM-HO Medium and High have completed the
navigation/upload portion and are close to the QoS boundary. EEGA-TD3 High
remains at exactly 5/8 in every deterministic evaluation and its average
speed stays at the 5 m/s remote floor, so a 7.4 km route cannot finish inside
the 1000 s horizon without changing the speed incentive or adding G2A
directional look-ahead.

## Pre-unification seed1 / 10 m/s short-gate outcome

All 12 learning jobs finished all 100 episodes and exited normally. Results
are stored under
`journal_results/e5-v15-relative-heading-seed1-speedfloor10-short-100ep-v1`.
The three deterministic MCO-A*+EEAP-PSO instances were also run with the same
seed and orders under the `mco/` subdirectory.

| Algorithm | Level | Best ep. | Visits | Upload | `T` | `tau` | Outage | Outcome |
|---|---|---:|---:|---:|---:|---:|---:|---|
| DRM-HO | Low | 90 | 8/8 | 300/300 MB | 580.5 | 110.2 | 3.72 s | mission + QoS pass |
| DRM-HO | Medium | 30 | 8/8 | 700/700 MB | 635.6 | 261.6 | 3.22 s | mission + QoS pass |
| DRM-HO | High | 75 | 8/8 | 1000/1000 MB | 664.4 | 373.1 | 4.49 s | mission + QoS pass |
| EEGA-TD3 | Low | 80 | 8/8 | 300/300 MB | 887.2 | 115.1 | 3.57 s | mission + QoS pass |
| EEGA-TD3 | Medium | 95 | 8/8 | 700/700 MB | 819.5 | 268.5 | 18.30 s | mission pass, QoS fail; latest regressed |
| EEGA-TD3 | High | 10 | 2/8 | 210.6 MB | 208.8 | 79.4 | 1.90 s | fail |
| CAPUD-PPO | Low | 80 | 8/8 | 300/300 MB | 382.7 | 111.0 | 16.21 s | mission pass, QoS fail |
| CAPUD-PPO | Medium | 85 | 4/8 | 327.4 MB | 288.3 | 124.1 | 34.04 s | fail |
| CAPUD-PPO | High | 5 | 8/8 | 1000/1000 MB | 857.1 | 368.7 | 74.23 s | mission pass, QoS fail; latest regressed |
| SA-D3QN | Low | 15 | 8/8 | 300/300 MB | 721.1 | 113.8 | 8.59 s | mission pass, QoS fail |
| SA-D3QN | Medium | 50 | 8/8 | 700/700 MB | 790.7 | 256.6 | 7.23 s | mission pass, QoS fail |
| SA-D3QN | High | 55 | 8/8 | 1000/1000 MB | 885.7 | 372.8 | 8.06 s | mission pass, QoS fail; latest regressed |
| MCO-A*+EEAP-PSO | Low | deterministic | 8/8 | 300/300 MB | 403.0 | 114.6 | 5.31 s | mission pass, QoS fail |
| MCO-A*+EEAP-PSO | Medium | deterministic | 8/8 | 624.2/700 MB | 430.8 | 234.5 | 5.61 s | incomplete mission, QoS fail |
| MCO-A*+EEAP-PSO | High | deterministic | 8/8 | 816.4/1000 MB | 430.8 | 306.6 | 5.61 s | incomplete mission, QoS fail |

DRM-HO Low/Medium/High and EEGA-TD3 Low now satisfy both the full mission and
the 5 s continuous-outage constraint. DRM-HO Low, Medium, and High have 11,
12, and 6 QoS-feasible evaluation episodes respectively. The remaining
learning baselines complete navigation in several cases but do not satisfy
the outage constraint.

## Unified shared-reward CAPUD rerun

CAPUD-PPO Low/Medium/High were rerun for 100 episodes after restoring its
shared reward parameters to match EEGA-TD3 and SA-D3QN:
`contiguous_outage_penalty_cap=None`, `infeasible_penalty=1000`, and
`unvisited_point_penalty=0`. Results are under
`journal_results/e5-v15-relative-heading-seed1-speedfloor10-unified-reward-short-100ep-v1`.

| Level | Best ep. | Visits | Upload | `T` | `tau` | Outage | Pre-unification outage | Outcome |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Low | 90 | 8/8 | 300/300 MB | 361.4 | 112.4 | 17.61 s | 16.21 s | mission pass, QoS fail |
| Medium | 5 | 4/8 | 305.4 MB | 280.6 | 119.9 | 29.46 s | 34.04 s | fail |
| High | 10 | 4/8 | 452.0/1000 MB | 323.6 | 175.8 | 69.18 s | 74.23 s | fail |

Under the unified reward, CAPUD Low remains the only level that completes the
mission, Medium/High still stop at 4/8, and the earlier High ep5
full-mission/high-outage artifact no longer appears in `eval_best`. DRM-HO,
EEGA-TD3, and SA-D3QN were not rerun because their configurations did not
change.

## Launch command

```bash
SIMULATION_PROTOCOL_VERSION=v15 python run_final_e5.py \
  --output_root journal_results/e5-official-v15-relative-heading-seed1-speedfloor10-unified-reward-v1 \
  --plan_only
```

Current execution status (2026-12-23): all Mac training processes have stopped.
The failed absolute-heading attempt is retained under
`journal_results/e5-official-v15-absolute-high-exploration-v1/mac`; the
historical seed42 short-gate artifacts remain under
`journal_results/e5-v15-relative-heading-short-100ep-v1`; the current
seed1/speedfloor10 short-gate artifacts are retained under
`journal_results/e5-v15-relative-heading-seed1-speedfloor10-short-100ep-v1`;
the unified-reward CAPUD rerun is retained under
`journal_results/e5-v15-relative-heading-seed1-speedfloor10-unified-reward-short-100ep-v1`.
`journal_results/e5-v15-relative-heading-short-100ep-v1`.
