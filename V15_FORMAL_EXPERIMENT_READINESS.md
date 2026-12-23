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

## Three-machine assignment

All machines must use commit `be2d31a` or a newer commit on
`feat/final-mac` and set `SIMULATION_PROTOCOL_VERSION=v15`. Do not split one
pipeline's Low/Medium/High jobs across machines. Each machine uses its own
output root:

| Machine | Pipelines | Jobs | Output root | Concurrency |
|---|---|---:|---|---|
| Mac | DRM-HO | 3 learning | `journal_results/e5-official-v15-absolute-high-exploration-v1/mac` | 3 CPU workers |
| Win1 | CAPUD-PPO, SA-D3QN | 6 learning | `journal_results/e5-official-v15-absolute-high-exploration-v1/win1` | 3 CUDA workers |
| Win2 | EEGA-TD3, MCO-A*+EEAP-PSO | 3 learning + 3 deterministic | `journal_results/e5-official-v15-absolute-high-exploration-v1/win2` | 3 CPU workers |

Mac must not be assigned CAPUD, EEGA, SA-D3QN, or MCO-A*. Win1 must pull at
least `be2d31a` before starting SA-D3QN so that its live TensorBoard reward
curve and episode-level loss/epsilon history are recorded.

Mac (DRM-HO):

```bash
SIMULATION_PROTOCOL_VERSION=v15 PYTHONUNBUFFERED=1 python3 run_final_e5.py \
  --output_root journal_results/e5-official-v15-absolute-high-exploration-v1/mac \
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
  --output_root journal_results/e5-official-v15-absolute-high-exploration-v1/win1 ^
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
  --output_root journal_results/e5-official-v15-absolute-high-exploration-v1/win2 ^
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

Current execution status (2026-12-23): the three Mac DRM-HO jobs were stopped
and retained for diagnosis after every deterministic evaluation timed out
with `0/8` inspection points and `0 MB` uploaded. They stopped at Low episode
1222, Medium episode 1234, and High episode 1263. Do not relaunch this output
root until the policy-collapse cause is fixed. Win1 has not pushed a v15
launch or result; Win2 reported that MCO-A* completed and EEGA-TD3 is running.
