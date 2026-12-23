# v15 Formal Phase-1 Launch Plan

## 1. Scope

This phase formally trains all remaining learning frameworks:

- DRM-HO: Low/Medium/High
- SA-D3QN: Low/Medium/High
- EEGA-TD3: Low/Medium/High
- MCO-A*+EEAP-PSO: deterministic Low/Medium/High
- CAPUD-PPO: Low/Medium/High on Mac

CAPUD-PPO v6 has passed its 100-episode gate and is assigned to the Mac host.

Frozen scientific configuration:

- Branch: `feat/final-mac`
- `SIMULATION_PROTOCOL_VERSION=v15`
- Protocol: `paper-final-v13-relative-high-exploration-3000ep-seed1`
- Profile:
  `e5-official-v15-priga2-hotspots-3000ep-seed1-paper-lookahead-relative-heading-high-exploration-v4`
- Episodes: 3000
- Evaluation interval: 25
- Seed: 1
- Output root:
  `journal_results/e5-official-v15-relative-heading-seed1-speedfloor10-unified-reward-v1`

## 2. Machine assignment

| Machine | Pipelines | Jobs | Device / concurrency | Output subdirectory |
|---|---|---:|---|---|
| Mac | CAPUD-PPO | 3 learning | CPU, 3 workers | `.../capud` |
| Win1 | DRM-HO, SA-D3QN | 6 learning | CUDA, max 3 workers | `.../win1` |
| Win2 | EEGA-TD3, MCO-A*+EEAP-PSO | 3 learning + 3 deterministic | CPU, up to 6 workers | `.../win2` |
| CAPUD | launched on Mac | 3 | `--device cpu` | `.../capud` |

Do not split a pipeline's Low/Medium/High jobs across machines.

## 3. Common preparation

Before launching, each host must:

1. Preserve local uncommitted changes; do not run `git reset --hard`,
   `git checkout --`, or bulk overwrite local files.
2. Fetch and fast-forward `feat/final-mac` to the commit containing this file
   and profile `v4`.
3. Keep a fresh output root; never mix historical seed-42, diagnostic, or
   superseded CAPUD artifacts into the formal root.
4. Record the actual commit:

```bat
git rev-parse HEAD
```

5. Use a fresh output root. The commands below use separate `win1`/`win2`
   roots under the frozen Phase-1 root.

## 4. Win1: DRM-HO + SA-D3QN

```bat
set SIMULATION_PROTOCOL_VERSION=v15
set PYTHONUNBUFFERED=1
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set NUMEXPR_NUM_THREADS=1
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python run_final_e5.py ^
  --output_root journal_results/e5-official-v15-relative-heading-seed1-speedfloor10-unified-reward-v1/win1 ^
  --pipeline drm_ho ^
  --pipeline sa_d3qn ^
  --levels low medium high ^
  --parallel 3 ^
  --device cuda ^
  --plan_only
```

Verify `pending_count == 6` and exactly these job IDs:

```text
drm_ho/low
drm_ho/medium
drm_ho/high
sa_d3qn/low
sa_d3qn/medium
sa_d3qn/high
```

Then launch by removing `--plan_only`. If CUDA OOM occurs, reduce only
`--parallel` from 3 to 2; do not change episodes, seed, profile, data, device
type, or evaluation interval.

## 5. Win2: EEGA-TD3 + MCO-A*+EEAP-PSO

```bat
set SIMULATION_PROTOCOL_VERSION=v15
set PYTHONUNBUFFERED=1
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set NUMEXPR_NUM_THREADS=1

python run_final_e5.py ^
  --output_root journal_results/e5-official-v15-relative-heading-seed1-speedfloor10-unified-reward-v1/win2 ^
  --pipeline eega_td3 ^
  --pipeline mco_astar_eeap_pso ^
  --levels low medium high ^
  --parallel 6 ^
  --device cpu ^
  --plan_only
```

Verify `pending_count == 6` and exactly these job IDs:

```text
eega_td3/low
eega_td3/medium
eega_td3/high
mco_astar_eeap_pso/low
mco_astar_eeap_pso/medium
mco_astar_eeap_pso/high
```

Then launch by removing `--plan_only`. If CPU oversubscription is observed,
reduce `--parallel` to 4 or 3 without changing any scientific setting.

## 6. Mac: CAPUD-PPO v6

```bash
SIMULATION_PROTOCOL_VERSION=v15 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
python3 run_final_e5.py \
  --output_root journal_results/e5-official-v15-relative-heading-seed1-speedfloor10-unified-reward-v1/capud \
  --pipeline capud_g2a_tsp_ppo \
  --levels low medium high \
  --parallel 3 \
  --device cpu
```

Verified configuration:

- `pending_count = 3`;
- 7D continuous state and pure `[speed, heading]` PPO;
- automatic G2A sector association, with no learned BS action;
- shared task/G2A reward only; all CAPUD-specific auxiliary terms disabled;
- scheduled physical exploration matching EEGA-TD3/DRM-HO:
  heading 0.35 -> 0.15 rad, speed 1.5 -> 0.75 m/s, 65% decay, stagnation boost
  up to 2x;
- profile version:
  `capud-p3-continuous-shared-reward-td3-exploration-v6`.

## 7. Monitoring and completion

- Check that all assigned jobs on each machine start or queue correctly.
- Record `run_config.json`, `eval_history.json`, `training_history.npz`,
  stdout/stderr logs, TensorBoard events, and `eval_best` checkpoints.
- Review milestones at 250, 1000, 2000, and 3000 episodes; do not stop or
  retune a run merely because an early baseline fails QoS.
- A job is complete only at 3000 episodes with a positive-episode online
  `eval_best` and matching protocol/profile/map hashes.
- Do not mix earlier seed-42, pre-v6 CAPUD diagnostic, or unrelated
  experimental results into this Phase-1 root.
- After all assigned jobs finish and push validated artifacts, perform unified
  CPU reevaluation and aggregation.
