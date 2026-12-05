# Final v6 experiment matrix and three-machine execution plan

> **Historical plan.** The active E5 matrix is defined by
> `E5_FINAL_SIX_ASSIGNMENT.md` and profile
> `e5-official-v11-drm-guided-no-lookahead`.

> **Superseded for E5:** the final launch assignment is now
> `E5_FORMAL_TRAINING_PLAN_V11.md`, using profile
> `e5-official-v11-drm-guided-no-lookahead` and output root
> `journal_results/e5-official-v11-drm-guided-no-lookahead`. The E5 table below is
> historical and must not be launched. Official E5 is self-contained and does
> not reuse old E1/E3 actors. The formal main table now contains six pipelines:
> DRM-HO, Distance-TSP + CA-TD3, MCO-A* + EEAP-PSO, EEGA + TD3, CAPUD, and
> SA-D3QN. E1 must use `Train_CAPUD.py` for the CAPUD baseline, not ordinary
> PPO labelled as a literature algorithm.

> Date: 2026-12-01  
> Branch: `feat/sumulation_final`  
> Protocol: `paper-final-v3-b10-dense`
> Scope: the original E1-E5 matrix only. Wu et al. and CAPUD are excluded
> from this plan and must not be launched.

## 1. Frozen common protocol

Every reported run must use the same protocol:

- eight inspection points;
- `delta_t = 0.1 s`;
- `10000` slots and `1000 s` mission horizon;
- `v_max = 20 m/s`;
- `kappa_out = 0.5`;
- `C_max <= 5 s`;
- `qos_enforcement = continue`;
- Low/Medium/High total payloads of `450/900/1500 MB`;
- the frozen maps under `results/radio_maps_v6_b10_dense`;
- seed `1`;
- deterministic guide-free `eval_best` evaluation;
- full upload, all eight inspection points, and reaching the endpoint are
  evaluated independently from QoS feasibility.

No result from `feat/mac` or old V5 may be mixed with this matrix, except the
already validated final-protocol MCO-A*+EEAP-PSO result described below.

## 2. Experiment groups

### E1: trajectory executors with fixed PRIGA order

| Executor | Levels | Training jobs |
|---|---|---:|
| Proposed CA-TD3 | Low/Medium/High | 3 |
| D3QN, Algorithm in `ref14` | Low/Medium/High | 3 |
| PPO, Algorithm in `ref1` | Low/Medium/High | 3 |
| MCO-A* with fixed PRIGA order | Low/Medium/High | 0 deterministic training runs |

Total learning runs: `9`.

Required outputs:

- reward curves for CA-TD3, D3QN, PPO;
- deterministic feasibility curves;
- four executor trajectories at every load over the A2G and G2A maps;
- complete `T`, `tau`, `T+tau`, `C_max`, upload, completion, and QoS table.

The three CA-TD3 runs are shared by E2, E4, and E5.

### E2: inspection-order component with a shared CA-TD3 executor

| Order method | Levels |
|---|---|---:|
| Proposed PRIGA | Low/Medium/High |
| Yang-style | Low/Medium/High |
| EEGA | Low/Medium/High |
| DRL-SA, G2A-aware SA | Low/Medium/High |
| SA-D3QN, distance-only SA | Low/Medium/High |
| EEAP-PSO | Low/Medium/High |

The original plan uses `6 x 3 = 18` actor-only assisted replays and does not
retrain CA-TD3 for each order.

Rules:

- use the corresponding E1 CA-TD3 actor for each load;
- all six orders for one load must be evaluated on the same device with the
  same evaluator;
- MapGuide takeover must be logged with start step, takeover length, and
  whether a full-restart fallback was used;
- a replay using assistance is not described as a pure actor-only result.

### E3: A2G-observability ablation

Fixed order: Distance-TSP.

| A2G observation | Levels | Training jobs |
|---|---|---:|
| Visible | Low/Medium/High | 3 |
| Blind | Low/Medium/High | 3 |

The visible runs are reused as the E5 Distance-TSP+CA-TD3 pipeline.

### E4A: QoS-budget sensitivity

Algorithm: PRIGA + CA-TD3.

Bundles:

```text
3 / 4 / 5 / 6 / 8 s
```

Levels: Low/Medium/High.

Total grid: `5 x 3 = 15`.

The three `5 s` runs are reused from E1, so this adds `12` training jobs.

### E4B: objective-weight sensitivity

Algorithm: PRIGA + CA-TD3 under the default `5 s` outage budget.

Weights:

```text
(0.8, 0.2), (0.5, 0.5), (0.2, 0.8)
```

Levels: Low/Medium/High.

Total grid: `3 x 3 = 9`.

The three `(0.5,0.5)` runs are reused from E1, so this adds `6` training jobs.

### E5: complete end-to-end frameworks

| Framework | Execution stack | Levels |
|---|---|---:|
| DRM-HO | PRIGA + CA-TD3 | 3 |
| Distance-TSP | Distance-TSP + CA-TD3 | 3 |
| Communication-TSP | Communication-oriented TSP + CA-TD3 | 3 |
| Algorithm in `ref34` | MCO-A* + EEAP-PSO | 3 |
| Algorithm in `ref13` | EEGA + TD3 | 3 |
| Algorithm in `ref15` | Weighted-TSP + TD3 | 3 |
| SA-D3QN | distance-only SA + D3QN | 3 |
| DRL-SA | G2A-aware SA + D3QN | 3 |

Reuse:

- DRM-HO: E1 CA-TD3;
- Distance-TSP: E3 A2G-visible;
- MCO-A*+EEAP-PSO: the completed final-protocol results in
  `journal_results/v6-e5/mco_astar_eeap_pso`.

Therefore E5 adds `5 x 3 = 15` learning runs:

```text
Communication-TSP + CA-TD3
EEGA + TD3
Weighted-TSP + TD3
SA-D3QN
DRL-SA
```

## 3. Total workload

Unique learning runs:

```text
E1                                              9
E3                                              6
E4 additional QoS/weight scans                 18
E5 additional learning baselines                15
--------------------------------------------------
Total unique learning runs                      48
```

Additional work:

```text
E1 MCO-A* fixed PRIGA, deterministic            3
E2 actor-only assisted replays                 18
E5 MCO-A*+EEAP-PSO                             3, already complete
Final unified re-evaluation of every actor     48
```

## 4. Three-machine ownership

### Win1: CUDA, 6 GB VRAM

Hard concurrency limit: **3 training workers**. Do not launch more than three
CUDA training processes at once on a 6 GB GPU.

| Group | Runs |
|---|---:|
| E1 CA-TD3 | 3 |
| E1 D3QN | 3 |
| E1 PPO | 3 |
| E5 SA-D3QN | 3 |
| E5 DRL-SA | 3 |
| **Training total** | **15** |

Win1 does not train E3 or E4.

After E1 actors become available:

- export the E1 CA-TD3 actors with `build_final_sync_bundle.py`;
- Mac runs the E2 assisted replays on its common CPU evaluator with
  `run_final_order_replay.py`.

Mandatory CUDA environment:

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
```

If a 6 GB GPU reports OOM, reduce to two CUDA workers. Do not reduce episode
count, horizon, network width, or evaluation interval.

### Mac: M4 Pro, CPU execution

The current M4 Pro queue uses up to 15 CPU workers with one BLAS thread per
worker. Do not run several MPS processes; the measured small-MLP throughput is
better on CPU.

| Group | Runs |
|---|---:|
| E5 Communication-oriented TSP + CA-TD3 | 3 |
| E5 EEGA + TD3 | 3 |
| E5 Weighted-TSP + TD3 | 3 |
| E4B objective-weight scan, excluding E1 center | 6 |
| **Training total** | **15** |

Mac also owns:

- E2 dependency-triggered assisted replay;
- the final common-device re-evaluation of every completed actor;
- unified JSON/CSV summaries and failure accounting;
- figure-generation and paper-repository update only after experimental freeze.

Environment:

```bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
```

### Win2: CPU-only

Use four CPU workers if the machine has at least eight logical cores;
otherwise use three.

| Group | Runs |
|---|---:|
| E3 A2G-visible + blind | 6 |
| E4A QoS-budget scan, excluding E1 center | 12 |
| **Training total** | **18** |

Win2 also runs:

- E1 MCO-A* with fixed PRIGA order;
- protocol/hash validation of its outputs;
- push of actor bundles and complete logs.

Environment:

```bat
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set NUMEXPR_NUM_THREADS=1
```

## 5. Parallel execution semantics

The matrix must be started as a three-machine pool, not as one experiment after
another:

```text
Win1: 3 CUDA training slots + continuous queue refill
Mac:  4 CPU training slots + dependency-triggered replay worker
Win2: 4 CPU training slots + continuous queue refill
```

The 6 GB Win1 GPU cannot physically host all CUDA runs concurrently. Parallel
means all machines and all available hardware slots are active at once, with a
shared work queue immediately backfilling every completed slot. A single job
per machine is prohibited.

Initial slots should cover different experiment groups:

```text
Win1: E1 CA-TD3 Low / Medium / High
Mac:  E4B Low / Medium / High + E5 Communication-TSP Low
Win2: E3 visible Low / Medium / High + E3 blind Low
```

When any slot finishes, launch the next global job of the same hardware class.
Do not wait for an entire E-number group to finish.

## 6. Dependency graph

```text
E1 CA-TD3 actors
  -> E2 actor-only order replays
  -> E5 DRM-HO
  -> E4 default 5 s / balanced centers

E3 A2G-visible actor
  -> E5 Distance-TSP+CA-TD3

E5 MCO-A*+EEAP-PSO
  -> already complete; validate and reuse

E1 MCO-A* fixed PRIGA
  -> independent; start on Win2

All completed actor checkpoints
  -> Mac common-device final evaluation
  -> JSON/CSV
  -> manuscript tables and figures
```

## 7. Per-run artifact contract

Every learning run must write:

```text
run_config.json
eval_history.json
training_history.npz
stdout.log
sync_bundles/final_v1/<machine>/<run-id>/actor_eval_best.pth
sync_bundles/final_v1/<machine>/<run-id>/MANIFEST.json
```

The manifest must include:

- git commit;
- machine and device;
- seed;
- method and data level;
- configuration hash;
- G2A and A2G SHA-256;
- `eval_best.episode`;
- actor SHA-256;
- `T`, `tau`, `T+tau`, `C_max`;
- visited points and uploaded MB;
- completion and QoS booleans;
- termination reason;
- stdout/stderr path.

Deterministic or replay runs use the same fields, with
`training_episodes = 0` where appropriate.

Do not commit `models/`, TensorBoard streams, temporary trajectories, or
`.DS_Store`.

## 8. Standardized final evaluation

Training-device metrics are diagnostics only. The final table must be rebuilt
from a common evaluator:

- run on Mac CPU with one process per actor or a controlled small worker pool;
- load each validated `eval_best` actor;
- disable exploration and MapGuide;
- run against the same map SHA-256 and test channel seed set;
- select no hyperparameter or checkpoint using test data;
- report incomplete and infeasible results without target substitution.

## 9. Queue priority

Priority is dependency-based, not a sequential experiment order:

1. E1 CA-TD3, E3 visible, and E4 independent runs.
2. E5 queues that do not depend on E1/E3.
3. E2 and E5 DRM/Distance as soon as their shared actors exist.
4. Final common-device evaluation.
5. Tables and figures only after all requested runs finish or are explicitly
   classified as failed/incomplete.

If a run fails:

- preserve the run directory and logs;
- record the exact exception or OOM;
- retry once with the same scientific configuration;
- for CUDA OOM only, reduce worker count or enable expandable segments;
- never change horizon, episode budget, network width, seed, or map silently.

## 10. Executable entrypoints

All queues reject stale order caches and mismatched completed configurations.

```bash
# Mac-owned E5 and E4B jobs
python run_final_mac_queue.py --workers 15

# Win1: E1 trajectory training only
python run_final_components.py \
  --machine win1 --device cuda --groups E1 --workers 3

# Win2: E3, E4A, and deterministic fixed-PRIGA MCO checks
python run_final_components.py \
  --machine win2 --device cpu --groups E3 E4A E1_MCO --workers 4

# Additional E5 learning jobs only; shared DRM/Distance jobs are excluded
python run_final_e5.py --output-root journal_results/final-v6/<machine> \
  --device cuda --parallel 3

# E2 after the three E1 CA-TD3 eval_best actors are synchronized
python run_final_order_replay.py \
  --actor-root journal_results/final-v6/<machine>/E1/ca_td3 \
  --output-root journal_results/final-v6/mac/E2 --workers 18

# Build actor synchronization bundles
python build_final_sync_bundle.py --machine <machine> \
  --run <completed-final-run> --copy-artifacts
```

`run_final_e5.py` runs only the 15 additional E5 learning jobs by default.
`--include-shared` is reserved for explicitly auditing all eight pipelines.
E4A jobs pass `--allow_qos_budget_override`; ordinary final runs remain fixed at
the 5 s budget.

## 11. Explicit exclusions

- DDPG is not in the final matrix.
- SAC is not in the final matrix.
- Wu et al. and CAPUD are outside the original E1-E5 matrix. CAPUD now has a
  tested P3-adapted core in `capud_ppo.py`, but it must not be mixed into E5
  without a separately declared experiment.
- No old `v4` or `v5` actor may be substituted into this matrix.
- `run_v5_matrix.py` is the archived protocol and must not launch final-v6
  experiments.
