# E5 formal training plan v8 (superseded)

> Historical plan. The active mixed-heading launch sheet is
> `E5_FORMAL_TRAINING_PLAN_V12.md`.

- Branch: `feat/final-mac`
- Protocol: `paper-final-v4-final-six`
- Launch profile: `e5-official-v8-absolute-heading`
- Seed: `1`
- Learning episodes: `3000`
- Evaluation interval: `25`
- Action: `[speed, absolute heading]`
- Acceptance: endpoint within `10 m`
- Output root: `journal_results/e5-official-v8-absolute-heading`

All machines must fetch the final pushed commit, preserve local uncommitted
changes, and reject stale orders or checkpoints.

The completed 100-episode gate is recorded in
`E5_SHORT_TEST_RESULTS_V8.md`. It did not demonstrate a complete mission for
any learning pipeline, so the gate is explicitly failed. The commands below
launch the user-requested full-budget formal attempt under the frozen protocol;
they do not relabel the short-test failures as successes.

Before switching branches, run `git status --short`. If the checkout is dirty,
preserve it with a separate worktree or an explicit local commit rather than
using `git reset --hard`, `git checkout --`, or a mass overwrite.

## Freeze orders before starting

Each machine must generate the order cache from the pushed code before it
starts a learning run. The generation is deterministic for the fixed protocol
and seed.

Win1:

```bash
python run_final_e5.py \
  --output_root journal_results/e5-official-v8-absolute-heading/win1 \
  --levels low medium high \
  --plan_only
```

Win2:

```bash
python run_final_e5.py \
  --output_root journal_results/e5-official-v8-absolute-heading/win2 \
  --levels low medium high \
  --plan_only
```

Mac:

```bash
python3 run_final_e5.py \
  --output_root journal_results/e5-official-v8-absolute-heading \
  --levels low medium high \
  --plan_only
```

## Main pipelines

| Pipeline | Order layer | Executor | Instances |
|---|---|---|---:|
| DRM-HO | PRIGA | CA-TD3 | 3 |
| Distance-TSP + CA-TD3 | exact distance TSP | CA-TD3 | 3 |
| MCO-A* + EEAP-PSO | EEAP-PSO | MCO-A* | 3 |
| EEGA + TD3 | EEGA-style GA | TD3 | 3 |
| CAPUD | G2A-aware TSP | CAPUD-inspired PPO | 3 |
| SA-D3QN | distance-only SA | D3QN | 3 |

## Allocation

### Win1

- Hardware: 6 GB CUDA GPU
- Concurrency: 3 CUDA workers
- Pipelines: DRM-HO, CAPUD
- Instances: 6

```bash
git fetch origin
git switch feat/final-mac
git pull --ff-only origin feat/final-mac

python run_final_e5.py \
  --output_root journal_results/e5-official-v8-absolute-heading/win1 \
  --pipeline drm_ho \
  --pipeline capud_g2a_tsp_ppo \
  --levels low medium high \
  --parallel 3 \
  --device cuda
```

### Win2

- Hardware: CPU
- Concurrency: 3 workers
- Pipelines: Distance-TSP + CA-TD3, SA-D3QN
- Instances: 6

```bash
git fetch origin
git switch feat/final-mac
git pull --ff-only origin feat/final-mac

python run_final_e5.py \
  --output_root journal_results/e5-official-v8-absolute-heading/win2 \
  --pipeline distance_tsp_ca_td3 \
  --pipeline sa_d3qn \
  --levels low medium high \
  --parallel 3 \
  --device cpu
```

### Mac

- Hardware: CPU
- Concurrency: 6 workers
- Pipelines: EEGA + TD3, MCO-A* + EEAP-PSO
- Instances: 6

```bash
git fetch origin
git switch feat/final-mac
git pull --ff-only origin feat/final-mac

python3 run_final_mac_queue.py --workers 6
```

## After training

Collect the `win1/`, `win2/`, and `mac/` result trees on one machine without
overwriting unrelated local changes, then run the recursive summary tool:

```bash
python3 summarize_final_all.py \
  --root journal_results/e5-official-v8-absolute-heading/win1 \
  --root journal_results/e5-official-v8-absolute-heading/win2 \
  --root journal_results/e5-official-v8-absolute-heading/mac \
  --output-root journal_results/e5-official-v8-absolute-heading/summary
```

Before accepting any result, verify the protocol version, frozen order,
payload vector, 10000-step horizon, 10 m endpoint acceptance, complete upload,
`T`, transmission delay, worst contiguous outage `Cmax`, QoS feasibility, and
positive-episode `eval_best`. Failed or partially completed runs remain
explicit failures.

## Formal rules

- Formal runs use fresh output directories and never reuse short-gate models.
- No teacher, MapGuide, BC, target-bearing pretraining, or anchor.
- Continuous actors use unrestricted absolute headings.
- SA-D3QN uses all 16 absolute headings and masks only hover outside the goal.
- MCO keeps `(position, contiguous outage slots)` in the A* state and prunes
  paths above the 50-slot outage budget.
- Every completed learning run retains a positive-episode `eval_best`.
- Incomplete or infeasible outcomes remain visible and must not be filled with
  target values.
