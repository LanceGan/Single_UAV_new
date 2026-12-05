# E5 formal training plan v10 (superseded)

> Historical plan. The active DRM-HO guidance revision is
> `E5_FORMAL_TRAINING_PLAN_V11.md`.

- Branch: `feat/final-mac`
- Protocol: `paper-final-v4-final-six`
- Launch profile: `e5-official-v10-heading-cones`
- Seed: `1`
- Learning episodes: `3000`
- Evaluation interval: `25`
- Action: `[speed, heading]`
- Acceptance: endpoint within `10 m`
- Output root: `journal_results/e5-official-v10-heading-cones`

## Heading profiles

| Pipeline | Heading parameterization |
|---|---|
| DRM-HO | target-bearing residual, `±30°` |
| Distance-TSP + CA-TD3 | target-bearing residual, `±30°` |
| EEGA + TD3 | target-bearing residual, `±30°` |
| CAPUD | target-bearing residual, `±20°` |
| SA-D3QN | target-bearing discrete action mask, `±30°` |

## Machine allocation

| Machine | Pipelines | Instances | Concurrency |
|---|---|---:|---:|
| Win1 | DRM-HO, CAPUD | 6 learning | 3 CUDA |
| Win2 | Distance-TSP, SA-D3QN | 6 learning | 3 CPU |
| Mac | EEGA, MCO-A* | 3 learning + 3 deterministic | 6 CPU |

## Order freeze

Each machine must generate the deterministic order cache for the same pushed
commit before starting:

```bash
python run_final_e5.py \
  --output_root journal_results/e5-official-v10-heading-cones/win1 \
  --levels low medium high \
  --plan_only
```

Win2 uses `/win2`. Mac uses the root without a machine suffix.

## Commands

Win1:

```bash
python run_final_e5.py \
  --output_root journal_results/e5-official-v10-heading-cones/win1 \
  --pipeline drm_ho \
  --pipeline capud_g2a_tsp_ppo \
  --levels low medium high \
  --parallel 3 \
  --device cuda
```

Win2:

```bash
python run_final_e5.py \
  --output_root journal_results/e5-official-v10-heading-cones/win2 \
  --pipeline distance_tsp_ca_td3 \
  --pipeline sa_d3qn \
  --levels low medium high \
  --parallel 3 \
  --device cpu
```

Mac:

```bash
python3 run_final_e5.py \
  --output_root journal_results/e5-official-v10-heading-cones \
  --levels low medium high \
  --plan_only

python3 run_final_mac_queue.py --workers 6
```

## Acceptance rules

- Use fresh v10 output directories; never reuse v8 or v9 models.
- Retain failed and QoS-infeasible outcomes without relabeling them.
- Require protocol validity, all 8 inspection points, complete payload upload,
  correct `T`, `tau`, `Cmax`, and a positive-episode `eval_best`.
- MCO-A* remains a deterministic failure until its planner expansion issue is
  resolved; do not fill it with target values.
- Merge machine outputs and run `summarize_final_all.py` after completion.
