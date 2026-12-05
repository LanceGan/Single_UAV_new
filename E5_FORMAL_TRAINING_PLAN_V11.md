# E5 formal training plan v11 (superseded)

> Historical plan. The active common-guidance plan is
> `E5_FORMAL_TRAINING_PLAN_V12.md`.

- Branch: `feat/final-mac`
- Protocol: `paper-final-v4-final-six`
- Profile: `e5-official-v11-drm-guided-no-lookahead`
- Output root: `journal_results/e5-official-v11-drm-guided-no-lookahead`
- Seed: `1`
- Learning episodes: `3000`
- Evaluation interval: `25`

## DRM-HO short gate

DRM-HO uses an 8D current-state input with no local radio-map look-ahead. Its
A2G/G2A guidance weights are doubled relative to the shared learner contract.
Run its three-level short gate first:

```bash
python3 run_final_e5.py \
  --output_root journal_results/e5-official-v11-drm-guided-no-lookahead \
  --levels low medium high \
  --plan_only

python3 run_e5_navigation_gate.py \
  --pipeline drm_ho \
  --level low --level medium --level high \
  --parallel 3 \
  --gate-root journal_results/e5-drm-guidance-gate-v1/learning
```

## Machine allocation after the gate

| Machine | Pipelines | Learning instances | Concurrency |
|---|---|---:|---:|
| Win1 | DRM-HO, CAPUD | 6 | 3 CUDA |
| Win2 | Distance-TSP, SA-D3QN | 6 | 3 CPU |
| Mac | EEGA, MCO-A* | 3 learning + 3 deterministic | 6 CPU |

Commands use the same per-machine output roots under
`journal_results/e5-official-v11-drm-guided-no-lookahead/`. A machine must
generate its own v11 order cache before launch and reject stale profiles.

## Rules

- Do not reuse v8, v9 or v10 models.
- Keep QoS failures and planner failures as observed.
- MCO-A* remains deterministic and must be reported separately.
- Require protocol, all 8 points, complete upload, `T`, `tau`, contiguous
  outage `Cmax`, and positive-episode `eval_best` before accepting a result.
