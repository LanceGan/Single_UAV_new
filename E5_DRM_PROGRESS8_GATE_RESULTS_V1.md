# E5 DRM-HO progress-weight gate v1

- Base protocol: `paper-final-v4-final-six`
- Base launch profile: `e5-official-v12-common-guidance`
- Controlled change: DRM-HO `progress_weight: 4 -> 8`
- Seed: `1`
- Episodes: `100`
- Evaluation interval: `5`
- Result root: `journal_results/e5-drm-progress8-gate-v1/learning`
- Baseline root: `journal_results/e5-drm-speed-boundary-gate-v1/learning`

Only DRM-HO `progress_weight` changed. The G2A/A2G guidance weights, speed
floor, heading parameterization, PRIGA order, maps, payloads, and every other
learner configuration remain frozen at v12.

## Completion audit

All three runs completed normally:

- return code `0`;
- `100/100` training episodes;
- `20` online evaluations per level;
- `8/8` inspection points and full payload upload at `eval_best`;
- eval-best actor and critic checkpoints present;
- `training_history.npz`, `eval_history.json`, and `run_config.json` complete.

## Eval-best comparison

| Level | Weight | Best ep | T (s) | tau (s) | T+tau (s) | Cmax (s) | QoS | Boundary |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Low | 4 | 95 | 497.2 | 44.3 | **541.5** | **4.5** | **pass** | **0** |
| Low | 8 | 40 | 537.5 | 43.5 | 581.0 | 5.1 | fail | 100 |
| Medium | 4 | 70 | 658.6 | 87.0 | 745.6 | 6.8 | fail | 0 |
| Medium | 8 | 85 | 547.4 | 83.8 | **631.2** | **4.7** | **pass** | 0 |
| High | 4 | 75 | 594.1 | 144.4 | **738.5** | 5.4 | fail | **94** |
| High | 8 | 80 | 659.2 | 143.6 | 802.8 | **5.3** | fail | 384 |

Relative to `progress_weight=4`:

| Level | Delta T+tau | Delta Cmax | QoS result | Boundary result |
|---|---:|---:|---|---|
| Low | `+39.5 s` | `+0.6 s` | pass -> fail | `0 -> 100` |
| Medium | `-114.4 s` | `-2.1 s` | fail -> **pass** | unchanged at `0` |
| High | `+64.3 s` | `-0.1 s` | still fail | `94 -> 384` |

## Reproducibility checks

- Medium had five QoS-feasible evaluations (`ep55`, `ep70`, `ep75`, `ep85`,
  `ep90`), not one isolated checkpoint.
- Low never reached `Cmax <= 5 s`; its minimum was `5.1 s`.
- High never reached `Cmax <= 5 s`; its minimum was `5.3 s`.
- `progress_weight=8` remains a diagnostic override. It is not promoted to the
  frozen v12 profile.

## Decision

`progress_weight=8` is not a global improvement:

- it materially improves Medium and makes the selected model QoS-feasible;
- it regresses Low from the only feasible v12 short-run result to infeasible;
- it worsens High `T+tau` and boundary behavior without satisfying QoS.

Do not replace the v12 DRM-HO configuration with weight 8. A lower intermediate
value, starting with `progress_weight=6`, is the next controlled test if this
direction is retained.

## Reproduction

```bash
python3 run_drm_progress_gate.py \
  --parallel 3 \
  --episodes 100 \
  --progress-weight 8
```
