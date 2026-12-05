# CA-TD3 boundary-safe heading projection

## Root cause

The large CA-TD3 boundary counts were not random clipping noise. Replaying the
Distance-TSP + CA-TD3 High `eval_best` trajectory showed a single continuous
run of 383 boundary events:

- steps `4814–5196`;
- position slid along `x = 2000 m` from `y = 289 m` to `y = 931 m`;
- the actor continuously requested the `-30 deg` heading-residual limit;
- the intended velocity had a positive x component while the target was the
  final endpoint at `(1895, 1112) m`.

The World therefore clipped the aircraft to the right map edge on every slot.
This was a sustained wall-riding policy, not an occasional numerical error.

## Fix

`TargetBearingResidualActor` now checks whether the commanded next step would
leave the final-protocol operating rectangle. If it would:

1. the heading is projected to the current target bearing;
2. the learned target-bearing residual is retained everywhere else;
3. a 2 cm numerical inward guard is applied to prevent floating-point
   round-off from producing a one-slot violation on the exact boundary;
4. the same projection is applied to noisy training actions, deterministic
   evaluation actions, and TD3 target-policy smoothing.

The projection is opt-in:

```text
--boundary_heading_projection
--boundary_guard_margin_m 0
```

The recommended setting is `0 m` user margin plus the internal 2 cm numerical
guard. A 1 m margin was tested but caused unnecessary trajectory changes.

## Direct counterfactual on the existing v12 checkpoints

Applying only the new boundary projection to the original unguarded
`eval_best` actors produced:

| Pipeline | Level | Boundary before | Boundary after | T+tau before | T+tau after |
|---|---|---:|---:|---:|---:|
| DRM-HO | Low | 0 | 0 | 541.5 | 541.5 |
| DRM-HO | Medium | 0 | 0 | 745.6 | 745.6 |
| DRM-HO | High | 94 | **0** | 738.5 | 738.9 |
| Distance-TSP + CA-TD3 | Low | 438 | **0** | 589.4 | 588.1 |
| Distance-TSP + CA-TD3 | Medium | 189 | **0** | 646.2 | 646.3 |
| Distance-TSP + CA-TD3 | High | 383 | **0** | 668.7 | 668.1 |

Longest continuous outage was unchanged at two-decimal precision; DRM-HO High
changed from `5.4 s` to `5.5 s`.

## Retraining gate

Six fresh 100-episode runs used the v12 configuration plus boundary projection:

| Pipeline | Level | Best ep | T+tau | Cmax | QoS | Boundary |
|---|---:|---:|---:|---:|---|---:|
| DRM-HO | Low | 70 | 573.5 | 5.3 | fail | 0 |
| DRM-HO | Medium | 50 | 625.5 | **4.6** | **pass** | 0 |
| DRM-HO | High | 70 | 893.8 | 6.0 | fail | 0 |
| Distance-TSP + CA-TD3 | Low | 5 | 743.3 | 15.3 | fail | 0 |
| Distance-TSP + CA-TD3 | Medium | 95 | 616.5 | 40.5 | fail | 0 |
| Distance-TSP + CA-TD3 | High | 20 | 840.1 | 16.3 | fail | 0 |

All six runs completed 100 episodes, produced complete `8/8` and full-upload
eval-best trajectories, and had zero boundary violations.

The safety fix is therefore validated. The short retraining results also show
that QoS convergence changes under the constrained action space; these results
must not be presented as final performance without the full formal run.

## Result roots

- Recommended zero-user-margin gate:
  `journal_results/e5-ca-td3-boundary-guard-zero-margin-v1/learning`
- Rejected 1 m pre-emptive gate:
  `journal_results/e5-ca-td3-boundary-guard-v1/learning`
- Original v12 comparison:
  `journal_results/e5-drm-speed-boundary-gate-v1/learning`
  and `journal_results/e5-v12-other-learning-gates/learning`

## Reproduction

```bash
python3 run_ca_td3_boundary_gate.py \
  --parallel 6 \
  --episodes 100 \
  --guard-margin-m 0
```
