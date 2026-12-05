# E5 DRM-HO guided-reward gate v11

- Protocol: `paper-final-v4-final-six`
- Profile: `e5-official-v11-drm-guided-no-lookahead`
- Episodes: 100 per level
- Evaluation interval: 5
- Source: `journal_results/e5-drm-guidance-gate-v1/learning/gate_summary.json`

## Configuration

DRM-HO no longer reads local radio-map look-ahead samples. It uses the 8D
current-state input and keeps the `±30°` target-bearing residual.

Reward guidance was strengthened only for DRM-HO:

```text
progress_weight = 4
outage_risk_weight = 40
contiguous_outage_weight = 200
a2g_potential_weight = 20
upload_delay_weight = 10
upload_rate_weight = 10
```

The other learners retain their previous reward configuration.

## Results

| Level | Gate | Best episode | Visits/upload | T (s) | tau (s) | T+tau (s) | Cmax (s) | QoS |
|---|---|---:|---|---:|---:|---:|---:|---|
| Low | pass | 35 | 8/8, 450 MB | 799.2 | 45.4 | 844.6 | 7.3 | fail |
| Medium | pass | 95 | 8/8, 900 MB | 868.0 | 86.1 | 954.1 | 4.8 | pass |
| High | pass | 40 | 8/8, 1500 MB | 841.2 | 144.9 | 986.1 | 7.3 | fail |

All three final evaluations remained at 8/8 and complete upload. The gate
therefore passes navigation feasibility, while Low/High remain QoS-infeasible.

## Training-time comparison

The local 100-episode runtime with map look-ahead was:

```text
Low     2842.8 s
Medium  2381.1 s
High    2413.2 s
```

Without local look-ahead and with stronger communication guidance:

```text
Low     2367.8 s
Medium  1955.9 s
High    2587.4 s
```

Low and Medium are faster; High is slower in this single seed. The mean runtime
drops from about 2545.7 s to 2303.7 s, approximately 9.5%. The look-ahead query
is not the only runtime cost, so removing it does not produce a proportional
speedup.

## Automated verification

```text
501 passed, 14 skipped
```

## Eval-best trajectory figures

Actual deterministic trajectories were regenerated from each level's
`eval_best` actor:

```text
journal_results/e5-drm-guidance-gate-v1/figures/
```

The overview contains A2G uplink SNR and G2A coverage probability columns for
all three load levels. Six separate level/map figures are also provided.
Rendered PDF collision audits report no failures or warnings, all text is at
least 5 pt, and the panel-alignment gate passes.
