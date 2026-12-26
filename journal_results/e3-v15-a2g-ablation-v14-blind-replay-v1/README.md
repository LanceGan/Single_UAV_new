# E3 A2G-observability ablation (v15 protocol, v14 blind actor)

This result bundle replaces the newly trained v15 blind arm with the three A2G-blind `eval_best` actors archived by v14.  The archived actors are deterministically replayed without retraining or guidance under the current v15 payload profiles, radio maps, probability-weighted outage ledger, and level-specific v15 PRIGA inspection orders.  The A2G-visible side is the retained v15 DRM-HO Lookahead-On `eval_best` evaluation.

Primary outputs:

- `summary.json` / `summary.csv`: six machine-readable records.
- `metrics_table.tex` / `metrics_table.md`: paper-ready table.
- `figures/e3_a2g_trajectories_v14blind_panel_{a,b,c}.pdf`: high-resolution trajectory panels on the A2G radio map.
- `blind/{low,medium,high}/`: replayed metrics and trajectories.
- `visible/{low,medium,high}/`: retained v15 visible reference.

The main `R_up` column is the arithmetic mean of `data_rate_mb_s` over every 0.1 s trajectory sample.  The upload-active mean is also stored in each record as `upload_active_mean_rate_mb_s`.

Reproduce with:

```bash
SIMULATION_PROTOCOL_VERSION=v15 python3 run_e3_a2g_v14_blind_ablation.py
SIMULATION_PROTOCOL_VERSION=v15 python3 plot_e3_a2g_v14_blind_ablation.py
```

The blind actors are from v14 (7D baseline observation) while the visible reference is the retained v15 Lookahead-On actor.  This cross-version pairing is intentional and follows the requested fallback to the archived v14 blind `eval_best` models.
