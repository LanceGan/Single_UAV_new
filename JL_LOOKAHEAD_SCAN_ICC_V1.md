# DRM-HO J/L Lookahead Sensitivity Scan (ICC-style, 100 episodes)

This isolated branch (`codex/jl-lookahead-scan-icc-v1`) runs the revised
Medium-only parameter scan for the local radio-map lookahead mechanism.  It
does not overwrite the older ablation results or any frozen V15 formal result.

## Scan matrix

- `J` sweep with fixed `L=5`: `J = {4, 6, 8, 12, 16}`.
- `L` sweep with fixed `J=8`: `L = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}`.
- The shared point `(J=8, L=5)` is counted once, giving 14 unique points.
- The shared default `(J=8, L=5)` reuses the official E2E Medium DRM-HO
  Lookahead-On result and is not retrained.
- The other 13 points are new 100-episode Medium-only runs with seed `1` and
  evaluation every 25 episodes.

## New-run configuration

The 13 new points use the canonical ICC-style DRM-HO command already used by
the reward-curve branch:

- `SIMULATION_PROTOCOL_VERSION=v16`;
- `delta_t=0.5 s`, `horizon=2000` steps;
- `vmax=20 m/s`, acceptance radius `20 m`, segment arrival mode;
- 12D observation and 2D absolute `[speed, heading]` action, heading
  parameterized as a target-bearing residual;
- ICC adaptive exploration with the same reward and navigation settings as
  the current ICC-style formal DRM-HO configuration;
- Medium payload vector `[73, 60, 136, 125, 55, 104, 63, 84]` MB and PRIGA
  order `[1, 8, 6, 5, 4, 7, 2, 3]`.

Only `lookahead_directions` (`J`) and `lookahead_samples` (`L`, together with
the legacy `map_neighborhood_steps` field) vary among the 13 new runs.

The shared `(J=8, L=5)` reference is a separate formal E2E run with its own
protocol and budget. Figures must distinguish it from the 100-episode scan
points and must not describe all 14 points as equal-budget convergence runs.

## Commands

Inspect the 13-job plan:

```bash
python3 run_jl_lookahead_scan.py \
  --plan-only \
  --device mps
```

Run all 13 new points, with two concurrent jobs:

```bash
python3 run_jl_lookahead_scan.py \
  --output-root journal_results/jl-lookahead-scan-icc-style-100ep-v1 \
  --parallel 2 \
  --device mps
```

Run a subset on another host:

```bash
python3 run_jl_lookahead_scan.py \
  --output-root journal_results/jl-lookahead-scan-icc-style-100ep-v1 \
  --points J4_L5 J6_L5 \
  --parallel 2 \
  --device cuda
```

The runner writes `matrix_manifest.json` before training and
`run_results.json` after completion. It refuses to overwrite incomplete or
configuration-mismatched runs.
