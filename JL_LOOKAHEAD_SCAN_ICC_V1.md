# DRM-HO J/L Lookahead Sensitivity Scan (ICC-style, 100 episodes)

This isolated branch (`codex/jl-lookahead-scan-icc-v1`) runs the revised
Medium and High parameter scans for the local radio-map lookahead mechanism.
It does not overwrite the older ablation results or any frozen V15 formal
result.

## Scan matrix

- `J` sweep with fixed `L=5`: `J = {4, 6, 8, 12, 16}`.
- `L` sweep with fixed `J=8`: `L = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}`.
- The shared point `(J=8, L=5)` is counted once, giving 14 unique points.
- For Medium, the shared default `(J=8, L=5)` reuses the official E2E
  DRM-HO Lookahead-On result and is not retrained. The other 13 points are
  new 100-episode Medium-only runs.
- For High, the official E2E DRM-HO arm uses Lookahead-Off and cannot serve
  as a J/L reference. Therefore all 14 High points, including `(J=8, L=5)`,
  are trained under the same 100-episode ICC-style configuration.
- Every new run uses seed `1`, Medium/High payloads at the selected level,
  and deterministic evaluation every 25 episodes.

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
- Medium payload vector `[73, 60, 136, 125, 55, 104, 63, 84]` MB or High
  payload vector `[102, 104, 154, 135, 129, 130, 118, 128]` MB, with PRIGA
  order `[1, 8, 6, 5, 4, 7, 2, 3]`.

Only `lookahead_directions` (`J`) and `lookahead_samples` (`L`, together with
the legacy `map_neighborhood_steps` field) vary among the 13 new runs.

The shared `(J=8, L=5)` reference is a separate formal E2E run with its own
protocol and budget. Figures must distinguish it from the 100-episode scan
points and must not describe all 14 points as equal-budget convergence runs.
This mixed-reference rule applies only to Medium. The High sweep is fully
equal-budget because all 14 High points are newly trained for 100 episodes.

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

Run the equal-budget High scan:

```bash
python3 run_jl_lookahead_scan.py \
  --level high \
  --output-root journal_results/jl-lookahead-scan-icc-style-100ep-high-v1 \
  --parallel 8 \
  --device cpu
```

The runner writes `matrix_manifest.json` before training and
`run_results.json` after completion. It refuses to overwrite incomplete or
configuration-mismatched runs.
