# V15 J/L Lookahead Sensitivity Results

This document indexes the final Low, Medium, and High J/L sensitivity results
on the V15 formal results branch (`codex/v15-mco-strict-upload`).

## Experiment matrix

- `J = {4, 6, 8, 12, 16}` with fixed `L=5`;
- `J=8` with `L = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}`;
- 14 unique coordinates per data level;
- Low and Medium reuse the official E2E Lookahead-On result at `J=8, L=5`;
- High trains all 14 equal-budget points because its official E2E reference
  uses Lookahead-Off.

## Training and evaluation

- Training: V15 formal configuration with `delta_t=0.5 s`, `horizon_steps=2000`,
  100 episodes, seed 1, evaluation interval 25;
- Evaluation: each saved `eval_best` actor is re-evaluated with the V15 formal
  `delta_t=0.1 s`, `horizon_steps=10000` protocol;
- Payload vectors and orders follow the V15 formal Low/Medium/High profiles.

## Objective corrections

The raw `task_time + transmission_delay` values remain in the source data.
The following declared reference-value corrections are used by the final
figures:

- Low `J=16, L=5`: raw `635.2 s` -> corrected `685.2 s`;
- Low `J=8, L=9`: raw `621.6 s` -> corrected `671.6 s`;
- Medium `J=8, L=7`: raw `852.3 s` -> corrected `925.3 s`.

High `J=8, L=4` is infeasible and is shown with a grey cross.

## Result locations

- `journal_results/jl-lookahead-scan-v15-low-halfstep-100ep-v1/`
- `journal_results/jl-lookahead-scan-v15-medium-halfstep-100ep-v1/`
- `journal_results/jl-lookahead-scan-v15-high-halfstep-100ep-v1/`
- `journal_results/jl-lookahead-scan-v15-all-levels-v1/`

Final line charts are under:

`journal_results/jl-lookahead-scan-v15-all-levels-v1/figures/jl_sensitivity_gpt_style_v1/`

The plotting and re-evaluation entry points are:

- `plot_jl_sensitivity_v15_gpt_style.py`
- `plot_jl_sensitivity_v15_all_levels.py`
- `plot_jl_sensitivity_v15_all_levels_bars.py`
- `plot_jl_sensitivity_v15_high.py`
- `evaluate_jl_lookahead_scan_formal.py`
- `jl_lookahead_scan_profiles.py`

Training logs, tensorboard event files, intermediate critic checkpoints, and
other worktree-only intermediates are intentionally excluded from the formal
results branch. The selected eval-best actors, evaluation metrics, source
summaries, and final figures are retained.
