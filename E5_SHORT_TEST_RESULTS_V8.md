# E5 final-six short-test results v8

- Protocol: `paper-final-v4-final-six`
- Launch profile: `e5-official-v8-absolute-heading`
- Learning runs: 100 episodes, evaluation every 5 episodes, seed 1
- Test date: 2026-12-05
- Gate evidence:
  `journal_results/e5-final-six-gates-v4-absolute-heading/`
- Unified audit:
  `journal_results/e5-official-v8-absolute-heading/short-run-gate-summary.{json,csv}`

## Learning results

All 15 learning processes returned successfully, produced valid protocol
outputs, completed all 100 episodes, and retained a positive-episode
`eval_best` checkpoint. However, none of the five learning pipelines
demonstrated a complete mission at any load level.

| Pipeline | Low | Medium | High | Gate |
|---|---|---|---|---|
| DRM-HO | 0/8, 0 MB, timeout | 0/8, 0 MB, timeout | 0/8, 0 MB, timeout | fail |
| Distance-TSP + CA-TD3 | 0/8, 0 MB, timeout | 0/8, 0 MB, timeout | 0/8, 0 MB, timeout | fail |
| EEGA + TD3 | 0/8, 0 MB, timeout | 0/8, 0 MB, timeout | 0/8, 0 MB, timeout | fail |
| CAPUD | 0/8, 0 MB, timeout | 0/8, 0 MB, timeout | 0/8, 0 MB, timeout | fail |
| SA-D3QN | 0/8, 0 MB, timeout | 0/8, 0 MB, timeout | 0/8, 0 MB, timeout | fail |

The 1000 s task-time values in these timeout evaluations are horizon
ceilings, not completed task times. No failed run is treated as a target
result or as QoS-feasible.

## MCO-A* + EEAP-PSO

All three deterministic MCO runs ended with:

```text
RuntimeError: MCO-A* route planning failed:
maximum expansions reached before the goal
```

The metrics below are partial diagnostics before planner termination. They
must not be reported as completed `T`, transmission delay, `T + tau`, or a
successful pipeline result.

| Level | Visited | Uploaded MB | Partial T (s) | Partial tau (s) | Partial Cmax (s) | Status |
|---|---:|---:|---:|---:|---:|---|
| Low | 3 | 100.0 | 179.9 | 10.7 | 3.7 | planner failure |
| Medium | 2 | 75.0 | 171.1 | 7.1 | 3.8 | planner failure |
| High | 0 | 0.0 | 0.0 | 0.0 | 0.0 | planner failure |

## Gate decision

- All 15 learning outputs are structurally valid.
- `all_checkpoints_present = true`.
- `every_pipeline_completed_full_mission_at_least_once = false`.
- `formal_training_ready = false`.
- The six-pipeline formal matrix remains the frozen assignment, but launching
  the 3000-episode runs is an explicit full-budget attempt requested by the
  user, not a claim that the short gate passed.

## Automated verification

| Check | Result |
|---|---|
| Full Python test suite | `499 passed, 14 skipped` |
| Learning jobs present | 15/15 |
| Learning run prefixes completed | 15/15 |
| Positive-episode eval-best checkpoints | 15/15 |
| Complete missions shown in short gate | 0/5 pipelines |
| MCO valid complete missions | 0/3 |
