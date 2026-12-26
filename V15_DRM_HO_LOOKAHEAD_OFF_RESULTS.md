# V15 ICC DRM-HO Lookahead-Off Results

Win2 pushed the complete three-level DRM-HO Lookahead-Off results in commit
`c9e8ba9`. The archived files are under:

`sync_bundles/v15-icc-formal-3000-v2-win2/drm_ho/`

Each data level contains a 3000-episode `training_history.npz`, 120 evaluation
records (`eval_history.json`), `run_config.json`, and `preflight.json`.

## Evaluation summary

| Level | eval_best ep. | Inspections | Upload | T (s) | tau (s) | Cmax (s) | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| Low | 1050 | 8/8 | 300/300 MB | 445.0 | 116.0 | 3.373 | Success |
| Medium | 1800 | 8/8 | 700/700 MB | 433.0 | 262.0 | 2.988 | Success |
| High | 25 | 4/8 | 486.49/1000 MB | 318.5 | 179.5 | 2.498 | Premature termination |

The High run has peak contiguous outage below 5 s, but it is not an overall
feasible result: only 4/8 points are inspected, only 486.49 MB is uploaded,
`mission_complete=false`, and `qos_feasible=false` because the mission ends
early. The wording in the win2 `SUMMARY.md` ("QoS feasible but incomplete
navigation") should therefore be read as the outage peak alone being within
threshold, not as formal task feasibility.

## Comparison with the archived Lookahead-On run

| Level | Mode | eval_best ep. | Inspections | Upload | T+tau (s) | Cmax (s) |
|---|---|---:|---:|---:|---:|---:|
| Low | On | 1950 | 8/8 | 300/300 MB | 562.5 | 3.455 |
| Low | Off | 1050 | 8/8 | 300/300 MB | 561.0 | 3.373 |
| Medium | On | 2950 | 8/8 | 700/700 MB | 716.5 | 4.469 |
| Medium | Off | 1800 | 8/8 | 700/700 MB | 695.0 | 2.988 |
| High | On | 275 | 8/8 | 1000/1000 MB | 1057.5 | 5.786 |
| High | Off | 25 | 4/8 | 486.49/1000 MB | n/a | 2.498 |

Lookahead-Off improves Low slightly and Medium by 21.5 s in this ICC-style
reward experiment. On High, Lookahead-On completes the mission but violates the
5 s peak-continuous-outage constraint, whereas Lookahead-Off terminates early
after only four inspections.
