# MCO-A* + EEAP-PSO: final implementation

> Protocol: `paper-final-v3-b10-dense`
> Status: implementation and three-level validation complete
> Full E5 learning-baseline matrix: deliberately not run

## What was implemented

The final MCO pipeline now has both required layers:

1. **EEAP-PSO order layer**: 8-point, payload-aware PSO with particle
   permutation updates and 2-opt refinement.
2. **MCO-A* trajectory layer**: position plus contiguous-outage state,
   hard pruning at the 5 s outage budget, using G2A information only.

The path is frozen after G2A-only planning. The A2G map is not used for
order/path decisions; it is used only by the common World evaluation to
compute the actual upload delay. If upload is pending when the UAV approaches
the inspection disk, the common evaluation rule holds it at a safe point until
the payload is complete.

The planner uses a 2 m cardinal lattice, exactly matching one legal World move
at `20 m/s × 0.1 s`. This avoids the earlier mismatch where a 5 m planner edge
could skip intermediate outage samples. The previous closed-loop upload-hub
policy is archived; it was an A2G-influenced adaptation and is not used in the
fair A2G-blind baseline.

The search uses a conservative binary outage state. Final reported feasibility
and `C_max` are always measured by the World's continuous-outage ledger:

```text
C[n+1] = C[n] + P_out[n] * 0.1   if P_out[n] >= 0.5
C[n+1] = 0                       otherwise
```

## Three-level validation

MCO completed all eight inspection points, uploaded the full payload, and
remained below the 5 s continuous-outage bound on every load level:

| Load | T (s) | tau (s) | T+tau (s) | C_max (s) | Uploaded MB | Feasible |
|---|---:|---:|---:|---:|---:|---|
| Low | 459.2 | 26.2 | 485.4 | 4.1537 | 450 | yes |
| Medium | 459.2 | 49.5 | 508.7 | 4.1537 | 900 | yes |
| High | 459.2 | 79.0 | 538.2 | 4.1537 | 1500 | yes |

These are validation runs for the implemented MCO pipeline, not a claim that
the complete eight-method E5 matrix has been run.

Source:

```text
journal_results/v6-e5/mco_astar_eeap_pso/{low,medium,high}/metrics.json
```

## Cancelled learning matrix

The eight-pipeline E5 launcher and frozen order cache remain available, but the
21 learning runs were stopped after the scope clarification. Their short partial
artifacts were moved, not deleted, to:

```text
journal_results/v6-e5-cancelled-learning-20261201/
```

No partial learning run is included in the official summary.
