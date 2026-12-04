# MCO-A* + EEAP-PSO: final implementation

> Protocol: `paper-final-v4-final-six`
> Status: implementation complete; prior validation predates the 10 m endpoint protocol
> Full E5 learning-baseline matrix: deliberately not run

## What was implemented

The final MCO pipeline now has both required layers:

1. **EEAP-PSO order layer**: 8-point, payload-aware PSO with particle
   permutation updates and 2-opt refinement.
2. **MCO-A* trajectory layer**: position plus current contiguous-outage state,
   with hard pruning at the frozen `Cmax=5 s` budget and G2A information only.

The path is frozen after G2A-only planning. The A2G map is not used for
order/path decisions; it is used only by the common World evaluation to
compute the actual upload delay. If upload is pending when the UAV approaches
the inspection disk, the common evaluation rule holds it at a safe point until
the payload is complete.

The planner uses a 2 m eight-neighbour lattice. A cardinal edge is one legal
World move at `20 m/s × 0.1 s`; a diagonal edge is `2√2 m` and is therefore
charged as two World slots, with outage sampled at both execution points.
This preserves the physical speed/horizon while reducing grid-lock compared
with the former four-neighbour search. The previous closed-loop upload-hub
policy is archived; it was an A2G-influenced adaptation and is not used in the
fair A2G-blind baseline.

The planner stores the running binary outage streak in every A* state. A path
is accepted only while that state remains within the frozen budget. Final
reported feasibility and `C_max` are always measured by the World ledger:

```text
C[n+1] = C[n] + 0.1              if P_out[n] >= 0.5
C[n+1] = 0                       otherwise
```

## Historical three-level validation

The following `paper-final-v1`, 20 MHz, older-map validation is retained only
as provenance. It is not a current-protocol result.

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
