# MCO-A* + EEAP-PSO: final implementation

> Protocol: `paper-final-v12-b2-medium700-1000ep` (final-mac v13 map set)
> Status: restored to the source 10 m search lattice and revalidated on final-mac v13
> Full E5 learning-baseline matrix: deliberately not run

## What was implemented

The final MCO pipeline now has both required layers:

1. **EEAP-PSO order layer**: 8-point, payload-aware PSO with particle
   permutation updates and 2-opt refinement.
2. **MCO-A* trajectory layer**: position plus current contiguous-outage state,
   with hard pruning at the frozen `Cmax=5 s` budget and G2A information only.

The path is frozen after G2A-only planning. The A2G map is not used for
order/path decisions; it is used only by the common World evaluation to
compute the actual upload delay. MCO-A* uses the same strict segment-level
upload rule as every learning baseline: if the UAV reaches the next
inspection point while the previous point's payload is still pending, the
mission terminates as an incomplete-upload failure. MCO-A* remains a
point-to-point path planner for consecutive targets and does not add
upload-aware hovering or waiting behaviour. Its planned grid route is
executed as a continuous arc-length polyline at the configured 20 m/s cruise
speed; grid vertices are not treated as mandatory 0.1 s stop points.

The planner uses the source paper's **10 m eight-neighbour lattice**. Edge
outage uses `paper_average`: the endpoint outage probabilities are averaged,
and the outage state advances by
`average_probability × edge_flight_time` when the average exceeds the
threshold. The state is discretized with a 0.5 s outage bucket and A*
minimizes physical distance. Exact start, inspection and end points are
connected to the lattice; World replay retains the 0.1 s continuous ledger.

The planner stores the bucketed running outage duration in every A* state. A
path is accepted only while that state remains within the frozen budget.
Final reported feasibility and `C_max` are always measured by the World ledger:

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
