# Wu et al. dual-radio-map A*-PSO baseline

Source: Fahui Wu et al., *Energy minimization for cellular-connected
UAV-aided inspection systems: A dual radio map-driven hierarchical
optimization algorithm*, Computer Networks 277 (2026) 112027,
`10.1016/j.comnet.2026.112027`.

## Implemented layers

1. Worst-case RSRP map: `min` over 10,000 Rician/Rayleigh samples, matching
   the safety meaning of Eq. (19).
2. COP map: in `dual_quality` mode, select the minimum-COP sector among sectors
   whose worst-case RSRP passes the threshold. In `max_rsrp` mode, reproduce
   the paper's strongest-RSRP wording and pair it with that sector's COP.
3. A* path library over the start, eight inspection points, and end.
4. Random-key permutation PSO with 100 particles, 100 iterations,
   `w=0.1`, `c1=c2=0.3`.
5. Direct replay through the final World at 20 m/s, 0.1 s slots, and
   instantaneous A2G fading.

## Constraint modes

- `hard`: literal Wu-style hard RSRP and paired-COP gate on each 5 m node.
- `p3_budget`: main P3 adaptation. Wu's worst-case RSRP remains a hard map
  constraint; the hard per-node COP is replaced by the P3 continuous outage
  budget `C_max <= 5 s`, measured on 2 m execution samples.
- `p3_budget_exact`: state-augmented A* retaining the active and historical
  outage integrals. It is diagnostic and may be much slower.

The paper's literal hard-COP gate fragments the P3 map and makes the fixed
end point unreachable. `p3_budget` preserves the hierarchical dual-map/A*/PSO
mechanism without giving the baseline an impossible constraint.

## Speed and energy

P3 caps speed at 20 m/s. Under Wu's propulsion model, the unconstrained
unit-distance optimum is 29.0914 m/s, so the constrained optimum is 20 m/s.
At 80 N, the standard model gives approximately:

- propulsion power: 442.49 W;
- energy per metre: 22.1243 J/m.

## Reproduction corrections

- Eq. (19): use the minimum fading RSRP, not the printed `arg max`.
- Eq. (41): the second independent `arg max` of outage probability is
  inconsistent. The implementation never independently maximizes COP.
- A* terminates when the goal node is popped; it does not wait for the open
  list to become empty.
- Wu uses a 10 m analysis grid. P3 uses the frozen 5 m map and validates all
  2 m execution samples; this deviation is recorded in every run config.

## Commands

```bash
python3 run_wu_astar_pso.py \
  --level low \
  --objective mission \
  --planning_rate_source g2a_rsrp \
  --constraint_mode p3_budget \
  --association dual_quality
```

The P3 task-order objective is mission time. Because Wu's source paper does not
model the proposed A2G uplink map, the planning-time upload proxy is computed
only from G2A RSRP and noise. The A2G radio map is not read during order/path
decisions; it is used only after the order and A* path library are frozen, when
the common World evaluates upload delay. The source paper's dual radio maps are
the COP and worst-case RSRP maps, both G2A.

Smoke result:

```text
order            1 2 7 3 4 5 6 8
T                356.8 s
tau              25.6 s
T+tau            382.4 s
C_max            2.8842 s
uploaded         450 MB
inspection       8/8
QoS feasible     yes
```
