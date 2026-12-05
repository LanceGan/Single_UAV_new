# DRL training protocol v7 (superseded)

> Historical look-ahead/action contract. Use
> `DRL_TRAINING_PROTOCOL_V12.md` for the active common-guidance protocol.

- Profile version: `e5-official-v7-final-six`
- Simulation protocol: `paper-final-v4-final-six`
- Training seed: `1`
- Episodes per learning pipeline: `3000`
- Deterministic evaluation interval: `25`
- Action: `[speed, absolute heading]`
- Acceptance: endpoint within `10 m`
- QoS: `Cmax <= 5 s` with `P_out >= 0.5`

## Final main matrix

1. DRM-HO: PRIGA + CA-TD3
2. Distance-TSP + CA-TD3
3. MCO-A* + EEAP-PSO
4. EEGA + TD3
5. CAPUD-inspired PPO with G2A-aware TSP
6. SA-D3QN

Communication-oriented TSP + CA-TD3 and Wu A* + PSO are no longer part of
the formal E5 main table.

## Common initialization and navigation

- No learning pipeline uses data-driven navigation pretraining, a teacher,
  MapGuide/BC, or a navigation anchor.
- All continuous policies emit `[speed, heading]`.
- Continuous policies use a `30°` target-bearing residual limit.
- Outside the `10 m` goal radius, continuous policies use a minimum speed of
  `5 m/s`.
- SA-D3QN uses 33 discrete actions: hover plus 16 absolute headings at each of
  `10 m/s` and `20 m/s`; hover is masked outside the goal radius and headings
  are limited to `±30°` around the target bearing.
- Best-state rollback is disabled for every learner. Final selection uses the
  deterministic `eval_best` checkpoint only.

## Map observability

- DRM-HO uses the 24D AB observation with five control-step, 10 m local
  look-ahead in eight directions; each direction contains G2A outage
  probability and A2G mean SNR.
- Distance-TSP + CA-TD3 uses the 8D current-position dual-map observation and
  has no local look-ahead.
- EEGA, CAPUD and SA-D3QN use the 7D G2A-only observation.
- MCO-A* uses only G2A during planning.
- World upload physics uses the A2G channel for every method; only
  A2G-visible policies receive A2G observations or A2G-specific reward terms.

## Reward

All learning pipelines share:

```text
progress_weight = 4
outage_risk_weight = 20
contiguous_outage_weight = 100
upload_delay_weight = 10
```

A2G-visible CA-TD3 additionally uses:

```text
upload_rate_weight = 5
upload_rate_reference_mb_s = 10
```

Only DRM-HO uses:

```text
a2g_potential_weight = 10
```

G2A-only methods use:

```text
upload_rate_weight = 0
a2g_potential_weight = 0
```

CAPUD retains its separate G2A SINR-zone auxiliary reward and
communication-aware bounded training exploration. Evaluation uses the
deterministic policy mean without exploration.

## Completion and short gate

Every short run must retain a positive-episode `eval_best`; episode 0 cannot
occupy it. The next short gate covers:

- DRM-HO and the four other learning pipelines at all three loads;
- MCO-A* deterministic validation at all three loads.

Baseline QoS failure is retained as a real result and is not repaired with a
teacher or runtime takeover.
