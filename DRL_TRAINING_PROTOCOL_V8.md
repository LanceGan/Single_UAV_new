# DRL training protocol v8 - absolute heading (superseded)

> Historical protocol. The active mixed-heading protocol is
> `DRL_TRAINING_PROTOCOL_V11.md`, profile
> `e5-official-v11-drm-guided-no-lookahead`.

- Profile version: `e5-official-v8-absolute-heading`
- Simulation protocol: `paper-final-v4-final-six`
- Training seed: `1`
- Episodes: `3000`
- Evaluation interval: `25`
- Action: `[speed, absolute heading]`
- Acceptance: endpoint within `10 m`

## Heading representation

Continuous learners emit an unrestricted absolute heading. The target-relative
vector remains in the state and progress reward, but no target-bearing angle
cone is applied.

D3QN keeps its 33 discrete actions: hover plus 16 absolute headings at each of
`10 m/s` and `20 m/s`. All headings remain available; hover is forbidden
outside the `10 m` goal radius.

## DRM-HO look-ahead

DRM-HO samples eight directions on a five-step, 10 m ring. It exposes six
compact world-coordinate features:

```text
best-A2G direction x, y
best-A2G normalized quality
safest-G2A direction x, y
safest-G2A normalized outage probability
```

The resulting DRM-HO state dimension is `14`. Unit vectors avoid angle-wrap
discontinuities and align directly with absolute-heading actions.

## Shared reward

```text
progress_weight = 4
outage_risk_weight = 20
contiguous_outage_weight = 100
upload_delay_weight = 10
```

A2G rate shaping is enabled only for A2G-visible CA-TD3. The A2G potential term
is used only by DRM-HO.
