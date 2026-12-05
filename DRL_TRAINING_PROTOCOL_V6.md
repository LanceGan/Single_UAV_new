# DRL training protocol v6 (superseded)

> This document is retained as historical provenance. The active protocol is
> `DRL_TRAINING_PROTOCOL_V11.md`, profile version
> `e5-official-v11-drm-guided-no-lookahead`.

This document freezes the six learning pipelines in the dense B10 E5 matrix.
The `e5-official-v6-map-aware` DRM-HO navigation gate passed for all three
loads and can proceed to formal training.

## Initialization and teachers

- All six learning pipelines start from random initialization without
  data-driven navigation pretraining.
- DRM-HO no longer uses a target-bearing anchor during online updates.
- No baseline uses G2A-safe navigation pretraining, a navigation anchor, a
  MapGuide/BC demonstration, or an online teacher.

## Map observability

- DRM-HO uses the `AB` action/observation variant with a 24D state:
  the 8D current state plus eight target-frame directions sampled five control
  steps ahead. At 20 m/s and 0.1 s per step this is a 10 m horizon.
- DRM-HO keeps the same far-target `5 m/s` minimum-speed rule used by the
  other CA-TD3 profiles; this is an action-parameterization constraint, not
  data-driven pretraining.
- Each of the eight DRM-HO directions contains the precomputed A2G mean SNR
  and G2A outage probability.
- Communication-TSP, Distance-TSP, EEGA, CAPUD and SA-D3QN keep their existing
  7D/8D current-position observations and do not receive local look-ahead
  features. Radio maps still enter their training through reward shaping.
- A2G-blind pipelines never receive an A2G observation or A2G-rate reward.

## Training reward

The evaluation objective remains `T + tau` with the 5 s
maximum-contiguous-outage constraint. Training adds:

- signed progress reward with weight `4.0`;
- dense G2A outage-risk shaping with weight `20.0`;
- pending-upload waiting cost with weight `10.0`;
- for A2G-aware methods only, normalized upload-rate shaping with weight `5.0`
  and reference rate `10 MB/s`.

## Evaluation metrics

Every evaluation records:

- `T`, `tau`, `T+tau`, and maximum contiguous outage;
- cumulative outage integral;
- mean G2A outage probability and high-outage time fraction;
- flight distance inside high-outage regions;
- upload-active time;
- mean, median, p10, and p90 upload rates;
- high-rate upload time fraction;
- mean A2G SNR and G2A outage probability during upload.

Checkpoint selection is best-effort and deterministic: complete mission first,
then inspection/upload progress, QoS feasibility, QoS excess, and finally
`T + tau`. Only positive training-episode evaluations can occupy `eval_best`.

## 100-episode gate

The previous `e5-official-v5-dense` six-by-three gate remains historical
provenance. DRM-HO changed its observation layout and initialization, so it
must pass a fresh three-level 100-episode gate:

```text
journal_results/e5-official-v6-map-aware/drm-lookahead-gates-v1/gate_summary.json
journal_results/e5-official-v6-map-aware/drm-lookahead-gates-v1/gate_summary.csv
```

The gate used 100 episodes, an evaluation every 5 episodes, seed 1, the frozen
DRM order and the existing reward:

| Level | Last eval | Best eval | Inspection/upload | QoS | `T+tau` | `Cmax` |
|---|---:|---:|---|---|---:|---:|
| Low | 100 | 100 | 8/8, 450 MB | yes | 941.6 s | 3.957 s |
| Medium | 100 | 5 | 8/8, 900 MB | no | 466.2 s | 21.328 s |
| High | 100 | 75 | 8/8, 1500 MB | no | 1093.1 s | 9.816 s |

All three jobs exited with return code 0, finished 100 episodes, retained an
online `eval_best` checkpoint, and had 8/8 at their final evaluation. The
Medium/High QoS failures remain valid observed outcomes and are not repaired or
forced to pass.

## Formal training

Formal E5 uses a fresh output root and the frozen profiles in
`final_launch_profiles.py`:

- `3000` training episodes per learning pipeline;
- deterministic guide-free evaluation every `25` episodes;
- seed `1`;
- the frozen order cache in
  `journal_results/e5-official-v6-map-aware/orders.json`;
- no reuse of short-run checkpoints;
- the three-machine split in `E5_FINAL_THREE_MACHINE_ASSIGNMENT.md`.

Machine-specific startup instructions are in `win-mac.md` and
`win2-mac.md`. Every machine must preserve local uncommitted changes and must
not rewrite the protocol while training is running.
