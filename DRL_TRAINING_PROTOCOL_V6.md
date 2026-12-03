# DRL training protocol v6

This document freezes the six learning pipelines in the dense B10 E5 matrix.
The 100-episode navigation gate is complete, and formal training is approved
under the conditions below.

## Initialization and teachers

- Only DRM-HO keeps target-bearing navigation pretraining.
- The other five learning pipelines start from random initialization.
- No baseline uses G2A-safe navigation pretraining, a navigation anchor, a
  MapGuide/BC demonstration, or an online teacher.
- No local-map look-ahead features are added; the final actors use the existing
  7D/8D current-state observations.

## Training reward

The evaluation objective remains `T + tau` with the 5 s
maximum-contiguous-outage constraint. Training adds:

- signed progress reward with weight `4.0`;
- dense G2A outage-risk shaping with weight `20.0`;
- pending-upload waiting cost with weight `10.0`;
- for A2G-aware methods only, normalized upload-rate shaping with weight `5.0`
  and reference rate `10 MB/s`.

A2G-blind methods receive no A2G observation or upload-rate reward.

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
`T + tau`. The pretraining evaluation at episode 0 never occupies `eval_best`.

## Completed 100-episode gate

All six learning pipelines ran Low/Medium/High for 100 episodes with an
evaluation every 5 episodes. The machine-readable audit is:

```text
journal_results/e5-official-v5-dense/short-run-gate-summary.json
journal_results/e5-official-v5-dense/short-run-gate-summary.csv
```

Each cell below is `T+tau / Cmax / QoS`, where `Cmax` is the maximum contiguous
outage at `eval_best`:

| Pipeline | Low | Medium | High |
|---|---|---|---|
| DRM-HO | 404.3 / 2.998 / yes | 471.4 / 20.896 / no | 588.7 / 5.164 / no |
| Communication-TSP + CA-TD3 | 488.1 / 4.403 / yes | 793.9 / 6.665 / no | 865.3 / 6.588 / no |
| Distance-TSP + CA-TD3 | 815.1 / 19.101 / no | 502.2 / 49.277 / no | 608.4 / 14.709 / no |
| EEGA + TD3 | 645.3 / 3.830 / yes | 562.9 / 4.852 / yes | 1099.3 / 19.535 / no |
| G2A-aware TSP + CAPUD-inspired PPO | 603.2 / 19.644 / no | 1030.7 / 21.634 / no | 696.8 / 4.965 / yes |
| SA-D3QN | 543.1 / 4.775 / yes | 578.9 / 4.282 / yes | 620.8 / 7.784 / no |

Audit outcome:

- 18/18 runs exited successfully and reached 100 episodes;
- all 18 outputs are protocol-valid and contain an online `eval_best`
  checkpoint;
- every pipeline completed 8/8 inspection points and full payload upload in at
  least one level;
- QoS-infeasible levels and late-policy regressions are retained as observed
  results and are not repaired with a teacher;
- `formal_training_ready=true`.

The short-run gate verifies execution and navigation capability, not final
3000-episode convergence. A pipeline may still be QoS-infeasible after formal
training, and that outcome must remain in the final result accounting.

## Formal training

Formal E5 uses a fresh output root and the frozen profiles in
`final_launch_profiles.py`:

- `3000` training episodes per learning pipeline;
- deterministic guide-free evaluation every `25` episodes;
- seed `1`;
- the frozen order cache in
  `journal_results/e5-official-v5-dense/orders.json`;
- no reuse of short-run checkpoints;
- the three-machine split in `E5_FINAL_THREE_MACHINE_ASSIGNMENT.md`.

Machine-specific startup instructions are in `win-mac.md` and
`win2-mac.md`. Every machine must preserve local uncommitted changes and must
not rewrite the protocol while training is running.
