# V15 A2G-Blind Half-Step Formal Ablation

## Scope

Retrain all three A2G-blind DRM-HO arms for 3000 episodes while retaining the
V15 formal task, reward, exploration, architecture, and frozen PRIGA orders.
The only V15 protocol changes are:

- `delta_t_s: 0.1 -> 0.5`;
- `horizon_steps: 10000 -> 2000`;
- `version` changed to identify the half-step runtime protocol.

The physical mission horizon remains 1000 s, and payloads, radio maps,
inspection geometry, speed limit, acceptance radius, QoS budget, random seed,
and all learner settings remain unchanged.

## Correct A2G-blind contract

The blind actor retains the V15 12D network input shape so its network
architecture and parameter count match A2G-visible DRM-HO. A2G information is
removed as follows:

- current A2G SNR feature is a constant zero placeholder;
- A2G lookahead direction is a constant zero placeholder;
- lookahead queries only the G2A map, never the A2G map;
- A2G potential, upload-margin, and upload-rate rewards are zero;
- the world's A2G-aware upload-leg bonus is disabled;
- any MapGuide/preflight teacher is G2A-only and does not read A2G data.

The physical A2G channel is still simulated because payload transfer,
iteration termination, and reported metrics require it. The actor cannot
observe the A2G map, A2G SNR, or A2G-selected lookahead direction.

## Evaluation protocol

Training and deterministic checkpoint evaluations during training use the
half-step protocol (`0.5 s / 2000 steps`). Every 25 episodes, including
episode 3000, the actor checkpoint is saved. After training, all 120 candidate
actors per level are deterministically re-evaluated under the original V15
formal protocol (`0.1 s / 10000 steps`) with no guide, and the standard V15
objective ranking selects the final `eval_best`.

This keeps the final table comparable with the existing V15 E2E results rather
than mixing metrics produced under different physical time discretizations.

## Commands

```bash
python3 run_v15_a2g_ablation.py \
  --output-root journal_results/e5-official-v15-a2g-blind-halfstep-3000ep-v1 \
  --episodes 3000 \
  --parallel 3 \
  --device cpu

python3 evaluate_v15_a2g_blind_formal.py \
  --run-root journal_results/e5-official-v15-a2g-blind-halfstep-3000ep-v1 \
  --levels low medium high
```

The first command writes the final code hashes and all training commands to
`matrix_manifest.json`. The second writes candidate metrics, the selected
formal `eval_best` actor/trajectory, and `formal_evaluation_summary.json`.
