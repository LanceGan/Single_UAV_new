# v15 A2G-Blind Short Ablation (Superseded)

> The current requested run is the 3000-episode half-step formal ablation in
> `V15_A2G_BLIND_HALFSTEP_3000EP.md`. This file remains only as provenance
> for the earlier 100-episode short check.

## Scope

Run Low, Medium, and High A2G-blind DRM-HO arms for 100 episodes each.
Visible DRM-HO results come from the official v15 end-to-end experiment and
are not retrained here.

This follows the actual v14 blind convention: the archived v14 blind
checkpoints were trained for 100 episodes, while the v14 A2G-visible DRM-HO
was a 1000-episode formal run.

## Controlled comparison

The blind run retains the v15 DRM-HO architecture and all non-A2G settings:

- 12D observation and 2D action;
- `paper_lookahead` with `J=8`, `L=5`, and the level-specific PRIGA order;
- current G2A outage-probability feature and safest-G2A lookahead direction;
- v15 heading residual, speed floor, exploration, optimizer, termination,
  progress, G2A outage-risk, contiguous-outage, and upload-delay terms.

The only removed A2G paths are:

- current A2G SNR feature replaced by a fixed zero placeholder;
- A2G lookahead direction replaced by zero placeholders;
- A2G batch map query skipped during lookahead;
- A2G potential, upload-margin, and A2G-rate rewards set to zero;
- World's A2G-aware upload-leg bonus disabled.

The physical A2G channel is still simulated for data transfer; only policy
observability and A2G-dependent shaping are removed.

## Command

```bash
python3 run_v15_a2g_ablation.py \
  --output-root journal_results/e5-official-v15-a2g-blind-ablation-short-100ep-v1 \
  --episodes 100 \
  --parallel 3 \
  --device cpu
```

Use `--plan-only` to inspect the three commands without training.
