# v15 DRM-HO QoS-Budget Scan (1000 Episodes)

## Matrix

- data levels: Low, Medium, High
- new budgets: `Q={2,4,6,8,10}` seconds
- episodes: 1000 per budget and level
- seed: 1
- evaluation interval: 25
- configuration: v15 DRM-HO `paper_lookahead`, J=8 and L=5
- fixed PRIGA order and v15 payload vector at each data level

This adds 15 training jobs. The default `Q=5` reference reuses the official
v15 end-to-end DRM-HO result at each matching data level.

For each budget, the G2A risk weight, QoS-violation penalty and conditional
completion outcome rewards follow `qos_scan.schedule_for_qos`; all non-QoS
v15 DRM-HO settings remain fixed.

## Command

```bash
python3 run_v15_qos_scan.py \
  --output-root journal_results/e5-official-v15-drm-qos-scan-1000ep-v1 \
  --episodes 1000 \
  --parallel 8 \
  --device cpu
```

Use `--plan-only` to inspect the 15 commands without training.
