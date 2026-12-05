# E5 formal training plan v12

- Branch: `feat/final-mac`
- Protocol: `paper-final-v4-final-six`
- Profile: `e5-official-v12-common-guidance`
- Output root: `journal_results/e5-official-v12-common-guidance`
- Seed: `1`
- Learning episodes: `3000`
- Evaluation interval: `25`

The first run after this configuration will be the DRM-HO three-level short
gate:

```bash
python3 run_final_e5.py \
  --output_root journal_results/e5-official-v12-common-guidance \
  --levels low medium high \
  --plan_only

python3 run_e5_navigation_gate.py \
  --pipeline drm_ho \
  --level low --level medium --level high \
  --parallel 3 \
  --gate-root journal_results/e5-drm-speed-boundary-gate-v1/learning
```

The gate specifically checks whether the 10 m/s cruise floor and stronger
boundary penalty reduce the prior Low/High `Cmax` and boundary-hugging behavior.

Do not reuse v10 or v11 models. Preserve failed and QoS-infeasible outcomes.
