# DRM-HO High J/L Lookahead Scan Using the V15 Formal Configuration

This branch (`codex/jl-lookahead-scan-v15-high`) runs a 100-episode short
sensitivity scan on the **High** data profile using the frozen V15 formal
DRM-HO configuration with a faster slot discretization.

## Matrix

- `J = {4, 6, 8, 12, 16}` with fixed `L=5`;
- `J=8` with `L = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}`;
- 14 unique points, all trained from scratch for 100 episodes;
- no external default point is reused, because the official E2E High arm
  uses Lookahead-Off and is not a valid J/L reference.

## Configuration

All 14 points use the formal V15 profile. Only the slot duration and maximum
step count are changed:

- `delta_t=0.5 s`, maximum `2000` steps per episode (physical horizon remains
  `1000 s`);

Everything else remains V15 formal:

- `vmax=20 m/s`, acceptance radius `10 m`, endpoint arrival;
- formal V15 reward (`a2g_potential_weight=5`,
  `a2g_upload_margin_weight=20`, `upload_rate_weight=5`);
- target-bearing residual heading, `scheduled_adaptive` exploration;
- High payload vector `[102, 104, 154, 135, 129, 130, 118, 128]` MB;
- PRIGA order `[1, 8, 6, 5, 4, 7, 2, 3]`;
- seed `1`, deterministic evaluation every 25 episodes.

Only `lookahead_directions`, `lookahead_samples`, and the legacy
`map_neighborhood_steps` field vary.

## Command

```bash
python3 run_jl_lookahead_scan.py \
  --level high \
  --protocol-style v15-formal-halfstep \
  --output-root journal_results/jl-lookahead-scan-v15-high-halfstep-100ep-v1 \
  --parallel 8 \
  --device cpu
```

The runner records the V17 half-step protocol, V15 base profile, source hashes,
map hashes, all 14 commands, per-job completion status, and refuses to
overwrite incomplete or configuration-mismatched runs.
