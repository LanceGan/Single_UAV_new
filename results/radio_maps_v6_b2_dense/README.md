# 2 MHz dense dual-radio maps

- Protocol: `paper-final-v7-b2-balanced-payloads`
- Configuration: `configs/radio_map_v6_b2_dense.json`
- Grid: 401 × 401 at 5 m
- Samples per map: 10000
- Geometry: 600 non-overlapping buildings, explicit building/terrain LoS
- Geometry SHA-256: `02d1ccb18f82e3e0f04a3853da0c97cc0fc64f74a5a1edd27720c6d508a06aeb`

## Map statistics

| Map | Field | Range | Median / mean |
|---|---|---|---:|
| G2A | Coverage probability | 0.0004–1.0 | mean 0.7515 |
| G2A | Outage probability | 0.0–0.9996 | median 0.1773 |
| A2G | Mean-power SNR | 17.16–40.60 dB | median 33.41 dB |

The standalone figures show G2A coverage probability (`1 - outage
probability`) and A2G mean SNR, matching the fields used as backgrounds in
the final trajectory figures.

## Regeneration

```bash
python3 generate_radio_maps_v6.py \
  --config configs/radio_map_v6_b2_dense.json \
  --outdir results/radio_maps_v6_b2_dense

PYTHONPATH=/Users/ganruijie.1/.codex/skills/nature-figure/scripts \
python3 plot_radio_maps_v6.py \
  --directory results/radio_maps_v6_b2_dense
```

Source validation, PDF 5 pt glyph audit, and rendered collision audits pass for
both maps.
