# DRM-HO G2A guidance boost v1 (cancelled)

> This experiment was cancelled before completion. Its outputs remain
> provenance only and must not be mixed with the conditional-completion run.

This short-run experiment changes only the DRM-HO G2A reward guidance.

| Parameter | Previous | This run |
|---|---:|---:|
| `outage_risk_weight` | 40 | 80 |
| `contiguous_outage_weight` | 200 | 400 |
| `a2g_potential_weight` | 20 | 20 |
| `upload_rate_weight` | 10 | 10 |

All other learning profiles retain G2A weights `40/200`. The protocol,
payloads, action space, navigation constraints, and A2G guidance of DRM-HO are
unchanged.

Output root:

```text
journal_results/e5-v13-drm-strong-g2a-short-run-v1/full-mission-gates-v1
```
