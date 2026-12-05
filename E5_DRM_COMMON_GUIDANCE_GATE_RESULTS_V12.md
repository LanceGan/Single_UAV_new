# E5 DRM-HO common-guidance gate v12

- Protocol: `paper-final-v4-final-six`
- Profile: `e5-official-v12-common-guidance`
- Episodes: 100 per load
- Gate: `journal_results/e5-drm-speed-boundary-gate-v1/learning/gate_summary.json`

## Configuration changes

- CAPUD heading cone: `±30°`.
- All learners: `outage_risk_weight=40`, `contiguous_outage_weight=200`.
- Continuous learners: minimum cruise speed `10 m/s` outside the goal radius.
- World boundary:
  - 50 m soft safety margin;
  - stronger quadratic out-of-bounds penalty;
  - additional 2 s boundary-event penalty;
  - clipping remains as the final safety fallback.

## Eval-best results

| Level | Episode | Visits/upload | T (s) | tau (s) | T+tau (s) | Cmax (s) | QoS | Boundary hits |
|---|---:|---|---:|---:|---:|---:|---|---:|
| Low | 95 | 8/8, 450 MB | 497.2 | 44.3 | 541.5 | **4.5** | **pass** | 0 |
| Medium | 70 | 8/8, 900 MB | 658.6 | 87.0 | 745.6 | 6.8 | fail | 0 |
| High | 75 | 8/8, 1500 MB | 594.1 | 144.4 | 738.5 | 5.4 | fail | 94 |

## Speed and boundary behavior

| Level | Flight distance | Average speed | Previous v11 T | New v12 T |
|---|---:|---:|---:|---:|
| Low | 7477.5 m | 15.04 m/s | 799.2 s | 497.2 s |
| Medium | 8232.5 m | 12.50 m/s | 868.0 s | 658.6 s |
| High | 8951.4 m | 15.07 m/s | 841.2 s | 594.1 s |

The 10 m/s cruise floor removed most of the previous slow-flight regime.
Low/Medium boundary hits reached zero in their eval-best trajectories; High
dropped from 677 to 94.

## Gate outcome

All three loads complete 8/8 visits and full upload. Low satisfies QoS.
Medium remains 1.8 s above the contiguous-outage limit and High remains 0.4 s
above it. These failures are retained as measured.

## Automated verification

```text
503 passed, 14 skipped
```
