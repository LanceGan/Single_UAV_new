# Lookahead Ablation Performance Comparison Results

These three bar charts compare formal E1 Lookahead-On and Lookahead-Off
eval-best results across Low, Medium, and High data levels.

## Metric definitions

- Optimization objective value: `T + tau` (s);
- peak continuous outage: `T_out_peak` (s);
- average uplink rate: upload-active arithmetic mean (MB/s).

All six eval-best points are complete and QoS-feasible in the formal E1
protocol.

## Data

| Level | Mode | eval-best ep. | Objective (s) | Peak outage (s) | Avg. rate (MB/s) |
|---|---|---:|---:|---:|---:|
| Low | Lookahead-On | 750 | 650.9 | 2.45 | 2.774 |
| Low | Lookahead-Off | 1700 | 623.6 | 3.19 | 2.767 |
| Medium | Lookahead-On | 1150 | 911.4 | 4.17 | 2.719 |
| Medium | Lookahead-Off | 500 | 838.4 | 4.31 | 2.686 |
| High | Lookahead-On | 125 | 1062.8 | 4.89 | 2.642 |
| High | Lookahead-Off | 600 | 994.3 | 3.93 | 2.706 |

Lookahead-Off lowers the optimization objective by 27.3 s, 73.0 s, and
68.5 s at Low, Medium, and High, respectively. Lookahead-On has the smaller
peak outage at Low and Medium, while Lookahead-Off has the smaller peak outage
at High. Average uplink rate is higher for Lookahead-On at Low and Medium, and
higher for Lookahead-Off at High.

## Result files

- `journal_results/lookahead-ablation-performance-bars-v1/figures/e1_lookahead_performance_objective.{pdf,svg,png,tiff}`
- `journal_results/lookahead-ablation-performance-bars-v1/figures/e1_lookahead_performance_outage.{pdf,svg,png,tiff}`
- `journal_results/lookahead-ablation-performance-bars-v1/figures/e1_lookahead_performance_rate.{pdf,svg,png,tiff}`
- `journal_results/lookahead-ablation-performance-bars-v1/source_data/e1_lookahead_performance_points.csv`

The generating script and tests remain on `codex/reward-curve-icc-v1` at
commit `ff59014`.
