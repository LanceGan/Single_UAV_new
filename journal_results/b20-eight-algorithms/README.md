# B20 eight-algorithm comparison

This directory is the frozen B20 comparison requested for the eight E5
end-to-end pipelines. It does not import or mix any B10 result.

## Protocol

- Protocol: `paper-final-v1`
- Bandwidth: 20 MHz
- Time slot: 0.1 s
- Mission horizon: 1000 s
- Inspection points: 8
- Learning evaluation: deterministic `eval_best`, no MapGuide or exploration
  noise
- Loads: Low, Medium, High

## Files

- `metrics.json`: complete machine-readable records, including source paths,
  actor/trajectory hashes, inspection order, T, tau, T+tau, maximum contiguous
  outage, cumulative outage, visits, uploads, feasibility, and provenance.
- `metrics.csv`: the same 24 records as a long-form CSV.
- `metrics.md`: compact human-readable result table with inspection order.
- `trajectories.npz`: all trajectories in one aggregate archive.
- `trajectories/`: one meter-coordinate trajectory file per algorithm and load.
- `figures/`: eight independent trajectory figures, each containing Low,
  Medium, and High without a radio-map background.
- `figure_manifest.json`: method-to-figure and method-to-trajectory mapping.
- `provenance.json`: source-machine mapping and historical replay caveats.
- `qa/`: source, PDF glyph-size, single-panel applicability, and rendered
  collision-audit records.

## Figure mapping

| Algorithm | Figure |
|---|---|
| DRM-HO | `figures/b20_trajectory_drm-ho.pdf` |
| Communication-TSP + CA-TD3 | `figures/b20_trajectory_communication-tsp-plusca-td3.pdf` |
| Distance-TSP + CA-TD3 | `figures/b20_trajectory_distance-tsp-plusca-td3.pdf` |
| MCO-A* + EEAP-PSO | `figures/b20_trajectory_mco-a-astar-pluseeap-pso.pdf` |
| EEGA + TD3 | `figures/b20_trajectory_eega-plustd3.pdf` |
| CAPUD-inspired PPO | `figures/b20_trajectory_capud-inspiredppo.pdf` |
| SA-D3QN | `figures/b20_trajectory_sa-d3qn.pdf` |
| Wu A* + PSO | `figures/b20_trajectory_wua-astar-pluspso.pdf` |

## Metric definitions

- `T`: flight/task time to finish transmission, in seconds.
- `tau`: accumulated transmission delay, in seconds.
- `T+tau`: objective used in the comparison, in seconds.
- `max_contiguous_outage_s`: longest continuous outage duration `C_max`, not a
  cumulative sum.
- `cumulative_outage_s`: time integral of the instantaneous outage
  probability.
- `qos_feasible`: whether `C_max` satisfies the 5 s contiguous-outage budget.
- `mission_complete`: whether 8/8 inspection points and the full upload were
  completed. A mission may be complete while QoS-infeasible.

DRM-HO Low and all three SA-D3QN loads complete the mission but violate the
contiguous-outage QoS budget; their legends are marked `unfeasible`.

## Reproduction

The exporter is `export_b20_eight_algorithms.py` and the renderer is
`plot_b20_eight_algorithm_trajectories.py`. The exporter expects the
materialized Win1/Win2 bundle root in `B20_SOURCE_ROOT`; Mac run directories are
read from this repository. The exact source branches and commits are recorded in
`provenance.json` and per-record hashes in `metrics.json`.
