# Lookahead Ablation Reward Convergence Results

This result bundle compares DRM-HO Lookahead-On and Lookahead-Off under the
same complete `v15-icc-positive-progress-kinematics-v1` protocol.

## Data provenance

- Lookahead-On: Mac run with `J=8`, `L=5`, seed 1, 3000 episodes;
- Lookahead-Off: win2 run with lookahead disabled, seed 1, 3000 episodes;
- both runs use `delta_t=0.5 s`, `horizon_steps=2000`, acceptance radius 20 m,
  segment arrival, and identical reward/kinematics settings;
- all paired configurations were checked programmatically and match outside
  the lookahead switch, state-schema description, and local output/map paths.

The formal phase-one Lookahead-On record on `feat/win1` does not include a
`training_history.npz`, so it cannot provide a 3000-episode training-reward
curve. The plots therefore use the complete paired ICC-style ablation pair
above rather than the partial phase-one records.

## Curve definition

- raw value: measured training `episode_rewards`;
- plotted curve: 20-episode moving average with `min_periods=1`, so episode 1 is
  preserved;
- raw per-episode rewards are retained in the source data but are not plotted;
- no nonlinear reward compression is applied.
- Low, Medium, and High are exported as three separate single-panel figures.

Axis limits are kept close to the observed moving-average range: Low uses
`-400` to `50`, while Medium and High use `-350` to `50`, with 50-unit tick
steps.

## Summary statistics

| Level | Mode | Overall mean | Last-100 mean | Final 20-episode MA |
|---|---|---:|---:|---:|
| Low | On | -83.82 | -101.52 | -84.59 |
| Low | Off | -78.74 | -64.85 | -65.37 |
| Medium | On | -120.74 | -93.35 | -91.92 |
| Medium | Off | -89.86 | -91.72 | -111.42 |
| High | On | -125.34 | -86.17 | -82.81 |
| High | Off | -105.28 | -93.82 | -98.59 |

Low and Medium show faster overall reward improvement for Lookahead-Off.
At the end of training, Lookahead-Off has the higher Low reward, while
Lookahead-On has the higher final Medium reward. On High, Lookahead-On reaches
a higher and steadier final reward; Lookahead-Off improves faster in the early
middle stage but declines late in training.

## Result files

- `journal_results/lookahead-ablation-reward-curves-v1/figures/e1_lookahead_reward_low.{pdf,svg,png,tiff}`
- `journal_results/lookahead-ablation-reward-curves-v1/figures/e1_lookahead_reward_medium.{pdf,svg,png,tiff}`
- `journal_results/lookahead-ablation-reward-curves-v1/figures/e1_lookahead_reward_high.{pdf,svg,png,tiff}`
- `journal_results/lookahead-ablation-reward-curves-v1/source_data/e1_lookahead_reward_points.csv`
- `journal_results/lookahead-ablation-reward-curves-v1/source_data/e1_lookahead_reward_points.npz`
- `journal_results/lookahead-ablation-reward-curves-v1/source_data/e1_lookahead_reward_summary.json`

The generating script and tests remain on `codex/reward-curve-icc-v1` at
commit `84dea65`.
