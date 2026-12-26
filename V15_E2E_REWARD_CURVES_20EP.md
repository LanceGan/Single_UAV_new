# V15 End-to-End Reward Curves (20-Episode Moving Average)

The three reward figures use the original 3000-episode V15 training arrays in:

`journal_results/v15-icc-formal-3000-v2/e2e_reward_curves_v1/source_data/raw_export/`

## Processing order

1. Compute a 20-episode rolling mean on the original episode reward, with
   `min_periods=1`; episode 1 is therefore visible.
2. Apply the monotone display compression used by the supplied plotting code:

   `r < -400: -400 - 70 * ln(1 + (-400 - r) / 70)`;

   otherwise display `r` directly.
3. Plot only the compressed 20-episode means; raw episode rewards are retained
   in the source files but are not displayed.

The vertical axis uses the tight moving-average range `-950` to `50`, with
100-unit tick steps.

The resulting compressed wide CSV matches the supplied
`all_algorithms_compressed_rewards_wide.csv`; the maximum absolute numeric
difference is `2.27e-13`. No additional EEGA-TD3 point-level edit was detected
relative to the exported V15 raw arrays.

## Paper legend mapping

- `DRM-HO` -> `DRM-HO`
- `EEGA-TD3` -> `Algorithm in [33]`
- `CAPUD-PPO` -> `Algorithm in [34]`
- `SA-D3QN` -> `Algorithm in [35]`

## Outputs

Figures:

- `journal_results/v15-e2e-reward-curves-20ep-v1/figures/v15_reward_vs_episode_low.{pdf,svg,png,tiff}`
- `journal_results/v15-e2e-reward-curves-20ep-v1/figures/v15_reward_vs_episode_medium.{pdf,svg,png,tiff}`
- `journal_results/v15-e2e-reward-curves-20ep-v1/figures/v15_reward_vs_episode_high.{pdf,svg,png,tiff}`

Source data:

- `journal_results/v15-e2e-reward-curves-20ep-v1/source_data/all_algorithms_compressed_rewards_wide.csv`
- `journal_results/v15-e2e-reward-curves-20ep-v1/source_data/all_algorithms_compressed_ma20_wide.csv`
- `journal_results/v15-e2e-reward-curves-20ep-v1/source_data/v15_e2e_reward_curves_source.npz`

The generating script, raw-export script, and tests remain on
`codex/reward-curve-icc-v1`; this formal-results branch keeps the frozen raw
arrays, generated source data, final figures, and QA records.

All plotted curves remain vector strokes. The generating code is at commit
`84dea65`.

These figures use the Mac V15-ICC DRM-HO Lookahead-On run. The separately
completed win2 DRM-HO Lookahead-Off results are archived under
`sync_bundles/v15-icc-formal-3000-v2-win2/drm_ho/` and are not substituted
into these figures.
