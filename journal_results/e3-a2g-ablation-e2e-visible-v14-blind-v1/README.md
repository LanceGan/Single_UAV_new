# E3 A2G ablation: E2E-matched visible and original v14 blind

This bundle uses the current mixed v15 E2E visible arm and the original v14 A2G-blind eval-best result.

- `visible/{low,medium,high}` is an exact copy of the DRM-HO trajectory and metrics used by the latest mixed v15 E2E data: Low and Medium use Lookahead-On, while High uses Lookahead-Off (`T=542.3/653.6/624.4 s`).  The untouched source trajectory is retained as `source_trajectory_e2e.npz`.
- `blind/{low,medium,high}` is the exact original v14 100-episode A2G-blind eval-best result.
- This assembly performs no training and no additional policy replay.

The data table uses the mixed E2E visible arm above.  The A2G trajectory figures follow the E2E trajectory-plot convention and use Lookahead-On eval_best at all three visible levels.

The paper-facing rate column uses the existing source metrics `mean_upload_rate_mb_s` field.  The arithmetic mean over all trajectory slots is also recorded as `mean_uplink_rate_all_samples_mb_s` in `summary.json`.
