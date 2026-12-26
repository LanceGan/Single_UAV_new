# E3 A2G ablation: E2E-matched visible and v15 blind

This bundle corrects the earlier mismatched E3 assembly.

- `visible/{low,medium,high}` is an exact copy of the DRM-HO trajectory and metrics used by the current E2E table (`T=514.7/577.4/624.4 s`).  The only trajectory transformation is adding `positions_world` and `outage_s` aliases for the shared plotting code; the untouched source is retained as `source_trajectory_e2e.npz`.
- `blind/{low,medium,high}` is the exact v15 100-episode A2G-blind eval-best result.
- No training and no policy replay were performed.

The paper-facing rate column uses the existing E2E/v15 `mean_upload_rate_mb_s` field.  The arithmetic mean over all trajectory slots is also recorded as `mean_uplink_rate_all_samples_mb_s` in `summary.json`.
