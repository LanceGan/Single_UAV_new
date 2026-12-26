# V15 algorithms with ICC kinematics and positive-progress reward

This experiment runs on the isolated branch `codex/reward-curve-icc-v1`.
It does not modify the frozen v15 branch, formal v15 configurations, models,
or result directories.

## Scope

The four formal V15 learning algorithms are restored without MapGuide
demonstrations, guided episodes, behavior cloning, or pretraining:

- DRM-HO: 12D `paper_lookahead` state with lookahead queries disabled as in
  the formal E5 result.  Its A2G-aware state is retained, but all A2G-specific
  reward and penalty terms are disabled so its effective reward matches the
  three baselines.
- EEGA-TD3: 7D A2G-blind state and G2A-only shared rewards.
- SA-D3QN: 7D A2G-blind state, 33 discrete actions, G2A-only shared rewards.
- CAPUD-PPO: 7D A2G-blind residual-heading PPO, CAPUD-specific reward branches
  disabled, G2A-only shared rewards.

The fixed formal Medium orders are unchanged:

| Algorithm | Order |
|---|---|
| DRM-HO | `[1,8,6,5,4,7,2,3]` |
| EEGA-TD3 | `[4,3,7,2,5,1,6,8]` |
| SA-D3QN | `[1,8,6,5,2,7,3,4]` |
| CAPUD-PPO | `[1,2,7,3,4,5,6,8]` |

## Changes relative to frozen V15

- Time slot: `delta_t_s = 0.5 s`
- Maximum steps: `2000`
- Mission time limit: `1000 s` (unchanged)
- Maximum speed: `20 m/s`
- Maximum single-step displacement: `10 m`
- Acceptance radius: `20 m`
- Arrival predicate: `segment`
- Protocol version: `v15-icc-positive-progress-kinematics-v1`

Only the existing V15 `progress` term is replaced:

```python
# before
progress = PROGRESS_WEIGHT * dis_forward / speed
# this experiment
progress = max(0.0, float(dis_forward))  # dis_forward is in metres
```

The term remains inside V15's existing `REWARD_SCALE = 0.01`, so a full-speed
10 m step contributes `+0.1`. Under the original `current` profile, all four
algorithms use the same effective reward: time, delay, G2A outage, upload
waiting, boundary, arrival, completion, feasibility, and timeout terms.
DRM-HO's A2G potential, upload-margin, upload-rate, and A2G-aware upload-leg
reward/penalty branches are all disabled. No second progress term is added.

## Targeted reward stabilization for EEGA-TD3 and SA-D3QN

The original 3000-episode reward curves exposed two learner-specific failure
modes under the shared ICC reward:

- EEGA-TD3 records episodes near `-1e5` because the unscaled continuous-outage
  quadratic is unbounded;
- SA-D3QN reaches complete missions, but its dense outage penalties overwhelm
  the small sparse outcome terms, so the episode return drifts downward as
  exploration annealing exposes longer trajectories.

For the rerun of these two algorithms only, the launcher selects
`--reward_profile icc_stabilized`. It changes the reward function as follows:

- caps the normalized continuous-outage penalty at one outage budget
  (`contiguous_outage_penalty_cap = 1.0`);
- multiplies each inspection-arrival reward by 40, so the effective reward is
  `+20` per completed point;
- sets the effective QoS-feasible completion reward to `+2000`;
- sets the effective timeout/incomplete-upload/infeasible-completion penalty to
  `-2000`;
- keeps the first QoS-violation penalty separate at an effective `-1000`.

The effective values already include `REWARD_SCALE = 0.01`. Dense positive
progress, time, delay, G2A outage-risk, upload-delay, boundary, and exploration
settings are otherwise unchanged. DRM-HO and CAPUD-PPO commands remain on the
original `current` reward profile, so their existing runs do not need to be
repeated.

Because this is a targeted stabilization, the EEGA-TD3 and SA-D3QN returns are
not on the same absolute reward scale as the unchanged DRM-HO and CAPUD-PPO
runs. They may be used to inspect convergence shape, but must not be presented
as a common-reward numeric comparison unless all four algorithms are retrained
under the stabilized profile.

The three-level rerun uses a fresh output root:

```bash
python3 run_v15_icc_reward_curves.py \
  --algorithm stabilized_baselines \
  --level low \
  --episodes 3000 \
  --eval_interval 25 \
  --seed 1 \
  --device cpu \
  --output_root journal_results/v15-icc-formal-3000-v3-stabilized
```

Repeat the same command with `--level medium` and `--level high`. Each command
launches only EEGA-TD3 and SA-D3QN. It leaves the existing DRM-HO and CAPUD-PPO
artifacts untouched.

### SA-D3QN numerical warning

The original SA-D3QN Low run also shows a growing reported D3QN loss (median
around `5.9e10` in the final quarter), while its raw episode rewards remain
bounded. This reward-only stabilization removes the largest reward spikes and
restores the sparse success/failure signal, but does not change D3QN's
`gamma=0.999`, `n_step=10`, learning rate, or optimisation code. If the rerun
still shows K-step loss divergence, the next isolated diagnostic should change
one of these non-reward factors (for example `gamma=0.99`, `n_step=1`, or a
late learning-rate decay) rather than altering the reward definition again.

## Exploration

- DRM-HO and EEGA-TD3 use `icc_adaptive`: base noise starts at `0.7`, minimum
  is `0.2`, per-episode decay is `0.9995`, and the target-distance multiplier
  is `min(3, 1 + 0.1d)`. Noise is sampled in final `[speed_mps, heading_rad]`
  coordinates with normalized scale `[noise * vmax, noise]`.
- SA-D3QN uses episode-level epsilon greedy: `1.0 -> 0.15` over 65% of
  episodes.
- CAPUD-PPO uses policy-standard-deviation exploration (`policy_std`) with
  initial log standard deviations `speed=-1.2`, `heading=0.15`.

## Reproduction

```bash
python3 run_v15_icc_reward_curves.py \
  --algorithm all --level medium --episodes 30 --seed 1 \
  --output_root journal_results/v15-icc-progress-short30-unified-reward-v2

python3 plot_v15_icc_reward_curves.py \
  --output_root journal_results/v15-icc-progress-short30-unified-reward-v2 \
  --level medium
```

The launcher sets `SIMULATION_PROTOCOL_VERSION=v16` only in its child
processes. Unit and regression coverage is in
`tests/test_v15_icc_hybrid.py` and the existing v15 test suite.

For the win2 allocation, use `--algorithm baselines` once per data level to
launch EEGA-TD3, SA-D3QN, and CAPUD-PPO together. Logs include the data level,
so the three level invocations can share one output root without overwriting
one another.

For the Mac E1 allocation, run `--algorithm drm_ho` for lookahead-off and
`--algorithm drm_ho_lookahead_on` for lookahead-on at each data level. The
only algorithmic difference between these two launcher modes is the
`--disable_lookahead` versus `--lookahead_enabled` switch.

Formal runs use `--eval_interval 25` so deterministic evaluation and
`eval_best` selection follow the frozen v15 cadence.

## Short-run result summary

The isolated 30-episode Medium check wrote:

- `journal_results/v15-icc-progress-short30-unified-reward-v2/drm_ho`
- `journal_results/v15-icc-progress-short30-unified-reward-v2/eega_td3`
- `journal_results/v15-icc-progress-short30-unified-reward-v2/sa_d3qn`
- `journal_results/v15-icc-progress-short30-unified-reward-v2/capud_ppo`
- reward figures and manifests under `figures/`

All four runs recorded `episode_guided=False` for every episode. The short
run is a pipeline and reward-trend check only; 30 episodes are not enough for
final convergence or formal performance claims.
