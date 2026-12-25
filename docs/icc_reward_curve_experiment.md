# Isolated ICC-style reward-curve experiment

This experiment lives on branch `codex/reward-curve-icc-v1`, created from
`9dfc399` (`codex/v15-a2g-blind-ablation`).  It does not import or modify the
v15 training world, reward shaping, model-selection code, or formal result
directories.

## Protocol

- State: `[x_uav, y_uav, x_target, y_target, pending_data_mb]` (ICC 5D layout,
  current 0--20 world coordinates, payload in MB).
- Action: `[absolute_heading, displacement]`, with
  `heading in [-pi, pi]` and
  `displacement in [0, vmax * dt / 100] = [0, 0.25]`.
- Archived ICC kinematics: `dt = 0.5 s`, `vmax = 50 m/s`,
  `horizon = 2000`, `seed = 1`, current Medium payloads and fixed traversal
  orders.  The current-paper acceptance radius of `10 m` is replaced by the
  archived ICC value of `50 m`.
- Progress reward: `100 * max(0, distance_before - distance_after)`.
- Stay penalty: `-10` when the absolute radial progress
  `abs(distance_before - distance_after)` is below `5 m`; it is doubled while
  `transmit=True`.  This is the archived ICC criterion and is not an
  executed-speed threshold.
- Boundary rule: reject the complete out-of-bounds action and apply
  `100 * (exceed_x^2 + exceed_y^2)`.
- Arrival: `+1000` when upload is complete, otherwise `-3 * remaining_mb`.
- Mission completion: `+2000 + (horizon - step)`; timeout: `-1000`.
- G2A outage/QoS rewards are disabled.  A2G uses the deterministic current-map
  nominal rate and consumes `rate * dt` each step.

The CA-TD3/TD3 branch also restores the archived ICC actor
`tanh(l4(...)) * max_action` (negative raw displacement is clipped only after
training noise) and its distance-aware adaptive exploration.  Training starts
after the archived ICC replay threshold of `10000` transitions and updates
every `2` environment steps.  The maximum single-step displacement is again
the archived ICC value `0.25` world units, so the same exploration scalar is
added to the heading and displacement dimensions.

## Commands

```bash
python3 run_icc_reward_curves.py \
  --algorithm ca_td3 --level medium --episodes 30 --seed 1 \
  --output_root journal_results/icc-reward-curves-short-30ep-icc-kinematics-v4

python3 plot_icc_reward_curves.py \
  --output_root journal_results/icc-reward-curves-short-30ep-icc-kinematics-v4 \
  --level medium --window 10
```

The four algorithm values are `ca_td3`, `td3`, `d3qn`, and `ppo`.
The discrete D3QN action set keeps 33 actions: hover plus eight absolute
headings at `{12.5, 25, 37.5, 50} m/s`, scaling the previous five speed
levels to the restored `50 m/s` maximum.

## Output isolation

All generated configuration, checkpoints, TensorBoard logs, histories, and
figures stay below the explicit `--output_root`.  The short-run root is
`journal_results/icc-reward-curves-short-30ep-icc-kinematics-v4`; no file under
`journal_results/e5-official-v15-*` is read or written by this runner.

Unit coverage is in `tests/test_icc_reward_world.py`.
