"""Unit tests for the isolated ICC-style five-state reward environment."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from icc_reward_world import (
    ICC_ACCEPTANCE_RADIUS_M,
    ICC_DELTA_T_S,
    ICC_DISPLACEMENT_MAX_WORLD,
    ICC_HORIZON_STEPS,
    ICC_SPEED_MAX_MPS,
    ICC_STAY_PROGRESS_THRESHOLD_M,
    ICCRewardWorld,
    ICCRewardWorldConfig,
)
from run_icc_reward_curves import (
    DEFAULT_OUTPUT_ROOT,
    ICCAdaptiveExploration,
    ICCDiscreteActionCodec,
    ICCLegacyActor,
    _d3qn_env_action,
    _td3_action,
    build_parser,
)
from simulation_protocol_v15 import PROTOCOL_V15


class FixedA2GMaps:
    def __init__(self, rate_mb_s: float = 10.0):
        self.rate_mb_s = float(rate_mb_s)

    def a2g_nominal_rate_mb_s(self, xy_m):
        del xy_m
        return self.rate_mb_s

    def g2a_probability(self, xy_m):
        raise AssertionError("ICC reward world must not query the G2A map")


def _world(
    *,
    order=(1, 2, 3, 4, 5, 6, 7, 8),
    payloads=(100.0,) * 8,
    config=None,
    maps=None,
):
    return ICCRewardWorld(
        order,
        payloads,
        config=config,
        maps=maps or FixedA2GMaps(),
    )


def _heading_to(world, target):
    delta = np.asarray(target, dtype=float) - world.position
    return float(math.atan2(delta[1], delta[0]))


def test_reset_state_is_exact_five_dimensional_icc_layout():
    world = _world(
        payloads=PROTOCOL_V15.payloads("medium"),
    )
    state = world.state()
    target = np.asarray(PROTOCOL_V15.inspection_xy_m[0]) / 100.0
    assert state.shape == (5,)
    np.testing.assert_allclose(state[:2], np.asarray(PROTOCOL_V15.start_xy_m) / 100.0)
    np.testing.assert_allclose(state[2:4], target)
    assert state[4] == 0.0


def test_action_bounds_match_archived_icc_kinematics():
    config = ICCRewardWorldConfig()
    world = _world()
    lower, upper = world.action_bounds()
    np.testing.assert_allclose(lower, [-math.pi, 0.0])
    np.testing.assert_allclose(upper, [math.pi, 0.25])
    assert config.delta_t_s == pytest.approx(0.5)
    assert config.speed_max_mps == pytest.approx(50.0)
    assert config.horizon_steps == 2_000
    assert config.acceptance_radius_m == pytest.approx(50.0)
    assert config.stay_progress_threshold_m == pytest.approx(5.0)
    assert world.displacement_max_world == pytest.approx(0.25)
    assert ICC_DELTA_T_S == pytest.approx(0.5)
    assert ICC_SPEED_MAX_MPS == pytest.approx(50.0)
    assert ICC_HORIZON_STEPS == 2_000
    assert ICC_DISPLACEMENT_MAX_WORLD == pytest.approx(0.25)
    assert ICC_ACCEPTANCE_RADIUS_M == pytest.approx(50.0)
    assert ICC_STAY_PROGRESS_THRESHOLD_M == pytest.approx(5.0)


def test_forward_progress_reward_is_meter_scaled():
    world = _world()
    heading = _heading_to(world, world.target)
    _, reward, done, info = world.step([heading, 0.25])
    assert not done
    assert info["progress_reward"] == pytest.approx(25.0, abs=1e-9)
    assert info["stay_penalty"] == 0.0
    assert reward == pytest.approx(25.0, abs=1e-9)


def test_icc_stay_uses_radial_progress_not_actual_speed():
    world = _world()
    heading = _heading_to(world, world.target) + math.pi / 2.0
    _, reward, _, info = world.step([heading, 0.25])
    assert info["executed_speed_mps"] == pytest.approx(50.0)
    assert abs(info["signed_progress_m"]) < 5.0
    assert info["stay_penalty"] == pytest.approx(-20.0)
    assert reward == pytest.approx(info["progress_reward"] - 20.0)


def test_out_of_bounds_action_is_rejected_and_not_coordinate_clipped():
    world = _world()
    world.position[:] = [19.99, 10.0]
    before = world.position.copy()
    _, reward, _, info = world.step([0.0, 0.25])
    np.testing.assert_allclose(world.position, before)
    assert info["boundary_rejected"] is True
    assert info["boundary_penalty"] > 0.0
    assert info["stay_penalty"] == pytest.approx(-20.0)
    assert world.boundary_violations == 1
    assert reward < 0.0


def test_first_arrival_reward_and_payload_loading():
    world = _world(payloads=tuple(float(i + 1) for i in range(8)))
    world.position = world.target.copy()
    _, reward, _, info = world.step([0.0, 0.0])
    assert info["arrived"] is True
    assert info["arrival_reward"] == 1000.0
    assert info["arrival_penalty"] == 0.0
    assert world.visited_count == 1
    assert world.data_size == 1.0
    assert world.transmit is False
    assert world.target_node == 2
    assert info["stay_penalty"] == pytest.approx(-20.0)
    assert reward == pytest.approx(1000.0 - 20.0)


def test_upload_uses_rate_times_delta_and_can_be_penalized_on_arrival():
    maps = FixedA2GMaps(rate_mb_s=10.0)
    world = _world(payloads=(100.0,) * 8, maps=maps)
    world.position = world.target.copy()
    world.step([0.0, 0.0])
    assert world.data_size == pytest.approx(100.0)

    # Hover away from the next point long enough for one upload slot.
    _, _, _, upload_info = world.step([0.0, 0.0])
    assert upload_info["uploaded_mb"] == pytest.approx(5.0)
    assert world.data_size == pytest.approx(95.0)

    # Arrive at point 2 with 90 MB remaining after the second slot upload.
    world.position = world.target.copy()
    _, _, _, arrival_info = world.step([0.0, 0.0])
    assert arrival_info["arrived"] is True
    assert arrival_info["upload_complete"] is False
    assert arrival_info["arrival_reward"] == 0.0
    assert arrival_info["arrival_penalty"] == pytest.approx(-270.0)


def test_completion_and_timeout_are_mutually_exclusive():
    world = _world(payloads=(0.0,) * 8)
    for expected_node in world.order:
        assert world.target_node == expected_node
        world.position = world.target.copy()
        world.step([0.0, 0.0])
    assert world.target_node == "end"
    world.position = world.target.copy()
    _, _, done, info = world.step([0.0, 0.0])
    assert done is True
    assert info["terminal"] is True
    assert info["timeout_penalty"] == 0.0
    assert info["completion_reward"] == pytest.approx(
        2000.0 + (ICCRewardWorldConfig().horizon_steps - info["step"])
    )

    timeout_world = _world(
        payloads=(0.0,) * 8,
        config=ICCRewardWorldConfig(horizon_steps=2),
    )
    timeout_world.step([math.pi, 0.005])
    _, _, done, info = timeout_world.step([math.pi, 0.005])
    assert done is True
    assert info["terminal"] is False
    assert info["timeout_penalty"] == -1000.0
    assert info["completion_reward"] == 0.0


def test_nonterminal_arrival_on_final_slot_still_times_out():
    world = _world(
        payloads=(0.0,) * 8,
        config=ICCRewardWorldConfig(horizon_steps=1),
    )
    world.position = world.target.copy()
    _, _, done, info = world.step([0.0, 0.0])
    assert done is True
    assert info["arrived"] is True
    assert info["terminal"] is False
    assert info["arrival_reward"] == 1000.0
    assert info["timeout_penalty"] == -1000.0


def test_no_g2a_outage_reward_is_evaluated():
    maps = FixedA2GMaps()
    world = _world(maps=maps)
    _, reward, _, _ = world.step([_heading_to(world, world.target), 0.25])
    # Fake map raises if g2a_probability is queried.
    assert math.isfinite(reward)


def test_icc_runner_defaults_match_archived_training_protocol():
    args = build_parser().parse_args(["--algorithm", "ca_td3"])
    assert args.level == "medium"
    assert args.seed == 1
    assert args.gamma == pytest.approx(0.99)
    assert args.warmup_steps == 10_000
    assert args.train_frequency == 2
    assert args.td3_actor_parameterization == "icc_legacy"
    assert args.td3_exploration_strategy == "icc_adaptive"
    assert args.icc_exploration_start == pytest.approx(0.7)
    assert args.icc_displacement_noise_scale == pytest.approx(1.0)
    assert "icc-reward-curves" in str(DEFAULT_OUTPUT_ROOT)
    assert "v15" not in str(DEFAULT_OUTPUT_ROOT)


def test_icc_legacy_actor_allows_negative_raw_displacement_before_env_clip():
    max_action = torch.tensor([math.pi, 0.25])
    actor = ICCLegacyActor(5, 2, 8, max_action)
    with torch.no_grad():
        actor.l4.weight.zero_()
        actor.l4.bias.fill_(-10.0)
        raw = actor(torch.zeros((1, 5)))
    np.testing.assert_allclose(
        raw.detach().numpy()[0],
        [-math.pi, -0.25],
        atol=1e-6,
    )


def test_icc_d3qn_action_set_reaches_fifty_meters_per_second():
    codec = ICCDiscreteActionCodec()
    assert len(codec) == 33
    np.testing.assert_allclose(codec.decode(0), [0.0, 0.0])
    np.testing.assert_allclose(codec.decode(1), [12.5, 0.0])
    np.testing.assert_allclose(codec.decode(len(codec) - 1), [50.0, -math.pi / 4])
    env_action = _d3qn_env_action(codec, len(codec) - 1)
    assert env_action[1] == pytest.approx(0.25)


def test_icc_adaptive_exploration_scales_with_distance_and_decays():
    explorer = ICCAdaptiveExploration(
        initial_noise=0.7,
        min_noise=0.2,
    )
    assert explorer.noise_for_distance(0.0) == pytest.approx(0.7)
    assert explorer.noise_for_distance(5.0) == pytest.approx(1.05)
    assert explorer.noise_for_distance(100.0) == pytest.approx(2.1)
    explorer.update(0.0)
    assert explorer.current_noise == pytest.approx(0.7 * 0.9995)


def test_icc_displacement_exploration_scales_with_action_range():
    class FixedAgent:
        @staticmethod
        def select_action(state):
            del state
            return np.asarray([0.0, 0.01], dtype=float)

    kwargs = {
        "strategy": "icc_adaptive",
        "adaptive_noise": 0.001,
        "epsilon": 0.0,
        "heading_sigma": 0.0,
        "speed_sigma_mps": 0.0,
    }
    unscaled, _ = _td3_action(
        FixedAgent(),
        np.zeros(5),
        np.random.default_rng(7),
        displacement_noise_scale=1.0,
        **kwargs,
    )
    scaled, _ = _td3_action(
        FixedAgent(),
        np.zeros(5),
        np.random.default_rng(7),
        displacement_noise_scale=0.08,
        **kwargs,
    )
    assert scaled[0] == pytest.approx(unscaled[0])
    assert scaled[1] - 0.01 == pytest.approx(
        0.08 * (unscaled[1] - 0.01),
        rel=1e-5,
    )
