import math

import numpy as np
import pytest
import torch

from capud_ppo import (
    CAPUDAdaptationConfig,
    CAPUDPPOAgent,
    adaptive_exploration_profile,
    adaptive_policy_std_profile,
    apply_adaptive_exploration,
    communication_auxiliary_reward,
    compute_gae,
    sinr_zone,
)
from simulation_protocol import PROTOCOL


def test_sinr_zones_and_good_link_exploration_are_monotonic():
    config = CAPUDAdaptationConfig()

    assert sinr_zone(-1.0, config) == "poor"
    assert sinr_zone(5.0, config) == "fair"
    assert sinr_zone(12.0, config) == "good"

    poor = adaptive_exploration_profile(-1.0, config)
    fair = adaptive_exploration_profile(5.0, config)
    good = adaptive_exploration_profile(12.0, config)
    assert poor["gate_probability"] < fair["gate_probability"] < good["gate_probability"]
    assert poor["noise_scale"] < fair["noise_scale"] < good["noise_scale"]


def test_communication_zone_reward_prefers_good_link_and_progress():
    config = CAPUDAdaptationConfig()
    good = communication_auxiliary_reward(
        sinr_db=12.0,
        progress_m=2.0,
        outage_probability=0.0,
        config=config,
    )
    poor = communication_auxiliary_reward(
        sinr_db=-1.0,
        progress_m=2.0,
        outage_probability=0.0,
        config=config,
    )

    assert good["total"] > poor["total"]
    assert good["progress_reward"] > 0.0


def test_capud_auxiliary_reward_scale_applies_to_every_component():
    unscaled = communication_auxiliary_reward(
        sinr_db=12.0,
        progress_m=2.0,
        outage_probability=0.4,
        config=CAPUDAdaptationConfig(reward_scale=1.0),
    )
    scaled = communication_auxiliary_reward(
        sinr_db=12.0,
        progress_m=2.0,
        outage_probability=0.4,
        config=CAPUDAdaptationConfig(reward_scale=0.01),
    )

    for key in ("zone_reward", "progress_reward", "outage_penalty", "total"):
        assert scaled[key] == pytest.approx(unscaled[key] * 0.01)


def test_policy_std_profile_is_monotonic_and_strictly_positive():
    poor = adaptive_policy_std_profile(-1.0)["std_multiplier"]
    fair = adaptive_policy_std_profile(5.0)["std_multiplier"]
    good = adaptive_policy_std_profile(12.0)["std_multiplier"]

    assert 1.0 < poor < fair < good


def test_adaptive_perturbation_is_bounded_and_latent_action_is_recorded():
    latent = np.asarray([PROTOCOL.speed_max_mps + 5.0, 4.0 * math.pi])
    executed, metadata = apply_adaptive_exploration(
        latent,
        sinr_db=20.0,
        rng=np.random.default_rng(7),
        max_speed_mps=PROTOCOL.speed_max_mps,
        config=CAPUDAdaptationConfig(
            good_gate_probability=1.0,
            good_noise_scale=1.0,
        ),
    )

    assert 0.0 <= executed[0] <= PROTOCOL.speed_max_mps
    assert -math.pi <= executed[1] <= math.pi
    assert metadata["applied"] is True
    assert metadata["latent_action"][0] == PROTOCOL.speed_max_mps


def test_gae_matches_closed_form_single_step():
    returns, advantages = compute_gae(
        rewards=[1.0],
        values=[0.5],
        next_values=[0.0],
        dones=[1.0],
        gamma=0.999,
        gae_lambda=0.95,
    )

    assert advantages[0] == pytest.approx(0.5)
    assert returns[0] == pytest.approx(1.0)


def test_capud_agent_log_prob_and_checkpoint_roundtrip(tmp_path):
    upper = PROTOCOL.action_bounds()[1]
    agent = CAPUDPPOAgent(
        state_dim=8,
        max_action=upper,
        net_width=32,
        seed=3,
        device="cpu",
    )
    state = np.zeros(8, dtype=np.float32)
    latent, executed, log_prob, value, metadata = agent.sample_action(
        state,
        sinr_db=12.0,
        rng=np.random.default_rng(4),
    )
    evaluated, _ = agent.evaluate_actions(
        torch.as_tensor(state).unsqueeze(0),
        torch.as_tensor(latent, dtype=torch.float32).unsqueeze(0),
    )

    assert np.isfinite(log_prob)
    assert float(evaluated.item()) == pytest.approx(log_prob, abs=1e-5)
    assert np.isfinite(value)
    assert 0.0 <= executed[0] <= PROTOCOL.speed_max_mps
    assert metadata["latent_action"] == pytest.approx(latent.tolist())
    assert agent.adaptation_metadata()["method"].startswith("CAPUD-inspired")

    before = agent.deterministic_action(state)
    checkpoint = tmp_path / "capud_actor.pth"
    agent.save_actor(checkpoint)
    restored = CAPUDPPOAgent(
        state_dim=8,
        max_action=upper,
        net_width=32,
        seed=3,
        device="cpu",
    )
    restored.load_actor(checkpoint)
    np.testing.assert_allclose(restored.deterministic_action(state), before)


def test_policy_std_exploration_is_on_policy_and_log_prob_is_exact(tmp_path):
    upper = PROTOCOL.action_bounds()[1]
    config = CAPUDAdaptationConfig(
        exploration_mode="policy_std",
        policy_std_gain=2.0,
        reward_scale=0.01,
        progress_reward_weight=0.0,
        zone_rewards=(-2.0, 0.0, 2.0),
        outage_penalty_weight=5.0,
    )
    agent = CAPUDPPOAgent(
        state_dim=8,
        max_action=upper,
        net_width=32,
        seed=3,
        device="cpu",
        adaptation=config,
    )
    state = np.zeros(8, dtype=np.float32)
    state[2] = 0.5
    latent, executed, log_prob, _, metadata = agent.sample_action(
        state,
        sinr_db=12.0,
    )

    np.testing.assert_allclose(executed, latent)
    assert metadata["mode"] == "policy_std"
    assert metadata["policy_std_scale"] > 1.0
    assert metadata["applied"] is True
    evaluated, _ = agent.evaluate_actions(
        torch.as_tensor(state).unsqueeze(0),
        torch.as_tensor(latent, dtype=torch.float32).unsqueeze(0),
        policy_std_scales=np.asarray(
            [[metadata["policy_std_scale"]]],
            dtype=np.float32,
        ),
    )
    assert float(evaluated.item()) == pytest.approx(log_prob, abs=1e-5)


def test_capud_agent_supports_bounded_target_bearing_residual_heading():
    upper = PROTOCOL.action_bounds()[1]
    agent = CAPUDPPOAgent(
        state_dim=8,
        max_action=upper,
        net_width=32,
        seed=3,
        device="cpu",
        heading_representation="target_bearing_residual",
        heading_residual_limit_rad=math.radians(20.0),
    )
    state = np.zeros(8, dtype=np.float32)
    state[2] = 0.5
    latent, executed, log_prob, value, metadata = agent.sample_action(
        state,
        sinr_db=12.0,
        rng=np.random.default_rng(4),
    )
    evaluated, _ = agent.evaluate_actions(
        torch.as_tensor(state).unsqueeze(0),
        torch.as_tensor(latent, dtype=torch.float32).unsqueeze(0),
    )

    assert float(evaluated.item()) == pytest.approx(log_prob, abs=1e-5)
    assert np.isfinite(value)
    assert 0.0 <= executed[0] <= PROTOCOL.speed_max_mps
    assert -math.pi <= executed[1] <= math.pi
    assert metadata["latent_action"] == pytest.approx(latent.tolist())


def test_capud_navigation_speed_floor_applies_only_outside_goal_radius():
    upper = PROTOCOL.action_bounds()[1]
    agent = CAPUDPPOAgent(
        state_dim=8,
        max_action=upper,
        net_width=16,
        seed=3,
        device="cpu",
        heading_representation="target_bearing_residual",
        heading_residual_limit_rad=math.radians(30.0),
        navigation_speed_floor_mps=5.0,
        navigation_goal_radius_m=10.0,
    )
    far_state = torch.zeros(1, 8)
    far_state[0, 2] = 0.2
    near_state = torch.zeros(1, 8)
    near_state[0, 2] = 0.004
    raw = torch.tensor([[-20.0, 0.0]])

    far_action = agent.policy._bounded_action(raw, far_state)[0].numpy()
    near_action = agent.policy._bounded_action(raw, near_state)[0].numpy()

    assert far_action[0] >= 5.0
    assert near_action[0] < 5.0
