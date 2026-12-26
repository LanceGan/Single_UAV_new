from types import SimpleNamespace

import pytest

from World import World
from training_reward import (
    ICC_STABILIZED_CONTIGUOUS_OUTAGE_PENALTY_CAP,
    ICC_STABILIZED_REWARD_PROFILE,
    TrainingRewardConfig,
    apply_world_reward_profile,
    apply_training_reward_shaping,
    reward_config_from_args,
)


class _RewardWorld:
    delta_T = 0.1
    current_g2a_outage_probability = 0.4
    current_contiguous_outage_s = 2.5
    current_a2g_snr = 20.0
    BandWidth = 10.0
    outage_max_s = 5.0
    state_outage_max_s = 5.0
    outage_probability_threshold = 0.5
    data_rate = 5.0
    data_size = 10.0
    target_dis = 1.0
    distance = 0.1
    last_executed_speed_mps = 10.0

    def __init__(self, *, blind: bool, pending: bool):
        self.a2g_blind = blind
        self.transmit = not pending
        self.terms = {}

    def add_scaled_term(self, name, value):
        scaled = float(value) * 0.01
        self.terms[name] = scaled
        return scaled


def test_reward_config_defaults_are_consistent_across_trainers():
    config = reward_config_from_args(SimpleNamespace())
    assert config == TrainingRewardConfig()
    assert config.progress_weight == 4.0
    assert config.progress_speed_weight == 0.0
    assert config.outage_risk_weight == 20.0
    assert config.contiguous_outage_weight == 0.0
    assert config.contiguous_outage_penalty_cap is None
    assert config.a2g_potential_weight == 0.0
    assert config.a2g_upload_margin_weight == 0.0
    assert config.a2g_upload_safety_margin_s == 2.0
    assert config.upload_delay_weight == 10.0
    assert config.upload_rate_weight == 5.0


def test_icc_stabilized_reward_profile_caps_outage_and_amplifies_outcomes():
    config = reward_config_from_args(
        SimpleNamespace(reward_profile=ICC_STABILIZED_REWARD_PROFILE)
    )
    assert config.contiguous_outage_penalty_cap == (
        ICC_STABILIZED_CONTIGUOUS_OUTAGE_PENALTY_CAP
    )

    world = SimpleNamespace(
        ARRIVAL_REWARD=50.0,
        COMPLETION_REWARD=200.0,
        INFEASIBLE_PENALTY=1000.0,
        QOS_VIOLATION_PENALTY=1000.0,
        FEASIBLE_COMPLETION_REWARD=2000.0,
        INFEASIBLE_COMPLETION_PENALTY=2000.0,
    )
    parameters = apply_world_reward_profile(
        world,
        ICC_STABILIZED_REWARD_PROFILE,
    )

    scale = World.REWARD_SCALE
    assert parameters["arrival_reward"] * scale == pytest.approx(20.0)
    assert -parameters["infeasible_penalty"] * scale == pytest.approx(-2000.0)
    assert -parameters["qos_violation_penalty"] * scale == pytest.approx(
        -1000.0
    )
    assert parameters["feasible_completion_reward"] * scale == pytest.approx(
        2000.0
    )
    assert -parameters["infeasible_completion_penalty"] * scale == (
        pytest.approx(-2000.0)
    )


def test_a2g_blind_reward_has_no_rate_bonus():
    world = _RewardWorld(blind=True, pending=True)
    total = apply_training_reward_shaping(
        world,
        TrainingRewardConfig(),
    )
    assert world.terms["map_outage_risk"] < 0.0
    assert world.terms["upload_delay"] < 0.0
    assert "map_upload_rate" not in world.terms
    assert total == pytest.approx(sum(world.terms.values()))


def test_a2g_visible_pending_upload_gets_normalized_rate_bonus():
    world = _RewardWorld(blind=False, pending=True)
    total = apply_training_reward_shaping(
        world,
        TrainingRewardConfig(),
    )
    assert world.terms["map_upload_rate"] == pytest.approx(0.0025)
    assert total == pytest.approx(sum(world.terms.values()))


def test_quadratic_contiguous_outage_barrier_uses_running_counter():
    world = _RewardWorld(blind=False, pending=False)
    world.current_g2a_outage_probability = 0.8

    total = apply_training_reward_shaping(
        world,
        TrainingRewardConfig(contiguous_outage_weight=100.0),
    )

    # 100 * (2.5 / 5)^2 * 0.1 = 2.5 seconds, scaled by reward_scale=0.01.
    assert world.terms["contiguous_outage_risk"] == pytest.approx(-0.025)
    assert total == pytest.approx(sum(world.terms.values()))


def test_contiguous_outage_barrier_is_zero_after_recovery():
    world = _RewardWorld(blind=False, pending=False)
    world.current_g2a_outage_probability = 0.4

    apply_training_reward_shaping(
        world,
        TrainingRewardConfig(contiguous_outage_weight=100.0),
    )

    assert "contiguous_outage_risk" not in world.terms


def test_contiguous_outage_penalty_cap_bounds_runtime_usage():
    world = _RewardWorld(blind=False, pending=False)
    world.current_g2a_outage_probability = 0.8
    world.current_contiguous_outage_s = 20.0

    apply_training_reward_shaping(
        world,
        TrainingRewardConfig(
            contiguous_outage_weight=100.0,
            contiguous_outage_penalty_cap=1.5,
        ),
    )

    # 100 * 1.5^2 * 0.1 * 0.01 = 0.225.
    assert world.terms["contiguous_outage_risk"] == pytest.approx(-0.225)


def test_a2g_potential_rewards_moving_toward_higher_mean_rate():
    world = _RewardWorld(blind=False, pending=True)
    world.current_a2g_snr = 23.0

    apply_training_reward_shaping(
        world,
        TrainingRewardConfig(a2g_potential_weight=10.0),
        previous_a2g_snr_db=20.0,
    )

    assert world.terms["a2g_potential"] > 0.0


def test_a2g_potential_is_zero_without_previous_state_or_pending_upload():
    world = _RewardWorld(blind=False, pending=True)
    apply_training_reward_shaping(
        world,
        TrainingRewardConfig(a2g_potential_weight=10.0),
    )
    assert "a2g_potential" not in world.terms

    completed = _RewardWorld(blind=False, pending=False)
    apply_training_reward_shaping(
        completed,
        TrainingRewardConfig(a2g_potential_weight=10.0),
        previous_a2g_snr_db=20.0,
    )
    assert "a2g_potential" not in completed.terms


def test_a2g_upload_margin_penalizes_insufficient_transfer_time():
    world = _RewardWorld(blind=False, pending=True)
    world.data_size = 100.0

    total = apply_training_reward_shaping(
        world,
        TrainingRewardConfig(a2g_upload_margin_weight=100.0),
    )

    assert world.last_upload_margin_s < 0.0
    assert world.terms["a2g_upload_margin"] < 0.0
    assert total == pytest.approx(sum(world.terms.values()))


def test_a2g_upload_margin_is_disabled_for_blind_or_completed_uploads():
    blind = _RewardWorld(blind=True, pending=True)
    blind.data_size = 100.0
    apply_training_reward_shaping(
        blind,
        TrainingRewardConfig(a2g_upload_margin_weight=100.0),
    )
    assert "a2g_upload_margin" not in blind.terms

    completed = _RewardWorld(blind=False, pending=False)
    apply_training_reward_shaping(
        completed,
        TrainingRewardConfig(a2g_upload_margin_weight=100.0),
    )
    assert "a2g_upload_margin" not in completed.terms
