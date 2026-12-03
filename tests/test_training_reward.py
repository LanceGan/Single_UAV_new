from types import SimpleNamespace

import pytest

from training_reward import (
    TrainingRewardConfig,
    apply_training_reward_shaping,
    reward_config_from_args,
)


class _RewardWorld:
    delta_T = 0.1
    current_g2a_outage_probability = 0.4
    data_rate = 5.0
    data_size = 10.0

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
    assert config.outage_risk_weight == 20.0
    assert config.upload_delay_weight == 10.0
    assert config.upload_rate_weight == 5.0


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
