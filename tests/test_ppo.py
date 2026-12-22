import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from PPO import PPOAgent, generalized_advantage_estimate
from Train_PPO import collect_mapguide_demonstrations, create_parser
from simulation_protocol import PROTOCOL


def _agent():
    return PPOAgent(
        state_dim=8,
        action_dim=2,
        max_action=np.array([math.pi, 0.25], dtype=np.float32),
        net_width=32,
        actor_lr=3e-4,
        critic_lr=1e-3,
        seed=3,
        device="cpu",
    )


def test_ppo_actions_are_bounded_and_log_probs_are_finite():
    agent = _agent()
    state = np.zeros(8, dtype=np.float32)
    deterministic = agent.deterministic_action(state)
    sampled, log_prob, value = agent.sample_action(state)

    for action in (deterministic, sampled):
        assert -math.pi <= action[0] <= math.pi
        assert 0.0 <= action[1] <= 0.25
    assert np.isfinite(log_prob)
    assert np.isfinite(value)


def test_ppo_bounded_log_prob_matches_tanh_squashed_distribution():
    agent = PPOAgent(
        state_dim=8,
        action_dim=2,
        max_action=np.array([20.0, math.pi], dtype=np.float32),
        net_width=32,
        seed=5,
        device="cpu",
        action_order="final",
    )
    states = torch.zeros((1, 8), dtype=torch.float32)
    with torch.no_grad():
        _, distribution = agent._distribution(states)
        raw = distribution.sample()
        bounded = agent._bounded_action(raw)
        actual, _ = agent.evaluate_actions(states, bounded)
        tanh_raw = torch.tanh(raw)
        scale = torch.tensor([10.0, math.pi], dtype=torch.float32)
        expected = (
            distribution.log_prob(raw)
            - torch.log(torch.clamp(1.0 - tanh_raw.pow(2), min=1e-6))
            - torch.log(scale)
        ).sum(dim=-1)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_ppo_final_exploration_scale_does_not_collapse_speed_noise():
    agent = PPOAgent(
        state_dim=8,
        action_dim=2,
        max_action=np.array([20.0, math.pi], dtype=np.float32),
        net_width=32,
        seed=5,
        device="cpu",
        action_order="final",
    )
    with torch.no_grad():
        _, distribution = agent._distribution(torch.zeros((1, 8)))

    assert distribution.stddev[0, 0].item() > 0.1
    assert distribution.stddev[0, 1].item() < 0.1


def test_ppo_configurable_initial_and_floor_log_std():
    agent = PPOAgent(
        state_dim=8,
        action_dim=2,
        max_action=np.array([20.0, math.pi], dtype=np.float32),
        net_width=32,
        seed=5,
        device="cpu",
        action_order="final",
        initial_log_std=(-1.2, 0.15),
        log_std_min=(-1.5, -0.4),
    )
    assert agent.log_std.detach().numpy() == pytest.approx([-1.2, 0.15])

    with torch.no_grad():
        agent.log_std[0] = -4.0
        agent.log_std[1] = -4.0
        _, distribution = agent._distribution(torch.zeros((1, 8)))

    assert torch.exp(torch.tensor(-1.5)).item() == pytest.approx(
        distribution.stddev[0, 0].item()
    )
    assert torch.exp(torch.tensor(-0.4)).item() * 0.1 == pytest.approx(
        distribution.stddev[0, 1].item()
    )


def test_ppo_target_bearing_residual_action_and_log_prob_are_consistent():
    agent = PPOAgent(
        state_dim=8,
        action_dim=2,
        max_action=np.array([20.0, math.pi], dtype=np.float32),
        net_width=32,
        seed=5,
        device="cpu",
        action_order="final",
        heading_representation="target_bearing_residual",
        heading_residual_limit_rad=math.radians(45.0),
    )
    states = torch.zeros((1, 8), dtype=torch.float32)
    states[:, 2] = 0.2
    states[:, 3] = -0.4
    with torch.no_grad():
        _, distribution = agent._distribution(states)
        raw = distribution.sample()
        bounded = agent._bounded_action(raw, states)
        actual, _ = agent.evaluate_actions(states, bounded)
        scale = torch.tensor(
            [10.0, math.radians(45.0)],
            dtype=torch.float32,
        )
        tanh_raw = torch.tanh(raw)
        expected = (
            distribution.log_prob(raw)
            - torch.log(torch.clamp(1.0 - tanh_raw.pow(2), min=1e-6))
            - torch.log(scale)
        ).sum(dim=-1)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    target_bearing = torch.atan2(states[:, 3], states[:, 2])
    deviation = torch.abs(
        torch.atan2(
            torch.sin(bounded[:, 1] - target_bearing),
            torch.cos(bounded[:, 1] - target_bearing),
        )
    )
    assert torch.all(deviation <= math.radians(45.0) + 1e-6)


def test_ppo_navigation_anchor_contributes_to_update():
    agent = PPOAgent(
        state_dim=8,
        action_dim=2,
        max_action=np.array([20.0, math.pi], dtype=np.float32),
        net_width=32,
        seed=5,
        device="cpu",
        action_order="final",
        heading_representation="target_bearing_residual",
        heading_residual_limit_rad=math.radians(45.0),
    )
    rng = np.random.default_rng(4)
    states = rng.normal(size=(16, 8)).astype(np.float32)
    actions = np.zeros((16, 2), dtype=np.float32)
    actions[:, 0] = 20.0
    actions[:, 1] = np.arctan2(states[:, 3], states[:, 2])
    anchor_states = states.copy()
    anchor_actions = actions.copy()
    agent.set_navigation_anchor(anchor_states, anchor_actions, 1.0)

    metrics = agent.update(
        states=states,
        actions=actions,
        old_log_probs=np.zeros(16, dtype=np.float32),
        returns=np.zeros(16, dtype=np.float32),
        advantages=np.ones(16, dtype=np.float32),
        epochs=1,
        batch_size=8,
    )

    assert np.isfinite(metrics["navigation_anchor_loss"])


def test_ppo_demonstrations_call_mapguide_without_exploration_noise():
    class World:
        protocol_mode = "legacy"
        dist_max = 0.25

        def reset(self):
            return np.zeros(7, dtype=np.float32), 0

        def absolute_to_action(self, action):
            return np.asarray(action, dtype=float)

        def step_inside(self, action, state, step):
            return state, 0.0, True, step + 1, False

    class Guide:
        def __init__(self, world, use_a2g=True):
            self.world = world
            self.use_a2g = use_a2g

        def action(self):
            return np.array([0.2, 0.1])

    args = SimpleNamespace(
        demo_capacity=8,
        a2g_blind=False,
        protocol_mode="legacy",
        episodes=1,
    )
    states, actions = collect_mapguide_demonstrations(
        args, World(), episodes=1, guide_factory=Guide
    )

    assert states.shape == (1, 7)
    np.testing.assert_allclose(actions[0], [0.2, 0.1])


def test_ppo_update_changes_actor_and_returns_finite_losses():
    agent = _agent()
    rng = np.random.default_rng(1)
    states = rng.random((32, 8)).astype(np.float32)
    actions = np.column_stack((
        rng.uniform(-math.pi, math.pi, 32),
        rng.uniform(0.0, 0.25, 32),
    )).astype(np.float32)
    old_log_probs = rng.normal(size=32).astype(np.float32)
    returns = rng.normal(size=32).astype(np.float32)
    advantages = rng.normal(size=32).astype(np.float32)
    before = [parameter.detach().clone() for parameter in agent.actor.parameters()]

    metrics = agent.update(
        states=states,
        actions=actions,
        old_log_probs=old_log_probs,
        returns=returns,
        advantages=advantages,
        epochs=2,
        batch_size=16,
    )

    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, agent.actor.parameters())
    )
    assert all(np.isfinite(value) for value in metrics.values())


def test_generalized_advantage_matches_single_step_case():
    returns, advantages = generalized_advantage_estimate(
        rewards=[1.0],
        values=[0.5],
        next_values=[0.0],
        dones=[1.0],
        gamma=0.995,
        lam=0.95,
    )
    np.testing.assert_allclose(advantages, [0.5])
    np.testing.assert_allclose(returns, [1.0])


def test_ppo_parser_defaults_match_fixed_training_budget():
    args = create_parser().parse_args([])
    assert args.episodes == PROTOCOL.training_episodes
    assert args.outage_max_s == 6.0
    assert args.sequence_method == "iga"
    assert args.teacher == "mapguide"
    assert args.pretrain_demo_episodes == 40
    assert args.pretrain_updates == 20000
    assert args.demo_capacity == 100_000
    assert args.learning_rate == 3e-4
    assert args.gamma == 0.995
    assert args.heading_representation == "absolute"
    assert args.target_bearing_pretrain_updates == 0
