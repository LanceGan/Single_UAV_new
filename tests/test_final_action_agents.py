import numpy as np
import torch

from D3QN import D3QNAgent
from PPO import PPOAgent
from SAC import SAC
from TD3 import TD3
from discrete_actions import FinalDiscreteActionCodec
from simulation_protocol import PROTOCOL


def _bounds():
    return PROTOCOL.action_bounds()


def _assert_final_bounds(action):
    action = np.asarray(action, dtype=float).reshape(2)
    assert 0.0 <= action[0] <= PROTOCOL.speed_max_mps
    assert -np.pi <= action[1] <= np.pi


def test_final_discrete_codec_is_speed_then_absolute_heading():
    codec = FinalDiscreteActionCodec()
    assert len(codec) == 33
    assert codec.HEADING_COUNT == 8
    assert codec.SPEEDS_MPS == (0.0, 5.0, 10.0, 15.0, 20.0)
    assert np.array_equal(codec.decode(0), [0.0, 0.0])
    for index in range(1, len(codec)):
        speed, heading = codec.decode(index)
        assert speed in codec.SPEEDS_MPS
        assert -np.pi <= heading <= np.pi
        assert codec.encode(codec.decode(index)) == index


def test_td3_final_actor_output_order_and_checkpoint_roundtrip(tmp_path):
    lower, upper = _bounds()
    agent = TD3(
        True,
        state_dim=8,
        action_dim=2,
        max_action=upper,
        train_path=tmp_path,
        device="cpu",
        action_order="final",
    )
    state = np.zeros(8, dtype=np.float32)
    before = agent.select_action(state)
    _assert_final_bounds(before)
    torch.save(agent.actor.state_dict(), tmp_path / "actor.pth")
    agent.actor.load_state_dict(torch.load(tmp_path / "actor.pth", weights_only=True))
    assert np.array_equal(before, agent.select_action(state))


def test_ppo_final_sampling_and_deterministic_action_bounds(tmp_path):
    _, upper = _bounds()
    agent = PPOAgent(
        state_dim=8,
        action_dim=2,
        max_action=upper,
        device="cpu",
        action_order="final",
    )
    state = np.zeros(8, dtype=np.float32)
    sampled, _, _ = agent.sample_action(state)
    _assert_final_bounds(sampled)
    _assert_final_bounds(agent.deterministic_action(state))
    path = tmp_path / "ppo.pth"
    agent.save_actor(path)
    assert path.is_file()


def test_sac_final_actor_output_order_and_checkpoint_roundtrip(tmp_path):
    _, upper = _bounds()
    agent = SAC(
        True,
        state_dim=8,
        action_dim=2,
        max_action=upper,
        train_path=tmp_path,
        device="cpu",
        action_order="final",
    )
    state = np.zeros(8, dtype=np.float32)
    action = agent.select_action(state, deterministic=True)
    _assert_final_bounds(action)
    path = tmp_path / "sac.pth"
    agent.save_actor(path)
    agent.load_actor(path)
    assert np.array_equal(action, agent.select_action(state, deterministic=True))


def test_d3qn_final_network_accepts_paper_action_dimension(tmp_path):
    agent = D3QNAgent(
        state_dim=8,
        action_dim=33,
        seed=1,
        device="cpu",
    )
    assert 0 <= agent.select_action(np.zeros(8), epsilon=0.0) < 33
    path = tmp_path / "d3qn.pt"
    agent.save(path)
    restored = D3QNAgent(state_dim=8, action_dim=33, seed=1, device="cpu")
    restored.load(path)
    assert np.array_equal(
        agent.online_network(torch.zeros((1, 8))).detach().numpy(),
        restored.online_network(torch.zeros((1, 8))).detach().numpy(),
    )
