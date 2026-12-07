import math

import numpy as np
import torch

from TD3 import TD3
from ReplayBuffer import ReplayBuffer
from navigation_pretraining import (
    make_target_bearing_dataset,
    pretrain_target_bearing_actor,
)
from simulation_protocol import PROTOCOL
from td3_actor import FinalActor, TargetBearingResidualActor
from World import World


def test_residual_actor_starts_at_exact_target_bearing_and_emits_absolute_action():
    actor = TargetBearingResidualActor(
        8,
        32,
        torch.tensor([20.0, math.pi]),
    )
    states = torch.zeros((3, 8), dtype=torch.float32)
    states[:, 2] = torch.tensor([0.2, -0.3, 0.0])
    states[:, 3] = torch.tensor([0.1, 0.4, 0.2])

    actions = actor(states)

    expected = torch.atan2(states[:, 3], states[:, 2])
    assert actions.shape == (3, 2)
    assert torch.allclose(actions[:, 1], expected)
    assert torch.all(actions[:, 0] >= 0.0)
    assert torch.all(actions[:, 0] <= 20.0)


def test_residual_actor_can_use_nonzero_random_heading_initialization():
    torch.manual_seed(7)
    actor = TargetBearingResidualActor(
        8,
        32,
        torch.tensor([20.0, math.pi]),
        zero_heading_residual_init=False,
    )

    assert torch.count_nonzero(actor.heading_residual_head.weight) > 0
    assert torch.count_nonzero(actor.heading_residual_head.bias) > 0


def test_residual_heading_limit_bounds_deviation_from_target_bearing():
    actor = TargetBearingResidualActor(
        8,
        32,
        torch.tensor([20.0, math.pi]),
        heading_residual_limit_rad=math.radians(45.0),
    )
    with torch.no_grad():
        actor.heading_residual_head.bias.fill_(20.0)
    states = torch.zeros((4, 8), dtype=torch.float32)
    states[:, 2] = torch.tensor([0.2, -0.3, 0.0, -0.5])
    states[:, 3] = torch.tensor([0.1, 0.4, 0.2, -0.1])

    actions = actor(states)
    target = torch.atan2(states[:, 3], states[:, 2])
    deviation = torch.abs(
        torch.atan2(
            torch.sin(actions[:, 1] - target),
            torch.cos(actions[:, 1] - target),
        )
    )

    assert torch.all(deviation <= math.radians(45.0) + 1e-6)


def test_navigation_speed_floor_applies_only_outside_goal_radius():
    actor = TargetBearingResidualActor(
        8,
        32,
        torch.tensor([20.0, math.pi]),
        navigation_speed_floor_mps=5.0,
        navigation_goal_radius_m=10.0,
    )
    with torch.no_grad():
        actor.speed_head.bias.fill_(-20.0)
    far = torch.zeros((1, 8), dtype=torch.float32)
    far[0, 2] = 0.2
    far[0, 3] = 0.2
    near = far.clone()
    near[0, 2] = 0.003
    near[0, 3] = 0.003

    assert actor(far)[0, 0] == 5.0
    assert actor(near)[0, 0] < 5.0


def test_a2g_upload_slowdown_lowers_floor_only_for_tight_upload():
    actor = TargetBearingResidualActor(
        8,
        32,
        torch.tensor([20.0, math.pi]),
        navigation_speed_floor_mps=10.0,
        navigation_goal_radius_m=10.0,
        a2g_upload_slowdown_enabled=True,
        a2g_upload_slowdown_speed_mps=5.0,
        a2g_upload_safety_margin_s=2.0,
        a2g_snr_min_db=20.0,
        a2g_snr_max_db=40.0,
        bandwidth_mhz=2.0,
        max_payload_mb=147.0,
    )
    with torch.no_grad():
        actor.speed_head.bias.fill_(-20.0)
    tight = torch.zeros((1, 8), dtype=torch.float32)
    tight[0, 2] = 0.2
    tight[0, 3] = 0.2
    tight[0, 4] = 1.0
    tight[0, 6] = 0.5
    normal = tight.clone()
    normal[0, 4] = 0.0

    assert actor(tight)[0, 0] == 5.0
    assert actor(normal)[0, 0] == 10.0


def test_boundary_heading_projection_uses_safe_target_bearing():
    actor = TargetBearingResidualActor(
        8,
        32,
        torch.tensor([20.0, math.pi]),
        heading_residual_limit_rad=math.radians(30.0),
        boundary_heading_projection=True,
        boundary_guard_margin_m=0.0,
    )
    with torch.no_grad():
        actor.speed_head.bias.fill_(20.0)
        actor.heading_residual_head.bias.fill_(-20.0)
    states = torch.zeros((1, 8), dtype=torch.float32)
    states[0, 0] = 0.9999
    states[0, 1] = 0.3
    states[0, 2] = math.cos(math.radians(100.0))
    states[0, 3] = math.sin(math.radians(100.0))

    action = actor(states)[0]
    target_heading = torch.atan2(states[0, 3], states[0, 2])
    step_norm = action[0] * PROTOCOL.delta_t_s / PROTOCOL.area_m
    next_x = states[0, 0] + step_norm * torch.cos(action[1])

    assert torch.isclose(action[1], target_heading)
    assert next_x <= 1.0 - 1e-5 + 1e-6


def test_td3_projects_noisy_actions_before_replay(tmp_path):
    agent = TD3(
        env_with_Dead=True,
        state_dim=8,
        action_dim=2,
        max_action=np.array([20.0, math.pi]),
        train_path=str(tmp_path),
        net_width=32,
        action_order="final",
        heading_representation="target_bearing_residual",
        boundary_heading_projection=True,
        boundary_guard_margin_m=0.0,
    )
    try:
        state = np.zeros(8, dtype=np.float32)
        state[0] = 0.9999
        state[1] = 0.3
        state[2] = math.cos(math.radians(100.0))
        state[3] = math.sin(math.radians(100.0))
        noisy = np.array([20.0, math.radians(70.0)], dtype=np.float32)
        projected = agent.project_action_feasibility(state, noisy)
        assert math.isclose(
            float(projected[1]),
            math.radians(100.0),
            abs_tol=1e-5,
        )
        next_x = (
            state[0]
            + projected[0] * PROTOCOL.delta_t_s / PROTOCOL.area_m
            * math.cos(float(projected[1]))
        )
        assert next_x <= 1.0 - 1e-5 + 1e-6
    finally:
        agent.writer.close()


def test_absolute_final_actor_has_no_heading_cone_and_keeps_speed_floor():
    actor = FinalActor(
        8,
        2,
        32,
        torch.tensor([20.0, math.pi]),
        navigation_speed_floor_mps=5.0,
        navigation_goal_radius_m=10.0,
    )
    with torch.no_grad():
        actor.l4.bias.fill_(0.0)
        actor.l4.bias[0] = -20.0
        actor.l4.bias[1] = 20.0
        actor.l4.weight[0].zero_()
    states = torch.zeros((1, 8), dtype=torch.float32)
    states[0, 2] = 0.2

    action = actor(states)[0]

    assert action[1] == torch.pi
    assert action[0] >= 5.0


def test_td3_can_use_target_bearing_residual_actor(tmp_path):
    agent = TD3(
        env_with_Dead=True,
        state_dim=8,
        action_dim=2,
        max_action=np.array([20.0, math.pi]),
        train_path=str(tmp_path),
        net_width=32,
        action_order="final",
        heading_representation="target_bearing_residual",
    )
    try:
        assert isinstance(agent.actor, TargetBearingResidualActor)
        assert isinstance(agent.actor_target, TargetBearingResidualActor)
    finally:
        agent.writer.close()


def test_td3_policy_snapshot_restores_actor_and_target(tmp_path):
    agent = TD3(
        env_with_Dead=True,
        state_dim=8,
        action_dim=2,
        max_action=np.array([20.0, math.pi]),
        train_path=str(tmp_path),
        net_width=16,
        action_order="final",
        heading_representation="target_bearing_residual",
    )
    try:
        snapshot = agent.snapshot_policy()
        before = {
            key: value.detach().clone()
            for key, value in agent.actor.state_dict().items()
        }
        with torch.no_grad():
            for parameter in agent.actor.parameters():
                parameter.add_(1.0)
            for parameter in agent.actor_target.parameters():
                parameter.add_(2.0)
        agent.restore_policy(snapshot)
        for key, value in agent.actor.state_dict().items():
            assert torch.equal(value, before[key])
        assert all(
            torch.equal(value, snapshot["actor_target"][key])
            for key, value in agent.actor_target.state_dict().items()
        )
    finally:
        agent.writer.close()


def test_td3_navigation_anchor_contributes_to_actor_update(tmp_path):
    rng = np.random.default_rng(9)
    agent = TD3(
        env_with_Dead=True,
        state_dim=8,
        action_dim=2,
        max_action=np.array([20.0, math.pi]),
        train_path=str(tmp_path),
        net_width=32,
        Q_batchsize=16,
        action_order="final",
        heading_representation="target_bearing_residual",
    )
    buffer = ReplayBuffer(8, 2, max_size=64)
    for index in range(64):
        state = rng.normal(size=8)
        state[2:4] = rng.uniform(-1.0, 1.0, size=2)
        buffer.add(
            state,
            [20.0, 0.0],
            -1.0,
            rng.normal(size=8),
            index % 7 == 0,
        )
    anchor_states = np.zeros((64, 8), dtype=np.float32)
    anchor_states[:, 2] = 0.5
    anchor_actions = np.zeros((64, 2), dtype=np.float32)
    anchor_actions[:, 0] = 20.0
    agent.set_navigation_anchor(anchor_states, anchor_actions, 1.0)
    try:
        agent.train(buffer)
        agent.train(buffer)
        assert agent.a_iteration == 1
        assert math.isfinite(agent.navigation_anchor_loss)
        assert agent.navigation_anchor_loss > 0.0
    finally:
        agent.writer.close()


def test_target_bearing_pretraining_improves_heading_regression():
    rng = np.random.default_rng(3)
    relative = rng.uniform(-1.0, 1.0, size=(512, 2))
    relative[np.linalg.norm(relative, axis=1) < 0.05] = [0.1, 0.0]
    states = np.zeros((len(relative), 8), dtype=np.float32)
    states[:, 2:4] = relative
    actions = np.zeros((len(relative), 2), dtype=np.float32)
    actions[:, 0] = 20.0
    actions[:, 1] = np.arctan2(relative[:, 1], relative[:, 0])
    actor = TargetBearingResidualActor(
        8,
        32,
        torch.tensor([20.0, math.pi]),
    )
    # Break the zero-residual initialization so the test proves learning occurs.
    with torch.no_grad():
        actor.heading_residual_head.bias.fill_(0.5)

    result = pretrain_target_bearing_actor(
        actor,
        states,
        actions,
        updates=300,
        seed=3,
        batch_size=64,
    )

    with torch.no_grad():
        prediction = actor(torch.as_tensor(states))
    heading_error = torch.abs(
        torch.atan2(
            torch.sin(prediction[:, 1] - torch.as_tensor(actions[:, 1])),
            torch.cos(prediction[:, 1] - torch.as_tensor(actions[:, 1])),
        )
    )
    assert result["updates"] == 300
    assert float(heading_error.mean()) < 0.1


def test_target_bearing_dataset_initializes_a_fresh_world():
    world = World(
        length=PROTOCOL.world_length,
        width=PROTOCOL.world_length,
        uav_num=1,
        dist_max=PROTOCOL.world_speed_max,
        delta_t=PROTOCOL.delta_t_s,
        t=PROTOCOL.horizon_steps,
        data_sizes=PROTOCOL.payloads("low"),
        outage_max_s=PROTOCOL.outage_budget_s,
        ini_loc=PROTOCOL.start_world,
        end_loc=PROTOCOL.end_world,
        users_name="results/datas/Users_8.txt",
        BS_loc=PROTOCOL.gbs_world,
        traverse_sequence=list(range(1, 9)),
        outage_probability_threshold=PROTOCOL.outage_probability_threshold,
        qos_enforcement="continue",
        bandwidth_mhz=PROTOCOL.bandwidth_mhz,
        protocol_mode="final",
    )

    states, actions = make_target_bearing_dataset(world, samples=32, seed=1)

    assert states.shape == (32, 8)
    assert actions.shape == (32, 2)
    np.testing.assert_allclose(actions[:, 0], PROTOCOL.speed_max_mps)
