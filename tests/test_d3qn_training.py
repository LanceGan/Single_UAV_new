import hashlib
import json
import math
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import (
    EventAccumulator,
)

from D3QN import D3QNAgent
from Train_D3QN import (
    D3QN_G2A_STATE_SCHEMA,
    D3QN_STATE_SCHEMA,
    checkpoint_paths,
    configured_acceptance_radius_m,
    create_parser,
    epsilon_at_episode,
    epsilon_at_step,
    evaluation_action,
    navigation_action_mask,
    run_training,
)
from discrete_actions import (
    DiscreteActionCodec,
    FINAL_ACTION_SCHEMA,
    FinalDiscreteActionCodec,
)
from evaluate_d3qn import load_d3qn_checkpoint, load_d3qn_run_context
from simulation_protocol import PROTOCOL


def _map_hashes():
    data_dir = Path(__file__).resolve().parents[1] / "results" / "datas"
    return {
        name: hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
        for name in ("Radio_datas.npz", "Radio_datas_A2G.npz")
    }


def test_navigation_action_mask_forbids_hover_and_wrong_headings_far_away():
    state = np.asarray([0.2, 0.2, 0.2, 0.0, 0.0, 0.0, 0.1], dtype=np.float32)
    codec = FinalDiscreteActionCodec()
    valid = navigation_action_mask(state, codec, 30.0)

    assert 0 not in valid
    assert valid.size > 0
    for index in valid:
        _speed, heading = codec.decode(index)
        assert abs(math.atan2(math.sin(heading), math.cos(heading))) <= math.radians(30.0) + 1e-9


def test_unrestricted_d3qn_heading_mask_keeps_all_headings_but_not_hover():
    state = np.asarray([0.2, 0.2, 0.2, 0.0, 0.0, 0.0, 0.1], dtype=np.float32)
    codec = FinalDiscreteActionCodec()
    valid = navigation_action_mask(state, codec, 180.0)

    assert 0 not in valid
    assert set(valid.tolist()) == set(range(1, len(codec)))


def test_configured_acceptance_radius_stays_in_protocol_meters():
    args = Namespace(acceptance_radius_m=10.0)

    assert configured_acceptance_radius_m(args) == pytest.approx(10.0)


def test_d3qn_policy_snapshot_restores_online_and_target_network():
    agent = D3QNAgent(
        state_dim=7,
        action_dim=33,
        hidden_dim=16,
        learning_rate=1e-4,
        batch_size=2,
        seed=1,
        device="cpu",
    )
    snapshot = agent.snapshot_policy()
    before = {
        key: value.detach().clone()
        for key, value in agent.online_network.state_dict().items()
    }
    with torch.no_grad():
        for parameter in agent.online_network.parameters():
            parameter.add_(1.0)
        for parameter in agent.target_network.parameters():
            parameter.add_(2.0)
    agent.restore_policy(snapshot)

    for key, value in agent.online_network.state_dict().items():
        assert torch.equal(value, before[key])
    for key, value in agent.target_network.state_dict().items():
        assert torch.equal(value, snapshot["target"][key])


def _config(**overrides):
    config = {
        "algorithm": "d3qn",
        "data_level": "low",
        "episodes": 3000,
        "map_hashes": _map_hashes(),
        "net_width": 64,
        "order": [1, 6, 2, 3, 5, 4],
        "outage_max_s": 100.0,
        "payloads_mb": [90.0, 90.0, 60.0, 60.0, 90.0, 60.0],
        "state_dim": 8,
        "state_schema": D3QN_STATE_SCHEMA,
        "qos_constraint": "max_contiguous_outage",
        "uav_h": 1.0,
        "variant": "A",
        "action_count": 33,
        "action_schema": "hover + 16 relative headings at 0.125 + 16 relative headings at 0.25",
        "gamma": 0.995,
        "learning_rate": 0.001,
        "batch_size": 64,
        "gradient_clip": 10.0,
        "target_update_interval": 1000,
        "seed": 1,
        "eval_interval": 25,
    }
    config.update(overrides)
    return config


def test_epsilon_schedule_reaches_floor_without_undershooting():
    assert epsilon_at_step(0, 1.0, 0.05, 100) == pytest.approx(1.0)
    assert epsilon_at_step(50, 1.0, 0.05, 100) == pytest.approx(0.525)
    assert epsilon_at_step(100, 1.0, 0.05, 100) == pytest.approx(0.05)
    assert epsilon_at_step(1000, 1.0, 0.05, 100) == pytest.approx(0.05)


def test_episode_epsilon_schedule_keeps_exploration_through_warmup():
    assert epsilon_at_episode(1, 3000, 1.0, 0.15, 0.65) == pytest.approx(1.0)
    assert epsilon_at_episode(
        976, 3000, 1.0, 0.15, 0.65
    ) == pytest.approx(0.5747819395)
    assert epsilon_at_episode(
        1950, 3000, 1.0, 0.15, 0.65
    ) == pytest.approx(0.15)
    assert epsilon_at_episode(
        3000, 3000, 1.0, 0.15, 0.65
    ) == pytest.approx(0.15)


def test_formal_d3qn_defaults_match_the_three_thousand_episode_recipe():
    args = create_parser().parse_args([])
    assert args.episodes == PROTOCOL.training_episodes
    assert args.learning_rate == pytest.approx(1e-4)
    assert args.teacher == "mapguide"
    assert args.guide_prob == pytest.approx(0.5)
    assert args.guide_min_prob == pytest.approx(0.5)
    assert args.n_step == 10
    assert args.action_repeat == 2
    assert args.pretrain_demo_episodes == 40
    assert args.pretrain_updates == 20_000
    assert args.target_bearing_pretrain_updates == 0
    assert args.target_bearing_anchor_weight == pytest.approx(1.0)
    assert args.acceptance_radius_m == pytest.approx(10.0)
    assert args.arrival_mode == "endpoint"
    assert args.sequence_method == "iga"
    assert args.a2g_blind is False


def test_final_d3qn_run_context_and_world_use_frozen_protocol(tmp_path):
    from evaluate_d3qn import _build_world
    from evaluate_policy import STATE_SCHEMA

    map_directory = Path(PROTOCOL.map_directory)
    map_hashes = {
        name: hashlib.sha256((map_directory / name).read_bytes()).hexdigest()
        for name in ("RadioMap_G2A.npz", "RadioMap_A2G.npz")
    }
    config = {
        "algorithm": "d3qn",
        "data_level": "low",
        "episodes": PROTOCOL.training_episodes,
        "map_hashes": map_hashes,
        "net_width": 64,
        "order": list(range(1, 9)),
        "outage_max_s": PROTOCOL.outage_budget_s,
        "payloads_mb": PROTOCOL.payloads("low").tolist(),
        "state_dim": 8,
        "state_schema": STATE_SCHEMA,
        "qos_constraint": "max_contiguous_outage",
        "uav_h": PROTOCOL.uav_altitude_m / 100.0,
        "variant": "baseline",
        "action_count": 33,
        "action_schema": FINAL_ACTION_SCHEMA,
        "protocol_mode": "final",
        "protocol_version": PROTOCOL.version,
        "protocol": PROTOCOL.as_dict(),
        "total_steps": PROTOCOL.horizon_steps,
        "delta_t_s": PROTOCOL.delta_t_s,
        "dist_max": PROTOCOL.world_speed_max,
        "bandwidth_mhz": PROTOCOL.bandwidth_mhz,
        "outage_probability_threshold": PROTOCOL.outage_probability_threshold,
        "qos_enforcement": "continue",
    }
    (tmp_path / "run_config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )

    context = load_d3qn_run_context(tmp_path)
    world = _build_world(context)

    assert context.protocol_mode == "final"
    assert context.variant == "baseline"
    assert context.dist_max == pytest.approx(PROTOCOL.world_speed_max)
    assert world.protocol_mode == "final"
    assert world.T == PROTOCOL.horizon_steps


def test_periodic_evaluation_action_is_argmax_only_and_guide_free():
    calls = []

    class Agent:
        def select_action(self, state, epsilon):
            calls.append(epsilon)
            return 2

    act = evaluation_action(Agent(), DiscreteActionCodec())

    np.testing.assert_allclose(act(np.zeros(8)), [np.pi / 8.0, 0.125])
    assert calls == [0.0]


def test_run_context_rejects_continuous_or_incompatible_configuration(tmp_path):
    (tmp_path / "run_config.json").write_text(json.dumps(_config()), encoding="utf-8")
    context = load_d3qn_run_context(tmp_path)
    assert context.algorithm == "d3qn"
    assert context.variant == "A"
    assert context.action_count == 33

    (tmp_path / "run_config.json").write_text(
        json.dumps(_config(algorithm="td3")), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="D3QN"):
        load_d3qn_run_context(tmp_path)


def test_run_context_accepts_seven_dimensional_a2g_blind_configuration(tmp_path):
    config = _config(
        state_dim=7,
        state_schema=D3QN_G2A_STATE_SCHEMA,
        a2g_blind=True,
    )
    (tmp_path / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
    context = load_d3qn_run_context(tmp_path)
    assert context.state_dim == 7
    assert context.a2g_blind is True


def test_d3qn_checkpoint_round_trip_does_not_use_continuous_actor_loader(tmp_path):
    agent = D3QNAgent(8, 33, hidden_dim=64, seed=2, device="cpu")
    checkpoint = tmp_path / "checkpoint.pt"
    agent.save(checkpoint, metadata={"episode": 7})

    network, metadata = load_d3qn_checkpoint(checkpoint, state_dim=8, action_count=33, net_width=64)

    assert metadata["episode"] == 7
    assert network(np.zeros((1, 8), dtype=np.float32)).shape == (1, 33)
    with pytest.raises(ValueError, match="incompatible"):
        load_d3qn_checkpoint(checkpoint, state_dim=7, action_count=33, net_width=64)


def test_checkpoint_names_and_eval_best_are_d3qn_specific(tmp_path):
    paths = checkpoint_paths(tmp_path)
    assert paths["final"].name == "d3qn_final.pt"
    assert paths["training_best"].name == "d3qn_training_best.pt"
    assert paths["eval_best"].name == "d3qn_eval_best.pt"


class _TinyWorld:
    state_dim = 8

    def __init__(self):
        self.reset()

    def reset(self):
        self.step_number = 0
        return np.zeros(8, dtype=float), 0

    def step_inside(self, action, state, step):
        self.step_number += 1
        return np.full(8, self.step_number, dtype=float), 1.0, self.step_number >= 2, self.step_number, False

    def reward_summary(self):
        return {"progress": float(self.step_number)}


class _BlindTinyWorld(_TinyWorld):
    state_dim = 7

    def reset(self):
        self.step_number = 0
        return np.zeros(7, dtype=float), 0

    def step_inside(self, action, state, step):
        self.step_number += 1
        return np.full(7, self.step_number, dtype=float), 1.0, self.step_number >= 2, self.step_number, False


def test_tiny_training_writes_reproducible_artifacts_and_uses_fixed_order(tmp_path):
    reports = iter(
        [
            {"success": False, "visited_inspection_points": 5, "uploaded_mb": 300.0,
                 "mission_complete": False, "qos_feasible": False,
                 "task_time_s": 500.0, "transmission_delay_s": 100.0},
            {"success": True, "visited_inspection_points": 6, "uploaded_mb": 450.0,
                 "mission_complete": True, "qos_feasible": True,
                 "task_time_s": 200.0, "transmission_delay_s": 80.0},
        ]
    )
    args = Namespace(
        data_level="low", episodes=2, output_root=str(tmp_path), ga_iterations=1,
        seed=1, eval_interval=1, uav_h=1.0, outage_max_s=100.0,
        gamma=0.995, buffer=32, net_width=16, learning_rate=0.001,
        batch_size=2, train_start=2, train_frequency=1, target_update_interval=2,
        gradient_clip=1.0, epsilon_start=1.0, epsilon_end=0.05,
        epsilon_decay_steps=10, checkpoint_interval=1,
    )

    run_dir = run_training(
        args,
        order_solver=lambda payloads, iterations: [1, 6, 2, 3, 5, 4],
        world_factory=lambda **kwargs: _TinyWorld(),
        evaluator=lambda *unused: next(reports),
    )

    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    evaluation = json.loads((run_dir / "eval_history.json").read_text(encoding="utf-8"))
    history = np.load(run_dir / "training_history.npz")
    assert config["variant"] == "A" and config["state_dim"] == 8
    assert config["order"] == [1, 6, 2, 3, 5, 4]
    np.testing.assert_allclose(config["payloads_mb"], [90, 90, 60, 60, 90, 60])
    assert config["guidance"] == "none"
    assert [item["episode"] for item in evaluation["history"]] == [1, 2]
    assert evaluation["best"]["episode"] == 2
    assert history["episode_rewards"].shape == (2,)
    assert history["episode_losses"].shape == (2,)
    event_files = sorted((run_dir / "logs").glob("events.out.tfevents*"))
    assert len(event_files) == 1
    accumulator = EventAccumulator(
        str(event_files[0]),
        size_guidance={"scalars": 0},
    )
    accumulator.Reload()
    scalar_tags = set(accumulator.Tags().get("scalars", []))
    assert {
        "episode/reward",
        "episode/reward_moving_average",
        "reward_terms/progress",
        "reward_terms/total",
        "eval/success",
        "eval/objective_s",
    }.issubset(scalar_tags)
    assert [item.value for item in accumulator.Scalars("episode/reward")] == [
        2.0,
        2.0,
    ]
    for path in checkpoint_paths(run_dir).values():
        assert path.is_file()


def test_blind_distance_sa_training_uses_seven_dimensions_and_records_selector(tmp_path):
    reports = iter([
        {"success": True, "visited_inspection_points": 6, "uploaded_mb": 450.0,
         "task_time_s": 200.0, "transmission_delay_s": 80.0},
    ])
    args = Namespace(
        data_level="low", episodes=1, output_root=str(tmp_path), ga_iterations=1,
        seed=1, eval_interval=1, uav_h=1.0, outage_max_s=6.0,
        gamma=0.995, buffer=32, net_width=16, learning_rate=0.0001,
        batch_size=2, train_start=2, train_frequency=1, target_update_interval=2,
        gradient_clip=1.0, epsilon_start=1.0, epsilon_end=0.05,
        epsilon_decay_steps=10, checkpoint_interval=1, teacher="none",
        a2g_blind=True, sequence_method="sa_distance",
    )
    run_dir = run_training(
        args,
        world_factory=lambda **kwargs: _BlindTinyWorld(),
        evaluator=lambda *unused: next(reports),
    )
    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    assert config["state_dim"] == 7
    assert config["a2g_blind"] is True
    assert config["sequence_selector"] == "sa_distance"
    assert config["sequence_method"] == "simulated annealing on pure flight distance"
    assert config["qos_constraint"] == "max_contiguous_outage"


def test_demonstration_margin_loss_is_finite_and_nonnegative():
    torch = pytest.importorskip("torch")
    from D3QN import D3QNAgent

    agent = D3QNAgent(8, 33, hidden_dim=32, seed=3, device="cpu")
    states = torch.randn(16, 8)
    actions = torch.randint(0, 33, (16, 1))
    loss = agent.demonstration_loss(states, actions)
    assert torch.isfinite(loss) and loss.item() >= 0.0


def test_demonstration_weight_zero_matches_no_demonstration():
    import torch
    from D3QN import D3QNAgent, DiscreteReplayBuffer

    def buffer():
        b = DiscreteReplayBuffer(8, 64, seed=7)
        rng = np.random.default_rng(0)
        for _ in range(64):
            b.add(rng.random(8), int(rng.integers(33)), -0.1, rng.random(8), False)
        return b

    def build():
        return D3QNAgent(8, 33, hidden_dim=32, seed=7, device="cpu")

    demo = (np.random.rand(64, 8).astype("float32"), np.random.randint(33, size=64))

    with_demo = build(); with_demo.demo_weight = 0.0
    with_demo.learn(buffer(), demo=demo)
    without = build()
    without.learn(buffer())

    for left, right in zip(with_demo.online_network.parameters(), without.online_network.parameters()):
        assert torch.equal(left, right)


def test_training_with_injected_demo_records_guidance(tmp_path):
    reports = iter([{"success": True, "visited_inspection_points": 6, "uploaded_mb": 450.0,
                     "task_time_s": 200.0, "transmission_delay_s": 80.0}])
    args = Namespace(
        data_level="low", episodes=1, output_root=str(tmp_path), ga_iterations=1,
        seed=1, eval_interval=1, uav_h=1.0, outage_max_s=100.0,
        gamma=0.995, buffer=32, net_width=16, learning_rate=0.001,
        batch_size=2, train_start=2, train_frequency=1, target_update_interval=2,
        gradient_clip=1.0, epsilon_start=1.0, epsilon_end=0.05,
        epsilon_decay_steps=10, checkpoint_interval=1, teacher="astar",
        demo_weight=1.0, demo_margin=0.8,
    )

    def demo_factory(order, codec):
        return (np.zeros((4, 8), dtype="float32"), np.zeros(4, dtype="int64"))

    run_dir = run_training(
        args,
        order_solver=lambda payloads, iterations: [1, 6, 2, 3, 5, 4],
        world_factory=lambda **kwargs: _TinyWorld(),
        evaluator=lambda *unused: next(reports),
        demo_factory=demo_factory,
    )
    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    assert config["guidance"] == "astar-demonstration-margin"
    assert config["demo_pairs"] == 4


class _GuidedTinyWorld(_TinyWorld):
    dist_max = 0.25

    class _StubUAV:
        x = 0.0
        y = 0.0

    def __init__(self):
        self.UAVs = [self._StubUAV()]
        self.target_loc = np.array([1.0, 1.0])
        self.executed = []
        super().__init__()

    def absolute_to_action(self, absolute):
        return np.asarray(absolute, dtype=float)

    def step_inside(self, action, state, step):
        self.executed.append(np.asarray(action, dtype=float).copy())
        return super().step_inside(action, state, step)


class _StraightGuide:
    """Stands in for MapGuide: always proposes the same absolute action."""

    def __init__(self, world):
        self.world = world

    def action(self):
        return np.array([0.3, 0.2])


def test_mapguide_episodes_execute_snapped_discrete_actions_and_are_marked(tmp_path):
    worlds = []

    def factory(**kwargs):
        worlds.append(_GuidedTinyWorld())
        return worlds[-1]

    reports = iter(
        [
            {"success": False, "visited_inspection_points": 5, "uploaded_mb": 300.0,
             "task_time_s": 500.0, "transmission_delay_s": 100.0},
            {"success": True, "visited_inspection_points": 6, "uploaded_mb": 450.0,
             "task_time_s": 200.0, "transmission_delay_s": 80.0},
        ]
    )
    args = Namespace(
        data_level="low", episodes=2, output_root=str(tmp_path), ga_iterations=1,
        seed=1, eval_interval=1, uav_h=1.0, outage_max_s=100.0,
        gamma=0.995, buffer=32, net_width=16, learning_rate=0.001,
        batch_size=2, train_start=2, train_frequency=1, target_update_interval=2,
        gradient_clip=1.0, epsilon_start=1.0, epsilon_end=0.05,
        epsilon_decay_steps=10, checkpoint_interval=1,
        teacher="mapguide", guide_prob=1.0, guide_min_prob=1.0,
        bc_weight=1.0, bc_min_weight=0.25, demo_fraction=0.25,
        guided_warmup_episodes=1, bc_decay_episodes=1, margin=1.0,
    )

    run_dir = run_training(
        args,
        order_solver=lambda payloads, iterations: [1, 6, 2, 3, 5, 4],
        world_factory=factory,
        evaluator=lambda *unused: next(reports),
        guide_factory=_StraightGuide,
    )

    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    history = np.load(run_dir / "training_history.npz")
    assert config["teacher"] == "mapguide"
    assert config["guidance"].startswith("whole-episode MapGuide")
    assert history["episode_guided"].tolist() == [True, True]
    # [0.3, 0.2] snaps to heading pi/8 at step 0.25, stored and executed as index 18.
    expected = DiscreteActionCodec().decode(18)
    training_world = worlds[0]
    assert len(training_world.executed) == 4  # two episodes of two slots each
    for action in training_world.executed:
        np.testing.assert_allclose(action, expected)


def test_action_repeat_executes_k_slots_per_decision_and_pretrain_runs(tmp_path):
    reports = iter([{"success": True, "visited_inspection_points": 6, "uploaded_mb": 450.0,
                     "task_time_s": 200.0, "transmission_delay_s": 80.0}])
    args = Namespace(
        data_level="low", episodes=1, output_root=str(tmp_path), ga_iterations=1,
        seed=1, eval_interval=1, uav_h=1.0, outage_max_s=100.0,
        gamma=0.5, buffer=64, net_width=16, learning_rate=0.001,
        batch_size=2, train_start=64, train_frequency=1, target_update_interval=2,
        gradient_clip=1.0, epsilon_start=1.0, epsilon_end=0.05,
        epsilon_decay_steps=10, checkpoint_interval=1,
        teacher="mapguide", guide_prob=1.0, guide_min_prob=1.0,
        bc_weight=1.0, bc_min_weight=0.25, demo_fraction=0.25,
        guided_warmup_episodes=1, bc_decay_episodes=1, margin=1.0,
        n_step=2, action_repeat=2, pretrain_demo_episodes=1, pretrain_updates=3,
    )

    class _FourSlotWorld(_GuidedTinyWorld):
        def step_inside(self, action, state, step):
            self.executed.append(np.asarray(action, dtype=float).copy())
            self.step_number += 1
            return (np.full(8, self.step_number, dtype=float), 1.0,
                    self.step_number >= 4, self.step_number, False)

    worlds_override = []

    def four_slot_factory(**kwargs):
        worlds_override.append(_FourSlotWorld())
        return worlds_override[-1]

    run_dir = run_training(
        args,
        order_solver=lambda payloads, iterations: [1, 6, 2, 3, 5, 4],
        world_factory=four_slot_factory,
        evaluator=lambda *unused: next(reports),
        guide_factory=_StraightGuide,
    )

    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    assert config["n_step"] == 2 and config["action_repeat"] == 2
    assert config["pretrain"].startswith("1 guided episodes")
    # pretrain episode (4 slots) + online episode (4 slots), two slots per decision.
    training_world = worlds_override[0]
    assert len(training_world.executed) == 8
