import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

import Train_CAPUD
from Train_CAPUD import (
    FINAL_G2A_AWARE_TSP_ORDERS,
    METHOD,
    METHOD_DISPLAY_NAME,
    RunnerDependencies,
    build_order,
    collect_episode,
    create_agent,
    create_parser,
    run_training,
    train_from_buffer,
)
from evaluate_policy import load_actor
from simulation_protocol import PROTOCOL


class FakeWriter:
    def __init__(self, *args, **kwargs):
        self.scalars = []

    def add_scalar(self, name, value, step):
        self.scalars.append((name, float(value), int(step)))

    def close(self):
        pass


class OneStepWorld:
    state_dim = 7

    def __init__(self):
        self.received_actions = []
        self.reset()

    def reset(self):
        self.target_loc = np.asarray([8.0, 4.0], dtype=float)
        self.target_dis = 7.0
        self.current_a2g_snr = 12.0
        self.current_g2a_sinr = 12.0
        self.current_g2a_outage_probability = 0.0
        self.max_contiguous_outage_s = 0.0
        return np.zeros(7, dtype=np.float32), 0

    def step_inside(self, action, state, step):
        self.received_actions.append(np.asarray(action, dtype=float).copy())
        self.target_dis = 6.0
        self.current_a2g_snr = 12.0
        self.current_g2a_sinr = 12.0
        self.current_g2a_outage_probability = 0.0
        return (
            np.zeros(7, dtype=np.float32),
            0.01,
            True,
            int(step) + 1,
            True,
        )


class FixedActionAgent:
    def __init__(self):
        self.latent = np.asarray([12.0, 0.25], dtype=np.float32)
        self.executed = np.asarray([4.0, 0.75], dtype=np.float32)
        self.updated_actions = None

    def sample_action(self, state, *, sinr_db=None):
        return (
            self.latent.copy(),
            self.executed.copy(),
            -0.7,
            1.3,
            {
                "zone": "good",
                "applied": True,
                "latent_action": self.latent.tolist(),
                "executed_action": self.executed.tolist(),
            },
        )

    def value_of(self, state):
        return 2.0

    def update(self, **kwargs):
        self.updated_actions = np.asarray(kwargs["actions"])
        return {
            "policy_loss": 0.1,
            "value_loss": 0.2,
            "entropy": 0.3,
        }


def _minimal_args():
    return create_parser().parse_args(
        [
            "--data_level",
            "low",
            "--episodes",
            "2",
            "--eval_interval",
            "1",
            "--checkpoint_interval",
            "1",
            "--n_steps",
            "2",
            "--batch_size",
            "2",
            "--update_epochs",
            "1",
            "--net_width",
            "8",
            "--device",
            "cpu",
        ]
    )


def test_parser_defaults_freeze_final_capud_protocol():
    args = create_parser().parse_args([])

    assert args.protocol_mode == "final"
    assert args.episodes == PROTOCOL.training_episodes
    assert args.total_steps == 10000
    assert args.outage_max_s == 5.0
    assert args.qos_enforcement == "continue"
    assert args.seed == 1
    assert args.eval_interval == 25
    assert args.gamma == 0.999
    assert args.teacher == "none"
    assert args.order is None
    assert args.variant == "baseline"
    assert args.heading_representation == "absolute"
    assert args.heading_residual_limit_deg == 30.0
    assert args.target_bearing_pretrain_updates == 0
    assert args.contiguous_outage_weight == 0.0
    assert args.contiguous_outage_penalty_cap is None
    assert args.infeasible_penalty == 1000.0
    assert args.unvisited_point_penalty == 0.0
    assert args.capud_exploration_mode == "legacy_post_sample"
    assert args.capud_auxiliary_reward_scale == 1.0
    assert args.capud_zone_reward_magnitude == 0.02
    assert args.capud_progress_reward_weight == 0.02
    assert args.capud_outage_penalty_weight == 0.05
    assert args.capud_policy_std_gain == 1.0
    assert args.g2a_bs_control is False
    assert args.g2a_bs_count == 4
    assert args.capud_conditional_reward is False
    assert args.capud_excellent_sinr_db == 20.0
    assert args.capud_mu_progress == 10.0
    assert args.capud_mu_handover == 1.0
    assert args.capud_mu_good_sinr == 0.01
    assert args.capud_mu_low_sinr == 0.1
    assert args.a2g_potential_weight == 0.0
    assert args.navigation_speed_floor_mps == 0.0
    assert args.navigation_goal_radius_m == 10.0


def test_runner_rejects_mapguide_and_nonfinal_protocol():
    args = _minimal_args()
    args.teacher = "mapguide"
    with pytest.raises(ValueError, match="forbids"):
        Train_CAPUD._validate_required_cli(args)

    args = _minimal_args()
    args.protocol_mode = "legacy"
    with pytest.raises(ValueError, match="protocol_mode='final'"):
        Train_CAPUD._validate_required_cli(args)


def test_fixed_order_must_stay_g2a_aware_tsp():
    args = _minimal_args()
    order, metadata = build_order(args)
    assert tuple(order) == FINAL_G2A_AWARE_TSP_ORDERS["low"]
    assert metadata["method"] == "exact G2A-aware TSP"
    assert metadata["uses_g2a"] is True
    assert metadata["uses_a2g"] is False
    assert metadata["uses_payloads"] is True

    args.data_level = "medium"
    order, metadata = build_order(args)
    assert tuple(order) == FINAL_G2A_AWARE_TSP_ORDERS["medium"]
    assert metadata["level"] == "medium"

    args.data_level = "high"
    order, metadata = build_order(args)
    assert tuple(order) == FINAL_G2A_AWARE_TSP_ORDERS["high"]
    assert metadata["level"] == "high"

    args.data_level = "low"
    args.order = "1,2,3,4,5,6,7,8"
    with pytest.raises(
        ValueError,
        match="requires the frozen low G2A-aware TSP order",
    ):
        build_order(args)


def test_transition_executes_perturbed_action_but_updates_on_latent():
    agent = FixedActionAgent()
    world = OneStepWorld()
    args = SimpleNamespace(
        n_steps=999,
        gamma=PROTOCOL.gamma,
        gae_lambda=0.95,
        update_epochs=1,
        batch_size=8,
    )
    transitions = []

    stats = collect_episode(
        agent,
        world,
        args,
        transitions,
        FakeWriter(),
        0,
    )
    np.testing.assert_allclose(world.received_actions[0], agent.executed)
    np.testing.assert_allclose(transitions[0]["latent_action"], agent.latent)
    np.testing.assert_allclose(
        transitions[0]["executed_action"], agent.executed
    )
    assert transitions[0]["log_prob"] == pytest.approx(-0.7)
    assert stats["episode_length"] == 1

    train_from_buffer(agent, transitions, args)
    np.testing.assert_allclose(agent.updated_actions[0], agent.latent)


def test_policy_std_mode_is_on_policy_and_records_std_scale():
    args = _minimal_args()
    args.capud_exploration_mode = "policy_std"
    args.capud_policy_std_gain = 2.0
    args.capud_auxiliary_reward_scale = 0.01
    args.capud_zone_reward_magnitude = 2.0
    args.capud_progress_reward_weight = 0.0
    args.capud_outage_penalty_weight = 5.0
    agent = create_agent(args, state_dim=7)
    world = OneStepWorld()
    transitions = []

    collect_episode(
        agent,
        world,
        args,
        transitions,
        FakeWriter(),
        0,
    )

    np.testing.assert_allclose(
        world.received_actions[0],
        transitions[0]["latent_action"],
    )
    assert transitions[0]["policy_std_scale"] > 1.0
    assert transitions[0]["policy_std_scale"] == pytest.approx(2.3)


def test_scheduled_physical_mode_uses_td3_scale_and_updates_on_latent():
    class FarWorld(OneStepWorld):
        def reset(self):
            state, step = super().reset()
            state[2] = 0.5
            return state, step

    args = _minimal_args()
    args.episodes = 100
    args.capud_exploration_mode = "scheduled_physical"
    args.exploration_strategy = "scheduled_adaptive"
    args.exploration_angle_start_rad = 0.35
    args.exploration_angle_end_rad = 0.15
    args.exploration_speed_start_mps = 1.5
    args.exploration_speed_end_mps = 0.75
    args.exploration_decay_fraction = 0.65
    agent = create_agent(args, state_dim=7)
    world = FarWorld()
    transitions = []

    collect_episode(
        agent,
        world,
        args,
        transitions,
        FakeWriter(),
        0,
        episode=1,
        exploration_boost=1.0,
    )

    fraction = 1.0 / (0.65 * 100.0)
    expected_heading_std = 0.35 + (0.15 - 0.35) * fraction
    expected_speed_std = 1.5 + (0.75 - 1.5) * fraction
    assert transitions[0]["heading_std_rad"] == pytest.approx(
        expected_heading_std
    )
    assert transitions[0]["speed_std_mps"] == pytest.approx(
        expected_speed_std
    )
    assert world.received_actions[0][0] == pytest.approx(
        transitions[0]["executed_action"][0]
    )
    transitions.append(dict(transitions[0]))
    train_from_buffer(agent, transitions, args)


def test_unvisited_points_add_effective_early_termination_penalty():
    class EarlyStopWorld(OneStepWorld):
        def __init__(self):
            super().__init__()
            self.Traverse = list(range(1, 9))
            self.Traverse_order = 3
            self.terminal = False
            self.extra_terms = {}

        def add_reward_term(self, name, value):
            self.extra_terms[name] = float(value)
            return float(value)

    args = _minimal_args()
    args.unvisited_point_penalty = 200.0
    world = EarlyStopWorld()
    transitions = []

    stats = collect_episode(
        FixedActionAgent(),
        world,
        args,
        transitions,
        FakeWriter(),
        0,
    )

    assert world.extra_terms["capud_unvisited_point_penalty"] == -1000.0
    assert stats["episode_unvisited_penalty"] == -1000.0


def test_fresh_eval_world_preserves_global_rng_state(monkeypatch):
    calls = []

    def fake_build_world(context):
        calls.append(context)
        np.random.random()
        return object()

    monkeypatch.setattr(Train_CAPUD, "_build_world", fake_build_world)
    np.random.seed(17)
    expected = np.random.random()
    np.random.seed(17)

    first = Train_CAPUD._fresh_evaluation_world("context")
    second = Train_CAPUD._fresh_evaluation_world("context")
    actual = np.random.random()

    assert first is not second
    assert calls == ["context", "context"]
    assert actual == pytest.approx(expected)


def test_real_agent_checkpoint_loads_through_public_evaluator(tmp_path):
    args = _minimal_args()
    agent = create_agent(args, state_dim=7)
    checkpoint = tmp_path / "ppo_ppo_actoreval_best.pth"
    agent.save_actor(checkpoint)

    actor = load_actor(
        checkpoint,
        state_dim=7,
        net_width=args.net_width,
        algorithm="ppo",
        max_action_value=PROTOCOL.speed_max_mps,
        final_action_order=True,
    )
    action = actor(
        __import__("torch").zeros(1, 7, dtype=__import__("torch").float32)
    )[0].detach().numpy()
    assert 0.0 <= action[0] <= PROTOCOL.speed_max_mps
    assert -math.pi <= action[1] <= math.pi


def test_hybrid_capud_checkpoint_loads_through_public_evaluator(tmp_path):
    args = _minimal_args()
    args.heading_representation = "target_bearing_residual"
    args.heading_residual_limit_deg = 30.0
    args.random_heading_residual_init = True
    args.g2a_bs_control = True
    args.g2a_bs_count = 4
    args.capud_conditional_reward = True
    agent = create_agent(args, state_dim=11)
    checkpoint = tmp_path / "hybrid_ppo_actor.pth"
    agent.save_actor(checkpoint)

    actor = load_actor(
        checkpoint,
        state_dim=11,
        net_width=args.net_width,
        algorithm="ppo",
        max_action_value=PROTOCOL.speed_max_mps,
        final_action_order=True,
        heading_representation="target_bearing_residual",
        heading_residual_limit_rad=math.radians(30.0),
        sector_count=4,
    )
    state = __import__("torch").zeros(1, 11, dtype=__import__("torch").float32)
    state[0, 7 + 3] = 1.0
    action = actor(state)[0].detach().numpy()
    assert action.shape == (3,)
    assert 0.0 <= action[0] <= PROTOCOL.speed_max_mps
    assert -math.pi <= action[1] <= math.pi
    assert 0 <= int(action[2]) < 4


def test_conditional_hybrid_reward_suppresses_progress_and_penalizes_handover():
    class ConditionalWorld(OneStepWorld):
        state_dim = 11

        def __init__(self):
            super().__init__()
            self.reward_term_totals = {"progress": 0.0}
            self.selected = []
            self.added_terms = {}

        def reset(self):
            state, step = super().reset()
            return np.zeros(11, dtype=np.float32), step

        def select_g2a_bs(self, bs):
            self.selected.append(int(bs))
            return True

        def step_inside(self, action, state, step):
            self.current_g2a_sinr = 5.0
            self.reward_term_totals["progress"] += 0.04
            return (
                np.zeros(11, dtype=np.float32),
                0.04,
                True,
                int(step) + 1,
                True,
            )

        def add_reward_term(self, name, value):
            self.added_terms[name] = self.added_terms.get(name, 0.0) + float(value)
            self.reward_term_totals[name] = (
                self.reward_term_totals.get(name, 0.0) + float(value)
            )

    class HybridAgent(FixedActionAgent):
        def sample_action(self, state, *, sinr_db=None):
            latent, executed, log_prob, value, metadata = super().sample_action(
                state,
                sinr_db=sinr_db,
            )
            metadata["bs_action"] = 2
            metadata["policy_std_scale"] = 1.0
            return latent, executed, log_prob, value, metadata

    args = _minimal_args()
    args.g2a_bs_control = True
    args.capud_conditional_reward = True
    args.capud_auxiliary_reward_scale = 0.01
    args.capud_progress_reward_weight = 0.0
    args.capud_outage_penalty_weight = 0.0
    args.capud_zone_reward_magnitude = 0.0
    args.progress_weight = 0.0
    args.outage_risk_weight = 0.0
    args.contiguous_outage_weight = 0.0
    args.upload_delay_weight = 0.0
    args.upload_rate_weight = 0.0
    world = ConditionalWorld()
    transitions = []
    stats = collect_episode(
        HybridAgent(),
        world,
        args,
        transitions,
        FakeWriter(),
        0,
    )

    assert world.selected == [2]
    assert world.added_terms["capud_progress_suppressed"] == pytest.approx(-0.04)
    assert world.added_terms["capud_handover_penalty"] == pytest.approx(-0.01)
    assert 0.0 < world.added_terms["capud_sinr_quality"] < 0.001
    assert transitions[0]["bs_action"] == 2
    assert transitions[0]["handover"] is True
    assert transitions[0]["progress_gate_multiplier"] == 0.0
    assert stats["handover_count"] == 1
    assert stats["progress_suppressed_steps"] == 1
    assert stats["episode_progress_suppressed"] == pytest.approx(-0.04)


def test_tiny_end_to_end_run_writes_complete_provenance_and_outputs(tmp_path):
    args = _minimal_args()
    args.output_root = str(tmp_path / "E1" / METHOD)
    agent_ref = []
    eval_worlds = []
    rollout_agents = []

    def world_factory(args, order, payloads):
        return OneStepWorld()

    def preflight_runner(*args, **kwargs):
        return {
            "success": True,
            "map_hashes": Train_CAPUD._final_map_hashes(),
        }

    def agent_factory(args, state_dim):
        agent = create_agent(args, state_dim)
        agent_ref.append(agent)
        return agent

    def eval_world_factory(context):
        world = object()
        eval_worlds.append(world)
        return world

    def rollout_fn(context, world, act):
        rollout_agents.append(act.__self__)
        report = {
            "success": True,
            "mission_complete": True,
            "qos_feasible": True,
            "task_time_s": 100.0,
            "transmission_delay_s": 20.0,
            "outage_time_s": 1.0,
            "visited_inspection_points": 8,
            "uploaded_mb": float(PROTOCOL.payloads("low").sum()),
        }
        trace = {
            "positions": np.zeros((2, 2), dtype=float),
            "time_s": np.asarray([0.0, 0.1]),
        }
        return report, trace

    dependencies = RunnerDependencies(
        world_factory=world_factory,
        preflight_runner=preflight_runner,
        agent_factory=agent_factory,
        eval_world_factory=eval_world_factory,
        rollout_fn=rollout_fn,
        writer_factory=FakeWriter,
    )
    run_dir = run_training(args, dependencies)

    config = json.loads((run_dir / "run_config.json").read_text())
    history = np.load(run_dir / "training_history.npz")
    eval_payload = json.loads((run_dir / "eval_history.json").read_text())

    assert config["algorithm"] == "ppo"
    assert config["base_agent"] == "ppo"
    assert config["method"] == METHOD
    assert config["method_display_name"] == METHOD_DISPLAY_NAME
    assert config["capud_inspired"] is True
    assert config["capud_adaptation"]["config"]["exploration_mode"] == (
        "legacy_post_sample"
    )
    assert config["reward_parameters"]["contiguous_outage_penalty_cap"] is None
    assert config["reward_parameters"]["infeasible_penalty"] == 1000.0
    assert config["reward_parameters"]["unvisited_point_penalty"] == 0.0
    assert config["variant"] == "baseline"
    assert config["teacher"] == "none"
    assert config["guide_prob"] == 0.0
    assert config["guide_min_prob"] == 0.0
    assert config["protocol_mode"] == "final"
    assert config["protocol_version"] == PROTOCOL.version
    assert config["order"] == list(FINAL_G2A_AWARE_TSP_ORDERS["low"])
    assert config["preflight_success"] is True
    assert config["preflight_allowed_failure"] is False
    assert history["episode_rewards"].shape == (2,)
    assert history["episode_guided"].shape == (2,)
    assert not history["episode_guided"].any()
    assert "capud_gate_applied_steps" in history.files
    assert "episode_unvisited_point_penalties" in history.files
    assert eval_payload["eval_best"]["success"] is True

    assert len(eval_worlds) == 2
    assert eval_worlds[0] is not eval_worlds[1]
    assert rollout_agents == [agent_ref[0], agent_ref[0]]

    checkpoint = run_dir / "models" / "ppo_ppo_actoreval_best.pth"
    assert checkpoint.is_file()
    assert (run_dir / "UAV_TD3_improved.npz").is_file()
    assert (run_dir / "preflight").is_dir()
    load_actor(
        checkpoint,
        state_dim=7,
        net_width=args.net_width,
        algorithm="ppo",
        max_action_value=PROTOCOL.speed_max_mps,
        final_action_order=True,
    )
