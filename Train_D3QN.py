"""Train the D3QN baseline: guide-free, A* demo pairs, or MapGuide teacher episodes."""

import argparse
import contextlib
import hashlib
import io
import json
import math
import random
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from D3QN import D3QNAgent, DiscreteReplayBuffer, NStepAssembler
from World import World
from demonstration import linear_decay
from discrete_actions import (
    DiscreteActionCodec,
    FINAL_ACTION_SCHEMA,
    FinalDiscreteActionCodec,
)
from evaluate_policy import (
    A2G_BLIND_STATE_SCHEMA,
    STATE_SCHEMA,
    rollout,
    selection_key,
)
from astar_teacher import d3qn_demo_pairs
from map_guidance import MapGuide
from mission_preflight import run_preflight
from navigation_pretraining import (
    collect_discrete_dagger_dataset,
    make_discrete_navigation_dataset,
    make_target_bearing_dataset,
)
from reward_logging import log_reward_terms
from training_reward import (
    ICC_STABILIZED_REWARD_PROFILE,
    apply_world_reward_profile,
    apply_training_reward_shaping,
    reward_profile_overrides,
    reward_config_from_args,
)
from sequence_runner import solve_ga_order
from sequence_optimizers import (
    distance_astar_order,
    distance_pso_order,
    distance_sa_order,
    distance_tsp_order,
    ga_proxy_order,
    priga_order,
    sa_order,
    service_sa_order,
)
from training_config import load_fixed_payloads
from training_actions import demonstration_action
from simulation_protocol import PROTOCOL
from simulation_protocol_v16_config import (
    PROTOCOL_VERSION as ICC_POSITIVE_PROGRESS_PROTOCOL_VERSION,
)


ROOT = Path(__file__).resolve().parent
D3QN_STATE_SCHEMA = STATE_SCHEMA
D3QN_G2A_STATE_SCHEMA = A2G_BLIND_STATE_SCHEMA
ACTION_SCHEMA = "hover + 16 relative headings at 0.125 + 16 relative headings at 0.25"


def create_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_level", choices=("low", "medium", "high"), default="low")
    parser.add_argument("--episodes", type=int, default=PROTOCOL.training_episodes)
    parser.add_argument("--output_root", default="journal_results/d3qn-baseline")
    parser.add_argument("--ga_iterations", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_interval", type=int, default=25)
    parser.add_argument("--uav_h", type=float, default=1.0)
    parser.add_argument("--outage_max_s", type=float, default=100.0,
                        help="hard maximum-continuous G2A outage budget")
    parser.add_argument(
        "--outage_probability_threshold",
        type=float,
        default=PROTOCOL.outage_probability_threshold,
    )
    parser.add_argument(
        "--total_steps",
        type=int,
        default=1000,
        help="mission horizon in slots; final protocol uses 10000 slots = 1000 s",
    )
    parser.add_argument(
        "--qos_enforcement",
        choices=World.QOS_ENFORCEMENT_MODES,
        default="hard",
    )
    parser.add_argument("--acceptance_radius_m", type=float, default=10.0)
    parser.add_argument(
        "--arrival_mode",
        choices=("segment", "endpoint"),
        default="endpoint",
    )
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--progress_weight", type=float, default=4.0)
    parser.add_argument("--outage_risk_weight", type=float, default=20.0)
    parser.add_argument("--contiguous_outage_weight", type=float, default=0.0)
    parser.add_argument(
        "--reward_profile",
        choices=("current", ICC_STABILIZED_REWARD_PROFILE),
        default="current",
        help="current keeps the shared ICC reward; icc_stabilized caps "
             "continuous-outage risk and amplifies sparse terminal outcomes",
    )
    parser.add_argument("--a2g_potential_weight", type=float, default=0.0)
    parser.add_argument("--a2g_upload_margin_weight", type=float, default=0.0)
    parser.add_argument("--a2g_upload_safety_margin_s", type=float, default=2.0)
    parser.add_argument("--a2g_upload_slowdown_speed_mps", type=float, default=0.0)
    parser.add_argument("--upload_delay_weight", type=float, default=10.0)
    parser.add_argument("--upload_rate_weight", type=float, default=5.0)
    parser.add_argument(
        "--upload_rate_reference_mb_s",
        type=float,
        default=10.0,
    )
    parser.add_argument("--buffer", type=int, default=200_000)
    parser.add_argument("--net_width", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--train_start", type=int, default=2_000)
    parser.add_argument("--train_frequency", type=int, default=2)
    parser.add_argument("--target_update_interval", type=int, default=1_000)
    parser.add_argument("--gradient_clip", type=float, default=10.0)
    parser.add_argument("--epsilon_start", type=float, default=1.0)
    parser.add_argument("--epsilon_end", type=float, default=0.05)
    parser.add_argument("--epsilon_decay_steps", type=int, default=300_000)
    parser.add_argument(
        "--epsilon_schedule",
        choices=("step", "episode"),
        default="step",
    )
    parser.add_argument(
        "--epsilon_decay_fraction",
        type=float,
        default=0.6,
    )
    parser.add_argument("--checkpoint_interval", type=int, default=50)
    parser.add_argument("--teacher", choices=("astar", "mapguide", "none"), default="mapguide",
                        help="demonstration source: A* pairs for the margin loss, whole-episode "
                             "MapGuide replayed into the demo partition, or none")
    parser.add_argument("--a2g_blind", action="store_true",
                        help="drop the A2G SNR feature for A2G-unaware baselines")
    parser.add_argument(
        "--sequence_method",
        choices=(
            "priga", "iga", "distance_tsp", "ga", "ga_proxy", "pso",
            "sa", "sa_service", "sa_distance", "astar",
        ),
        default="iga",
        help=(
            "iga: proposed sequence; distance_tsp: exact distance TSP; "
            "sa: G2A flight+outage SA; sa_service: service-time SA used by DRL-SA; "
            "sa_distance: distance-only SA used by SA-D3QN"
        ),
    )
    parser.add_argument("--order", default=None,
                        help="comma-separated precomputed order; overrides sequence_method")
    parser.add_argument("--demo_weight", type=float, default=1.0, help="weight on the DQfD margin loss")
    parser.add_argument("--demo_margin", type=float, default=0.8, help="Q margin required around demonstrated actions")
    parser.add_argument("--guided_warmup_episodes", type=int, default=400,
                        help="episodes over which the whole-episode MapGuide probability decays to guide_min_prob")
    parser.add_argument("--guide_prob", type=float, default=0.5,
                        help="initial whole-episode MapGuide probability (mapguide teacher only)")
    parser.add_argument("--guide_min_prob", type=float, default=0.5,
                        help="MapGuide probability kept for the rest of training (mapguide teacher only)")
    parser.add_argument("--bc_weight", type=float, default=1.0,
                        help="initial DQfD margin weight on replayed demonstrations (mapguide teacher only)")
    parser.add_argument("--bc_min_weight", type=float, default=0.25,
                        help="persistent imitation weight floor (mapguide teacher only)")
    parser.add_argument("--demo_fraction", type=float, default=0.25,
                        help="demonstration share of each replay batch (mapguide teacher only)")
    parser.add_argument("--bc_decay_episodes", type=int, default=600,
                        help="episodes over which bc_weight decays to bc_min_weight")
    parser.add_argument("--margin", type=float, default=1.0,
                        help="DQfD margin used for replayed demonstrations")
    parser.add_argument("--n_step", type=int, default=10,
                        help="auxiliary n-step return horizon (DRL-SA's original Nm-step mechanism)")
    parser.add_argument("--action_repeat", type=int, default=2,
                        help="world slots executed per decision (horizon compression)")
    parser.add_argument("--pretrain_demo_episodes", type=int, default=40,
                        help="fully guided episodes collected before any learning (DQfD pre-training)")
    parser.add_argument("--pretrain_updates", type=int, default=20_000,
                        help="demo-only gradient updates before online interaction")
    parser.add_argument("--device", default=None)
    parser.add_argument("--protocol_mode", choices=("legacy", "final"), default="legacy")
    parser.add_argument(
        "--allow_preflight_failure",
        action="store_true",
        help="Explicitly retain an infeasible preflight and continue training.",
    )
    parser.add_argument("--preflight_only", action="store_true")
    parser.add_argument(
        "--target_bearing_pretrain_updates",
        type=int,
        default=0,
        help="supervised discrete target-bearing updates before online D3QN",
    )
    parser.add_argument(
        "--target_bearing_pretrain_samples",
        type=int,
        default=40000,
    )
    parser.add_argument(
        "--target_bearing_anchor_weight",
        type=float,
        default=1.0,
        help="cross-entropy anchor that preserves target-bearing discrete actions",
    )
    parser.add_argument(
        "--target_bearing_outage_weight",
        type=float,
        default=0.0,
        help="one-step G2A outage weight for risk-aware discrete navigation labels",
    )
    parser.add_argument(
        "--target_bearing_dagger_iterations",
        type=int,
        default=0,
        help="closed-loop correction rounds using the risk-aware discrete labeler",
    )
    parser.add_argument(
        "--target_bearing_dagger_updates",
        type=int,
        default=4000,
        help="supervised updates after each correction round",
    )
    parser.add_argument(
        "--mapguide_navigation_pretrain_trajectories",
        type=int,
        default=0,
        help="random-start single-leg MapGuide trajectories used as safe discrete labels",
    )
    parser.add_argument(
        "--mapguide_navigation_pretrain_updates",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--navigation_heading_limit_deg",
        type=float,
        default=180.0,
        help="mask non-hover actions whose heading is too far from the target bearing",
    )
    parser.add_argument(
        "--rollback_on_regression",
        action="store_true",
        help="restore the best evaluated Q-network after a worse evaluation",
    )
    return parser


def epsilon_at_step(step, start, end, decay_steps):
    if decay_steps <= 0:
        return float(end)
    fraction = min(max(float(step) / float(decay_steps), 0.0), 1.0)
    return float(start + fraction * (end - start))


def epsilon_at_episode(
    episode,
    total_episodes,
    start,
    end,
    decay_fraction=0.6,
):
    if int(total_episodes) <= 0 or not 0.0 < float(decay_fraction) <= 1.0:
        raise ValueError(
            "total_episodes and decay_fraction must be positive"
        )
    decay_episodes = max(
        2,
        float(decay_fraction) * float(total_episodes),
    )
    fraction = min(
        max(
            (float(episode) - 1.0) / max(decay_episodes - 1.0, 1.0),
            0.0,
        ),
        1.0,
    )
    return float(start + fraction * (end - start))


def checkpoint_paths(run_dir):
    model_dir = Path(run_dir) / "models"
    return {
        "final": model_dir / "d3qn_final.pt",
        "training_best": model_dir / "d3qn_training_best.pt",
        "eval_best": model_dir / "d3qn_eval_best.pt",
    }


def navigation_action_mask(state, codec, heading_limit_deg):
    limit = math.radians(float(heading_limit_deg))
    target_bearing = math.atan2(float(state[3]), float(state[2]))
    valid = []
    for index in range(1, len(codec)):
        _speed, heading = codec.decode(index)
        error = abs(
            math.atan2(
                math.sin(float(heading) - target_bearing),
                math.cos(float(heading) - target_bearing),
            )
        )
        if limit >= math.pi or error <= limit:
            valid.append(index)
    return np.asarray(valid, dtype=int)


def select_navigation_action(
    agent,
    codec,
    state,
    *,
    epsilon,
    heading_limit_deg,
    acceptance_radius_m,
):
    target_distance_m = (
        math.hypot(float(state[2]), float(state[3])) * 2000.0
    )
    if target_distance_m <= acceptance_radius_m:
        return int(agent.select_action(state, epsilon=epsilon))
    valid = navigation_action_mask(state, codec, heading_limit_deg)
    if agent.rng.random() < float(epsilon):
        return int(agent.rng.choice(valid))
    with torch.no_grad():
        q_values = agent.online_network(
            torch.as_tensor(
                state,
                dtype=torch.float32,
                device=agent.device,
            ).unsqueeze(0)
        )[0].cpu().numpy()
    return int(valid[np.argmax(q_values[valid])])


def configured_acceptance_radius_m(args) -> float:
    """Return the protocol-space acceptance radius without unit conversion."""
    return float(
        getattr(
            args,
            "acceptance_radius_m",
            PROTOCOL.acceptance_radius_m,
        )
    )


def evaluation_action(agent, codec):
    """Adapt epsilon-free discrete argmax to World's Variant-A action vector."""
    def act(state):
        action_index = select_navigation_action(
            agent,
            codec,
            state,
            epsilon=0.0,
            heading_limit_deg=getattr(
                agent,
                "navigation_heading_limit_deg",
                180.0,
            ),
            acceptance_radius_m=getattr(
                agent,
                "navigation_acceptance_radius_m",
                PROTOCOL.acceptance_radius_m,
            ),
        )
        return codec.decode(action_index)
    return act


def _map_hashes(protocol_mode="legacy"):
    if protocol_mode == "final":
        data_dir = Path(PROTOCOL.map_directory)
        names = ("RadioMap_G2A.npz", "RadioMap_A2G.npz")
    else:
        data_dir = ROOT / "results" / "datas"
        names = ("Radio_datas.npz", "Radio_datas_A2G.npz")
    return {
        name: hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
        for name in names
    }


def _make_world(
    *,
    payloads,
    order,
    uav_h,
    outage_max_s,
    a2g_blind=False,
    total_steps=1000,
    qos_enforcement="hard",
    protocol_mode="legacy",
    acceptance_radius_m=None,
    arrival_mode="endpoint",
):
    if protocol_mode == "final":
        return World(
            length=PROTOCOL.world_length,
            width=PROTOCOL.world_length,
            uav_num=1,
            dist_max=PROTOCOL.world_speed_max,
            delta_t=PROTOCOL.delta_t_s,
            t=int(total_steps),
            uav_h=uav_h,
            data_size=300,
            data_sizes=payloads,
            outage_max_s=outage_max_s,
            ini_loc=PROTOCOL.start_world,
            end_loc=PROTOCOL.end_world,
            users_name=str(ROOT / "results" / "datas" / "Users_8.txt"),
            BS_loc=PROTOCOL.gbs_world,
            traverse_sequence=list(order),
            variant="baseline",
            a2g_blind=a2g_blind,
            qos_enforcement=qos_enforcement,
            outage_probability_threshold=PROTOCOL.outage_probability_threshold,
            bandwidth_mhz=PROTOCOL.bandwidth_mhz,
            protocol_mode="final",
            acceptance_radius_override_m=acceptance_radius_m,
            arrival_mode=arrival_mode,
        )
    return World(
        length=20,
        width=20,
        uav_num=1,
        dist_max=0.25,
        delta_t=0.5,
        t=int(total_steps),
        uav_h=uav_h,
        data_size=300,
        data_sizes=payloads,
        outage_max_s=outage_max_s,
        ini_loc=[2.62, 2.65],
        end_loc=[18.95, 11.12],
        users_name=str(ROOT / "results" / "datas" / "Users_6.txt"),
        BS_loc=np.array(
            [[4.77, 4.56, 0.25], [14.89, 4.89, 0.25],
             [4.63, 13.78, 0.25], [13.48, 14.89, 0.25]]
        ),
        traverse_sequence=list(order),
        variant="A",
        a2g_blind=a2g_blind,
        qos_enforcement=qos_enforcement,
    )


def _rollout_context(run_dir, config, state_dim):
    final = config.get("protocol_mode") == "final"
    return SimpleNamespace(
        run_dir=Path(run_dir),
        config=config,
        algorithm="d3qn",
        state_dim=int(state_dim),
        net_width=int(config["net_width"]),
        variant="baseline" if final else "A",
        order=tuple(config["order"]),
        payloads_mb=np.asarray(config["payloads_mb"], dtype=float),
        outage_max_s=float(config["outage_max_s"]),
        outage_probability_threshold=float(
            config.get("outage_probability_threshold", 0.5)
        ),
        a2g_blind=bool(config.get("a2g_blind", False)),
        total_steps=int(config.get("total_steps", PROTOCOL.horizon_steps if final else 1000)),
        qos_enforcement=str(config.get("qos_enforcement", "hard")),
        length=20.0,
        width=20.0,
        delta_t=PROTOCOL.delta_t_s if final else 0.5,
        dist_max=PROTOCOL.world_speed_max if final else 0.25,
        protocol_mode="final" if final else "legacy",
        max_speed_mps=PROTOCOL.speed_max_mps if final else 0.25,
        protocol=PROTOCOL,
        action_repeat=1,
        policy_interval_s=PROTOCOL.delta_t_s if final else 0.5,
        source_delta_t=0.5,
        bandwidth_mhz=PROTOCOL.bandwidth_mhz if final else 1.0,
        data_rate_in_mb=True,
        acceptance_radius_m=float(
            config.get(
                "acceptance_radius_m",
                PROTOCOL.acceptance_radius_m,
            )
        ),
        arrival_mode=str(config.get("arrival_mode", "endpoint")),
    )


def _evaluate_agent(agent, codec, context, world):
    report, _ = rollout(context, world, evaluation_action(agent, codec))
    return report


def make_mapguide_discrete_dataset(
    world,
    codec,
    *,
    trajectories,
    seed,
):
    """Collect safe single-leg discrete labels from randomized MapGuide starts."""
    rng = np.random.default_rng(int(seed))
    world.reset()
    guide = MapGuide(world, use_a2g=not world.a2g_blind)
    targets = np.asarray(
        [[user.x, user.y] for user in world.Users],
        dtype=float,
    )
    states, actions = [], []
    completed = 0
    for _ in range(int(trajectories)):
        target = targets[int(rng.integers(0, len(targets)))]
        while True:
            position = rng.uniform(
                [0.1, 0.1],
                [world.length - 0.1, world.width - 0.1],
            )
            if np.linalg.norm(position - target) >= 0.5:
                break
        world.UAVs[0].x, world.UAVs[0].y = map(float, position)
        world.target_loc = target.copy()
        world.transmit = True
        world.data_size = 0.0
        world.current_payload = 0.0
        world.Traverse_order = 0
        world.current_contiguous_outage_s = 0.0
        world.max_contiguous_outage_s = 0.0
        world.out_time = 0.0
        world.qos_violated = False
        world.fa = 0
        world.boundary_clip_count = 0
        location = position.reshape(1, 2)
        world.current_a2g_snr = world.get_date_rate_A2G(location)
        world.current_g2a_outage_probability = (
            world.get_g2a_outage_probability(location)
        )
        state = world.observe(target)
        step = 0
        guide.key = None
        guide.route = []
        guide.index = 0
        done = False
        with contextlib.redirect_stdout(io.StringIO()):
            while step < 3000 and not done:
                teacher_action = demonstration_action(
                    world,
                    guide,
                    "mapguide",
                )
                teacher_action = np.asarray(
                    teacher_action,
                    dtype=float,
                ).copy()
                if teacher_action[0] <= 1e-9:
                    teacher_action[1] = math.atan2(
                        world.target_loc[1] - world.UAVs[0].y,
                        world.target_loc[0] - world.UAVs[0].x,
                    )
                # The discrete action set has no sub-10 m/s movement. Preserve
                # the teacher's safe heading and use the nearest moving speed.
                teacher_action[0] = 20.0
                action_index = codec.encode(teacher_action)
                states.append(np.asarray(state, dtype=np.float32).copy())
                actions.append(action_index)
                state, _, done, step, _ = world.step_inside(
                    codec.decode(action_index),
                    state,
                    step,
                )
                if world.Traverse_order >= 1:
                    completed += 1
                    break
    world.reset()
    return (
        np.asarray(states, dtype=np.float32),
        np.asarray(actions, dtype=np.int64),
        {"trajectories": int(trajectories), "completed": completed},
    )


def _write_training_plot(run_dir, rewards, losses, epsilons):
    episodes = np.arange(1, len(rewards) + 1)
    figure, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True, constrained_layout=True)
    axes[0].plot(episodes, rewards)
    axes[0].set_ylabel("Return")
    axes[1].plot(episodes, losses)
    axes[1].set_ylabel("D3QN loss")
    axes[2].plot(episodes, epsilons)
    axes[2].set_ylabel("Epsilon")
    axes[2].set_xlabel("Episode")
    figure.savefig(Path(run_dir) / "training_metrics.png", dpi=200)
    figure.savefig(Path(run_dir) / "training_metrics.pdf")
    plt.close(figure)


def run_training(
    args,
    *,
    order_solver=solve_ga_order,
    world_factory=_make_world,
    evaluator=_evaluate_agent,
    demo_factory=None,
    guide_factory=MapGuide,
):
    final = getattr(args, "protocol_mode", "legacy") == "final"
    icc_positive_progress = bool(
        final
        and PROTOCOL.version
        == ICC_POSITIVE_PROGRESS_PROTOCOL_VERSION
    )
    if args.episodes <= 0:
        raise ValueError("episodes must be positive")
    if args.eval_interval <= 0 or args.checkpoint_interval <= 0:
        raise ValueError("evaluation and checkpoint intervals must be positive")
    if getattr(args, "epsilon_schedule", "step") not in ("step", "episode"):
        raise ValueError("epsilon_schedule must be 'step' or 'episode'")
    epsilon_decay_fraction = float(
        getattr(args, "epsilon_decay_fraction", 0.6)
    )
    if not 0.0 < epsilon_decay_fraction <= 1.0:
        raise ValueError("epsilon_decay_fraction must be in (0, 1]")
    guided_enabled = getattr(args, "teacher", "none") == "mapguide"
    guide_prob = float(getattr(args, "guide_prob", 0.5))
    guide_min_prob = float(getattr(args, "guide_min_prob", 0.5))
    if not 0.0 <= guide_min_prob <= guide_prob:
        raise ValueError("guide_min_prob must be between zero and guide_prob")
    bc_weight = float(getattr(args, "bc_weight", 1.0))
    bc_min_weight = float(getattr(args, "bc_min_weight", 0.25))
    demo_fraction = float(getattr(args, "demo_fraction", 0.25))
    guided_warmup = int(getattr(args, "guided_warmup_episodes", 400))
    bc_decay_episodes = int(getattr(args, "bc_decay_episodes", 600))
    margin = float(getattr(args, "margin", 1.0))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    payloads = PROTOCOL.payloads(args.data_level) if final else load_fixed_payloads(args.data_level)
    a2g_blind = bool(getattr(args, "a2g_blind", False))
    if a2g_blind and getattr(args, "teacher", "none") == "astar":
        raise ValueError("A* demonstration pairs do not support a2g_blind")
    sequence_selector = getattr(args, "sequence_method", "iga")
    if getattr(args, "order", None):
        order = [int(value) for value in args.order.split(",") if value.strip()]
        sequence_meta = {
            "method": "precomputed final order",
            "order_source": "command line --order",
            "uses_g2a": None,
            "uses_a2g": None,
            "uses_payloads": None,
        }
    elif sequence_selector == "distance_tsp":
        order, sequence_meta = distance_tsp_order()
    elif sequence_selector in ("priga", "iga"):
        if order_solver is not solve_ga_order:
            order = list(order_solver(payloads, iterations=args.ga_iterations))
            sequence_meta = {
                "method": "injected sequence solver",
                "uses_g2a": True,
                "uses_a2g": True,
                "uses_payloads": True,
            }
        else:
            order, sequence_meta = priga_order(
                payloads,
                seed=args.seed,
                generations=args.ga_iterations,
            )
    elif sequence_selector in ("ga", "ga_proxy"):
        order, sequence_meta = ga_proxy_order(seed=args.seed)
    elif sequence_selector == "pso":
        order, sequence_meta = distance_pso_order(seed=args.seed)
    elif sequence_selector == "astar":
        order, sequence_meta = distance_astar_order()
    elif sequence_selector == "sa":
        order, sequence_meta = sa_order(seed=args.seed)
    elif sequence_selector == "sa_service":
        order, sequence_meta = service_sa_order(payloads, seed=args.seed)
    elif sequence_selector == "sa_distance":
        order, sequence_meta = distance_sa_order(seed=args.seed)
    else:
        raise ValueError(f"unsupported sequence method: {sequence_selector!r}")
    order = [int(node) for node in order]
    state_dim = 7 if a2g_blind else 8
    state_schema = D3QN_G2A_STATE_SCHEMA if a2g_blind else D3QN_STATE_SCHEMA
    if sorted(order) != list(range(1, len(payloads) + 1)):
        raise ValueError("sequence must contain every inspection point exactly once")
    run_dir = Path(args.output_root).resolve() / args.data_level / "d3qn"
    run_dir.mkdir(parents=True, exist_ok=True)

    codec = FinalDiscreteActionCodec() if final else DiscreteActionCodec()
    demo = demo_factory(order, codec) if demo_factory is not None else None
    if guided_enabled:
        guidance = ("whole-episode MapGuide demonstrations replayed into a persistent demo "
                    "partition; DQfD margin with weight decaying to a persistent floor")
    elif demo is not None:
        guidance = "astar-demonstration-margin"
    else:
        guidance = "none"
    training_reward_config = reward_config_from_args(args)
    reward_profile = str(getattr(args, "reward_profile", "current"))
    sparse_overrides = reward_profile_overrides(reward_profile)
    sparse_reward_parameters = {
        "arrival_reward": float(
            sparse_overrides.get("ARRIVAL_REWARD", World.ARRIVAL_REWARD)
        ),
        "completion_reward": float(
            sparse_overrides.get(
                "COMPLETION_REWARD",
                World.COMPLETION_REWARD,
            )
        ),
        "infeasible_penalty": float(
            sparse_overrides.get(
                "INFEASIBLE_PENALTY",
                World.INFEASIBLE_PENALTY,
            )
        ),
        "qos_violation_penalty": float(
            sparse_overrides.get(
                "QOS_VIOLATION_PENALTY",
                World.QOS_VIOLATION_PENALTY,
            )
        ),
        "feasible_completion_reward": float(
            sparse_overrides.get(
                "FEASIBLE_COMPLETION_REWARD",
                World.FEASIBLE_COMPLETION_REWARD,
            )
        ),
        "infeasible_completion_penalty": float(
            sparse_overrides.get(
                "INFEASIBLE_COMPLETION_PENALTY",
                World.INFEASIBLE_COMPLETION_PENALTY,
            )
        ),
    }
    config = {
        **vars(args),
        "algorithm": "d3qn",
        "variant": "baseline" if final else "A",
        "state_dim": state_dim,
        "state_schema": state_schema,
        "a2g_blind": a2g_blind,
        "reward_schema": (
            (
                (
                    "G2A-only V15 ICC-stabilized rewards with positive net "
                    "progress max(0, progress_m), continuous-outage penalty "
                    "capped at 1 budget, and amplified sparse terminal "
                    "outcomes; scaled x0.01"
                    if reward_profile == ICC_STABILIZED_REWARD_PROFILE
                    else
                    "G2A-only original v15 rewards with ICC positive net "
                    "progress max(0, progress_m); scaled x0.01"
                )
                if icc_positive_progress
                else
                "G2A-only task reward with dense G2A outage risk and upload waiting; "
                "conditional feasible-completion outcome reward; no A2G uplink-map shaping"
            )
            if a2g_blind
            else "dual-map task reward plus dense G2A risk, A2G upload-rate shaping, "
            "and conditional feasible-completion outcome reward"
        ),
        "progress_schema": (
            World.ICC_PROGRESS_SCHEMA
            if icc_positive_progress
            else World.PROGRESS_SCHEMA
        ),
        "reward_parameters": {
            "progress_weight": float(training_reward_config.progress_weight),
            "outage_risk_weight": float(
                training_reward_config.outage_risk_weight
            ),
            "contiguous_outage_weight": float(
                training_reward_config.contiguous_outage_weight
            ),
            "contiguous_outage_penalty_cap": (
                None
                if training_reward_config.contiguous_outage_penalty_cap
                is None
                else float(
                    training_reward_config.contiguous_outage_penalty_cap
                )
            ),
            "a2g_potential_weight": (
                0.0
                if a2g_blind
                else float(training_reward_config.a2g_potential_weight)
            ),
            "a2g_upload_margin_weight": (
                0.0
                if a2g_blind
                else float(training_reward_config.a2g_upload_margin_weight)
            ),
            "a2g_upload_safety_margin_s": float(
                training_reward_config.a2g_upload_safety_margin_s
            ),
            "upload_delay_weight": float(
                training_reward_config.upload_delay_weight
            ),
            "upload_rate_weight": (
                0.0
                if a2g_blind
                else float(training_reward_config.upload_rate_weight)
            ),
            "upload_rate_reference_mb_s": float(
                training_reward_config.upload_rate_reference_mb_s
            ),
            "boundary_event_penalty_s": float(
                World.BOUNDARY_EVENT_PENALTY_S
            ),
            "boundary_soft_margin_m": float(World.BOUNDARY_SOFT_MARGIN_M),
            "boundary_soft_penalty_s": float(World.BOUNDARY_SOFT_PENALTY_S),
            **sparse_reward_parameters,
        },
        "total_steps": int(getattr(args, "total_steps", PROTOCOL.horizon_steps if final else 1000)),
        "qos_enforcement": str(getattr(args, "qos_enforcement", "hard")),
        "qos_constraint": "max_contiguous_outage",
        "action_count": len(codec),
        "action_schema": (
            FINAL_ACTION_SCHEMA
            if final else ACTION_SCHEMA
        ),
        "order": order,
        "payloads_mb": payloads.tolist(),
        "map_hashes": _map_hashes("final" if final else "legacy"),
        "sequence_selector": sequence_selector,
        "sequence_method": sequence_meta["method"],
        "sequence_meta": sequence_meta,
        "guidance": guidance,
        "demo_pairs": int(len(demo[1])) if demo is not None else 0,
        "guide_schedule": (f"{guide_prob} -> {guide_min_prob} over {guided_warmup} episodes, "
                           "then constant" if guided_enabled else "none"),
        "bc_schedule": (f"{bc_weight} -> {bc_min_weight} over {bc_decay_episodes} episodes, "
                        "then constant" if guided_enabled else "none"),
        "demo_sampling_fraction": demo_fraction if guided_enabled else 0.0,
        "dqfd_margin": margin if guided_enabled else 0.0,
        "n_step": int(getattr(args, "n_step", 1)),
        "action_repeat": 1 if final else int(getattr(args, "action_repeat", 1)),
        "pretrain": (f"{int(getattr(args, 'pretrain_demo_episodes', 0))} guided episodes, "
                     f"{int(getattr(args, 'pretrain_updates', 0))} demo-only updates"
                     if guided_enabled else "none"),
        "evaluation_control": "per-slot argmax (no action repeat at evaluation)",
        "policy_mode": ("epsilon-greedy with whole-episode MapGuide demonstrations; "
                        "deterministic argmax evaluation" if guided_enabled
                        else "epsilon-greedy training; deterministic argmax evaluation"),
        "model_selection": "eval_best: feasible first, then minimum T + tau",
        "checkpoint_schema": D3QNAgent.CHECKPOINT_SCHEMA,
        "done_mask": "all episode endings disable bootstrap",
        "protocol_mode": "final" if final else "legacy",
        "acceptance_radius_m": float(
            getattr(args, "acceptance_radius_m", PROTOCOL.acceptance_radius_m)
        ),
        "arrival_mode": str(getattr(args, "arrival_mode", "endpoint")),
        "protocol_version": PROTOCOL.version if final else None,
        "protocol": PROTOCOL.as_dict() if final else None,
        "delta_t_s": PROTOCOL.delta_t_s if final else 0.5,
        "dist_max": PROTOCOL.world_speed_max if final else 0.25,
        "bandwidth_mhz": PROTOCOL.bandwidth_mhz if final else 1.0,
    }
    world_arguments = {
        "payloads": payloads,
        "order": order,
        "uav_h": args.uav_h,
        "outage_max_s": args.outage_max_s,
        "a2g_blind": a2g_blind,
        "total_steps": int(
            getattr(args, "total_steps", PROTOCOL.horizon_steps if final else 1000)
        ),
        "qos_enforcement": str(getattr(args, "qos_enforcement", "hard")),
        "protocol_mode": "final" if final else "legacy",
        "acceptance_radius_m": float(
            getattr(args, "acceptance_radius_m", PROTOCOL.acceptance_radius_m)
        ),
        "arrival_mode": str(getattr(args, "arrival_mode", "endpoint")),
    }
    training_world = world_factory(**world_arguments)
    apply_world_reward_profile(training_world, reward_profile)
    training_world.PROGRESS_WEIGHT = float(
        training_reward_config.progress_weight
    )
    if int(training_world.state_dim) != state_dim:
        raise ValueError(
            f"D3QN baseline requires a {state_dim}D observation, "
            f"got {training_world.state_dim}"
        )
    preflight = None
    if final:
        preflight = run_preflight(
            args.data_level,
            output_dir=run_dir / "preflight",
            order=order,
            outage_max_s=args.outage_max_s,
            total_steps=world_arguments["total_steps"],
            a2g_blind=a2g_blind,
            outage_probability_threshold=float(
                getattr(args, "outage_probability_threshold", 0.5)
            ),
            qos_enforcement=world_arguments["qos_enforcement"],
            protocol_mode=world_arguments["protocol_mode"],
            acceptance_radius_override_m=world_arguments["acceptance_radius_m"],
            arrival_mode=world_arguments["arrival_mode"],
        )
        if not preflight["success"] and not getattr(
            args, "allow_preflight_failure", False
        ):
            raise RuntimeError(
                "Full mission preflight failed; see preflight.json or pass "
                "--allow_preflight_failure to retain an explicitly infeasible run."
            )
    config.update(
        {
            "map_hashes": (
                preflight["map_hashes"] if preflight is not None
                else config["map_hashes"]
            ),
            "preflight_success": (
                bool(preflight["success"]) if preflight is not None else None
            ),
            "preflight_allowed_failure": bool(
                preflight is not None
                and getattr(args, "allow_preflight_failure", False)
                and not preflight["success"]
            ),
        }
    )
    (run_dir / "run_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if getattr(args, "preflight_only", False):
        return run_dir
    writer = SummaryWriter(run_dir / "logs")
    # World construction may alter NumPy's global RNG through legacy terrain code.
    np.random.seed(args.seed)
    random.seed(args.seed)

    agent = D3QNAgent(
        state_dim=state_dim,
        action_dim=len(codec),
        hidden_dim=args.net_width,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        batch_size=args.batch_size,
        target_update_interval=args.target_update_interval,
        gradient_clip=args.gradient_clip,
        seed=args.seed,
        device=getattr(args, "device", None),
        margin=margin,
    )
    agent.demo_weight = float(getattr(args, "demo_weight", 1.0))
    agent.demo_margin = float(getattr(args, "demo_margin", 0.8))
    agent.navigation_heading_limit_deg = float(
        getattr(args, "navigation_heading_limit_deg", 180.0)
    )
    agent.navigation_acceptance_radius_m = configured_acceptance_radius_m(args)
    replay = DiscreteReplayBuffer(
        state_dim, args.buffer, args.seed,
        demo_capacity=args.buffer, demo_fraction=demo_fraction,
    )
    context = _rollout_context(run_dir, config, state_dim)
    paths = checkpoint_paths(run_dir)
    paths["final"].parent.mkdir(parents=True, exist_ok=True)

    target_bearing_pretrain = None
    mapguide_navigation_pretrain = None
    pretrain_eval = None
    pretrain_updates = int(
        getattr(args, "target_bearing_pretrain_updates", 0)
    )
    if pretrain_updates > 0:
        if not final:
            raise ValueError("target-bearing pretraining requires final protocol")
        pretrain_samples = int(
            getattr(args, "target_bearing_pretrain_samples", 40000)
        )
        outage_weight = float(
            getattr(args, "target_bearing_outage_weight", 0.0)
        )
        if outage_weight > 0.0:
            pretrain_states, pretrain_actions = (
                make_discrete_navigation_dataset(
                    training_world,
                    codec,
                    samples=pretrain_samples,
                    seed=args.seed,
                    outage_weight=outage_weight,
                )
            )
        else:
            pretrain_states, pretrain_continuous_actions = (
                make_target_bearing_dataset(
                    training_world,
                    samples=pretrain_samples,
                    seed=args.seed,
                )
            )
            pretrain_actions = np.asarray(
                [
                    codec.encode(action)
                    for action in pretrain_continuous_actions
                ],
                dtype=np.int64,
            )
        target_bearing_pretrain = agent.pretrain_navigation(
            pretrain_states,
            pretrain_actions,
            updates=pretrain_updates,
            batch_size=args.batch_size,
        )
        dagger_iterations = int(
            getattr(args, "target_bearing_dagger_iterations", 0)
        )
        dagger_history = []
        for dagger_iteration in range(1, dagger_iterations + 1):
            with contextlib.redirect_stdout(io.StringIO()):
                correction_states, correction_actions = (
                    collect_discrete_dagger_dataset(
                        training_world,
                        codec,
                        lambda state: agent.select_action(
                            state,
                            epsilon=0.0,
                        ),
                        outage_weight=outage_weight,
                    )
                )
            pretrain_states = np.concatenate(
                (pretrain_states, correction_states),
                axis=0,
            )
            pretrain_actions = np.concatenate(
                (pretrain_actions, correction_actions),
                axis=0,
            )
            dagger_result = agent.pretrain_navigation(
                pretrain_states,
                pretrain_actions,
                updates=int(
                    getattr(args, "target_bearing_dagger_updates", 4000)
                ),
                batch_size=args.batch_size,
            )
            dagger_history.append(
                {
                    "iteration": dagger_iteration,
                    "correction_samples": int(len(correction_states)),
                    **dagger_result,
                }
            )
        target_bearing_pretrain["dagger"] = dagger_history
        anchor_states = pretrain_states
        anchor_actions = pretrain_actions
        mapguide_trajectories = int(
            getattr(
                args,
                "mapguide_navigation_pretrain_trajectories",
                0,
            )
        )
        mapguide_updates = int(
            getattr(args, "mapguide_navigation_pretrain_updates", 0)
        )
        if mapguide_trajectories > 0 and mapguide_updates > 0:
            safe_states, safe_actions, collection = (
                make_mapguide_discrete_dataset(
                    training_world,
                    codec,
                    trajectories=mapguide_trajectories,
                    seed=args.seed + 100,
                )
            )
            mapguide_navigation_pretrain = agent.pretrain_navigation(
                safe_states,
                safe_actions,
                updates=mapguide_updates,
                batch_size=args.batch_size,
            )
            mapguide_navigation_pretrain.update(collection)
            anchor_states = np.concatenate(
                (pretrain_states, safe_states),
                axis=0,
            )
            anchor_actions = np.concatenate(
                (pretrain_actions, safe_actions),
                axis=0,
            )
        agent.set_navigation_anchor(
            anchor_states,
            anchor_actions,
            float(getattr(args, "target_bearing_anchor_weight", 1.0)),
        )
        agent.save(
            paths["final"].parent / "d3qn_pretrained_navigation.pt",
            {
                "episode": 0,
                "target_bearing_pretraining": target_bearing_pretrain,
                "mapguide_navigation_pretraining": (
                    mapguide_navigation_pretrain
                ),
                "anchor_samples": int(len(anchor_states)),
            },
        )
        stored_config = json.loads(
            (run_dir / "run_config.json").read_text(encoding="utf-8")
        )
        stored_config["target_bearing_pretraining"] = target_bearing_pretrain
        stored_config["mapguide_navigation_pretraining"] = (
            mapguide_navigation_pretrain
        )
        stored_config["target_bearing_anchor_weight"] = (
            agent.navigation_anchor_weight
        )
        (run_dir / "run_config.json").write_text(
            json.dumps(stored_config, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    rewards = []
    episode_losses = []
    epsilons = []
    episode_guided = []
    eval_history = []
    eval_best = None
    best_policy_snapshot = None
    rollback_events = []
    best_reward = -float("inf")
    global_step = 0

    if target_bearing_pretrain is not None:
        numpy_state = np.random.get_state()
        python_state = random.getstate()
        try:
            evaluation_world = world_factory(**world_arguments)
        finally:
            np.random.set_state(numpy_state)
            random.setstate(python_state)
        apply_world_reward_profile(evaluation_world, reward_profile)
        pretrain_report = evaluator(agent, codec, context, evaluation_world)
        pretrain_eval = {"episode": 0, **pretrain_report}
        eval_history.append(pretrain_eval)
        # Keep the pretraining evaluation as provenance, but never let it
        # occupy eval_best or the best-policy snapshot used for rollback.
        metadata = {
            "episode": 0,
            "global_step": 0,
            "data_level": args.data_level,
            "target_bearing_pretraining": True,
        }
        agent.save(
            paths["final"].parent / "d3qn_pretrained_reference.pt",
            metadata,
        )
        (run_dir / "pretrained_navigation_eval.json").write_text(
            json.dumps(
                {
                    "training": target_bearing_pretrain,
                    "evaluation": pretrain_report,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (run_dir / "eval_history.json").write_text(
            json.dumps(
                {
                    "selection": config["model_selection"],
                    "best": eval_best,
                    "history": eval_history,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    action_repeat = (
        1 if final
        else max(1, int(getattr(args, "action_repeat", 1)))
    )
    n_step = max(1, int(getattr(args, "n_step", 1)))
    decision_gamma = float(args.gamma) ** action_repeat
    guide_box = {"guide": None}

    def guided_action_index(episode):
        del episode
        # Demonstrations are clean teacher trajectories. Agent exploration
        # noise applies only to actor-controlled episodes.
        return codec.encode(
            demonstration_action(
                training_world, guide_box["guide"], "mapguide"
            )
        )

    def run_episode(episode, guided_run, learning):
        nonlocal global_step
        state, step = training_world.reset()
        # A fresh guide per episode mirrors Train_SINR: whole demonstration
        # episodes avoid the guide silently repairing the agent's mistakes.
        if guided_run:
            guide_box["guide"] = (
                guide_factory(training_world, use_a2g=not a2g_blind)
                if guide_factory is MapGuide
                else guide_factory(training_world)
            )
        else:
            guide_box["guide"] = None
        assembler = NStepAssembler(n_step, decision_gamma)
        done = False
        episode_reward = 0.0
        losses = []
        epsilon = (
            epsilon_at_episode(
                episode,
                args.episodes,
                args.epsilon_start,
                args.epsilon_end,
                args.epsilon_decay_fraction,
            )
            if getattr(args, "epsilon_schedule", "step") == "episode"
            else epsilon_at_step(
                global_step,
                args.epsilon_start,
                args.epsilon_end,
                args.epsilon_decay_steps,
            )
        )
        while not done:
            epsilon = (
                epsilon_at_episode(
                    episode,
                    args.episodes,
                    args.epsilon_start,
                    args.epsilon_end,
                    args.epsilon_decay_fraction,
                )
                if getattr(args, "epsilon_schedule", "step") == "episode"
                else epsilon_at_step(
                    global_step,
                    args.epsilon_start,
                    args.epsilon_end,
                    args.epsilon_decay_steps,
                )
            )
            action_index = (
                guided_action_index(episode)
                if guided_run
                else select_navigation_action(
                    agent,
                    codec,
                    state,
                    epsilon=epsilon,
                    heading_limit_deg=float(
                        getattr(args, "navigation_heading_limit_deg", 180.0)
                    ),
                    acceptance_radius_m=configured_acceptance_radius_m(args),
                )
            )
            decision_state = state
            block_reward = 0.0
            for offset in range(action_repeat):
                previous_a2g_snr_db = getattr(
                    training_world,
                    "current_a2g_snr",
                    None,
                )
                if previous_a2g_snr_db is not None:
                    previous_a2g_snr_db = float(previous_a2g_snr_db)
                next_state, reward, done, step, _ = training_world.step_inside(
                    codec.decode(action_index), state, step
                )
                reward += apply_training_reward_shaping(
                    training_world,
                    training_reward_config,
                    previous_a2g_snr_db=previous_a2g_snr_db,
                )
                block_reward += (float(args.gamma) ** offset) * float(reward)
                episode_reward += float(reward)
                state = next_state
                global_step += 1
                if done:
                    break
            # Every episode ending is terminal for bootstrap, including QoS and timeout.
            for record in assembler.push(decision_state, action_index, block_reward, state, done):
                replay.add(record[0], record[1], record[2], record[3], record[4],
                           demo=guided_run, nstep=record[5:])
            if (learning and len(replay) >= max(args.train_start, args.batch_size)
                    and global_step % args.train_frequency == 0):
                losses.append(agent.learn(replay, demo=demo)["loss"])
        return episode_reward, losses, epsilon

    pretrain_episodes = int(getattr(args, "pretrain_demo_episodes", 0)) if guided_enabled else 0
    pretrain_updates = int(getattr(args, "pretrain_updates", 0)) if guided_enabled else 0
    if pretrain_episodes > 0:
        for pretrain_episode in range(1, pretrain_episodes + 1):
            run_episode(pretrain_episode, guided_run=True, learning=False)
        agent.bc_weight = bc_weight
        for _ in range(pretrain_updates):
            agent.learn(replay, demo=demo)  # online partition empty: demo-only batches
        global_step = 0  # epsilon schedule starts fresh for online interaction
        if target_bearing_pretrain is not None:
            numpy_state = np.random.get_state()
            python_state = random.getstate()
            try:
                evaluation_world = world_factory(**world_arguments)
            finally:
                np.random.set_state(numpy_state)
                random.setstate(python_state)
            apply_world_reward_profile(evaluation_world, reward_profile)
            combined_report = evaluator(
                agent,
                codec,
                context,
                evaluation_world,
            )
            combined_item = {"episode": 0, **combined_report}
            eval_history[0] = combined_item
            payload = json.loads(
                (run_dir / "pretrained_navigation_eval.json").read_text(
                    encoding="utf-8"
                )
            )
            payload["mapguide_pretraining"] = {
                "episodes": pretrain_episodes,
                "updates": pretrain_updates,
                "evaluation": combined_report,
            }
            (run_dir / "pretrained_navigation_eval.json").write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            (run_dir / "eval_history.json").write_text(
                json.dumps(
                    {
                        "selection": config["model_selection"],
                        "best": eval_best,
                        "history": eval_history,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

    for episode in range(1, args.episodes + 1):
        guide_probability = (
            linear_decay(guide_prob, episode - 1, guided_warmup, floor=guide_min_prob)
            if guided_enabled else 0.0
        )
        guided_run = bool(np.random.random() < guide_probability) if guided_enabled else False
        episode_guided.append(guided_run)
        agent.bc_weight = (
            linear_decay(bc_weight, episode - 1, bc_decay_episodes, floor=bc_min_weight)
            if guided_enabled else 0.0
        )
        episode_reward, losses, epsilon = run_episode(episode, guided_run, learning=True)

        rewards.append(episode_reward)
        episode_losses.append(float(np.mean(losses)) if losses else np.nan)
        epsilons.append(epsilon)
        moving_window = min(100, len(rewards))
        writer.add_scalar("episode/reward", episode_reward, episode)
        writer.add_scalar(
            "episode/reward_moving_average",
            float(np.mean(rewards[-moving_window:])),
            episode,
        )
        writer.add_scalar("episode/loss", episode_losses[-1], episode)
        writer.add_scalar("episode/epsilon", epsilon, episode)
        reward_summary = getattr(training_world, "reward_summary", None)
        if callable(reward_summary):
            log_reward_terms(writer, reward_summary(), episode)
        metadata = {"episode": episode, "global_step": global_step, "data_level": args.data_level}
        if episode_reward > best_reward:
            best_reward = episode_reward
            agent.save(paths["training_best"], metadata)
        if episode % args.checkpoint_interval == 0:
            agent.save(paths["final"].parent / f"d3qn_episode_{episode}.pt", metadata)

        if episode % args.eval_interval == 0 or episode == args.episodes:
            numpy_state = np.random.get_state()
            python_state = random.getstate()
            try:
                evaluation_world = world_factory(**world_arguments)
            finally:
                np.random.set_state(numpy_state)
                random.setstate(python_state)
            apply_world_reward_profile(evaluation_world, reward_profile)
            report = evaluator(agent, codec, context, evaluation_world)
            writer.add_scalar(
                "eval/success",
                float(report["success"]),
                episode,
            )
            writer.add_scalar(
                "eval/objective_s",
                float(report["task_time_s"])
                + float(report["transmission_delay_s"]),
                episode,
            )
            if "outage_time_s" in report:
                writer.add_scalar(
                    "eval/max_contiguous_outage_s",
                    float(report["outage_time_s"]),
                    episode,
                )
            item = {"episode": episode, **report}
            eval_history.append(item)
            current_selection_key = selection_key(report)
            new_best = (
                eval_best is None
                or current_selection_key < selection_key(eval_best)
            )
            if new_best:
                eval_best = item
                agent.save(paths["eval_best"], metadata)
                best_policy_snapshot = agent.snapshot_policy()
            elif (
                bool(getattr(args, "rollback_on_regression", False))
                and best_policy_snapshot is not None
                and current_selection_key > selection_key(eval_best)
            ):
                agent.restore_policy(best_policy_snapshot)
                rollback_events.append(
                    {
                        "episode": episode,
                        "restored_best_episode": eval_best["episode"],
                    }
                )
            (run_dir / "eval_history.json").write_text(
                json.dumps({"selection": config["model_selection"], "best": eval_best,
                            "history": eval_history}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

    agent.save(paths["final"], {"episode": args.episodes, "global_step": global_step,
                                "data_level": args.data_level})
    eval_episodes = np.asarray([item["episode"] for item in eval_history], dtype=int)
    eval_success = np.asarray([item["success"] for item in eval_history], dtype=bool)
    eval_objective = np.asarray(
        [item["task_time_s"] + item["transmission_delay_s"] for item in eval_history], dtype=float
    )
    np.savez(
        run_dir / "training_history.npz",
        episode_rewards=np.asarray(rewards, dtype=float),
        episode_losses=np.asarray(episode_losses, dtype=float),
        epsilons=np.asarray(epsilons, dtype=float),
        episode_guided=np.asarray(episode_guided, dtype=bool),
        eval_episodes=eval_episodes,
        eval_success=eval_success,
        eval_objective_s=eval_objective,
        rollback_event_episode=np.asarray(
            [item["episode"] for item in rollback_events],
            dtype=int,
        ),
        rollback_restored_episode=np.asarray(
            [item["restored_best_episode"] for item in rollback_events],
            dtype=int,
        ),
    )
    _write_training_plot(run_dir, rewards, episode_losses, epsilons)
    writer.close()
    return run_dir


def main():
    args = create_parser().parse_args()

    def make_demo(order, codec):
        if args.teacher != "astar":
            return None
        return d3qn_demo_pairs(args.data_level, order, codec)

    run_dir = run_training(args, demo_factory=make_demo)
    print(run_dir)


if __name__ == "__main__":
    main()
