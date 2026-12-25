"""Train the four ICC-style reward-curve algorithms in an isolated environment."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn

from D3QN import D3QNAgent, DiscreteReplayBuffer, NStepAssembler
from icc_reward_world import (
    ICC_ACCEPTANCE_RADIUS_M,
    ICC_DELTA_T_S,
    ICC_DISPLACEMENT_MAX_WORLD,
    ICC_HORIZON_STEPS,
    ICC_SPEED_MAX_MPS,
    ICC_STAY_PROGRESS_THRESHOLD_M,
    ICC_TRAIN_FREQUENCY,
    ICC_WARMUP_STEPS,
    ICCRewardWorld,
    ICCRewardWorldConfig,
)
from PPO import PPOAgent, generalized_advantage_estimate
from ReplayBuffer import ReplayBuffer
from simulation_protocol_v15 import PROTOCOL_V15
from TD3 import TD3


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = (
    ROOT / "journal_results" / "icc-reward-curves-v1"
)
ALGORITHMS = ("ca_td3", "td3", "d3qn", "ppo")
DISPLAY_NAMES = {
    "ca_td3": "CA-TD3",
    "td3": "TD3",
    "d3qn": "D3QN",
    "ppo": "PPO",
}

# Frozen traversal orders from the current formal v15 result bundle.
ORDERS = {
    "ca_td3": {
        "low": [1, 8, 6, 5, 3, 2, 7, 4],
        "medium": [1, 8, 6, 5, 4, 7, 2, 3],
        "high": [1, 8, 6, 5, 4, 7, 2, 3],
    },
    "td3": {
        "low": [2, 7, 3, 4, 5, 1, 6, 8],
        "medium": [4, 3, 7, 2, 5, 1, 6, 8],
        "high": [1, 6, 8, 5, 7, 2, 3, 4],
    },
    "d3qn": {
        "low": [1, 8, 6, 5, 2, 7, 3, 4],
        "medium": [1, 8, 6, 5, 2, 7, 3, 4],
        "high": [1, 8, 6, 5, 2, 7, 3, 4],
    },
    "ppo": {
        "low": [1, 2, 7, 3, 4, 5, 6, 8],
        "medium": [1, 2, 7, 3, 4, 5, 6, 8],
        "high": [1, 2, 7, 3, 4, 5, 6, 8],
    },
}

REWARD_ACCUMULATORS = (
    "progress_reward",
    "stay_penalty",
    "boundary_penalty",
    "uploaded_mb",
    "arrival_reward",
    "arrival_penalty",
    "completion_reward",
    "timeout_penalty",
)

ICC_DISCRETE_HEADING_COUNT = 8
ICC_DISCRETE_SPEEDS_MPS = (0.0, 12.5, 25.0, 37.5, 50.0)


class ICCLegacyActor(nn.Module):
    """Actor from the archived ICC implementation.

    The archived code applies ``tanh`` to the final layer and multiplies both
    dimensions by the action limits.  In particular, the raw displacement can
    be negative; clipping to ``[0, vmax*dt/100]`` happens only after training
    exploration noise is added.  The current v15 actor maps displacement
    directly to the non-negative interval, which is intentionally not used by
    this isolated ICC-style experiment.
    """

    def __init__(self, state_dim, action_dim, net_width, max_action):
        super().__init__()
        self.l1 = nn.Linear(state_dim, net_width)
        self.l2 = nn.Linear(net_width, net_width)
        self.l3 = nn.Linear(net_width, net_width)
        self.l4 = nn.Linear(net_width, action_dim)
        self.max_action = max_action

    def forward(self, state):
        hidden = torch.tanh(self.l1(state))
        hidden = torch.tanh(self.l2(hidden))
        hidden = torch.tanh(self.l3(hidden))
        return torch.tanh(self.l4(hidden)) * self.max_action


class ICCDiscreteActionCodec:
    """Hover plus eight absolute headings at four positive speed levels."""

    def __init__(self):
        headings = [
            math.atan2(
                math.sin(2.0 * math.pi * index / ICC_DISCRETE_HEADING_COUNT),
                math.cos(2.0 * math.pi * index / ICC_DISCRETE_HEADING_COUNT),
            )
            for index in range(ICC_DISCRETE_HEADING_COUNT)
        ]
        self._actions = np.asarray(
            [[0.0, 0.0]]
            + [
                [speed, heading]
                for speed in ICC_DISCRETE_SPEEDS_MPS[1:]
                for heading in headings
            ],
            dtype=np.float64,
        )

    def __len__(self):
        return len(self._actions)

    def decode(self, action_index):
        action_index = int(action_index)
        if action_index < 0 or action_index >= len(self):
            raise IndexError(
                f"action index {action_index} is outside [0, {len(self)})"
            )
        return self._actions[action_index].copy()


class ICCAdaptiveExploration:
    """Distance-aware adaptive exploration from the archived ICC trainer."""

    def __init__(
        self,
        *,
        initial_noise: float,
        min_noise: float,
        decay_rate: float = 0.9995,
        stagnation_threshold: int = 50,
        boost_factor: float = 1.5,
    ):
        if initial_noise < min_noise or min_noise <= 0.0:
            raise ValueError("exploration noise bounds are invalid")
        self.initial_noise = float(initial_noise)
        self.min_noise = float(min_noise)
        self.decay_rate = float(decay_rate)
        self.stagnation_threshold = int(stagnation_threshold)
        self.boost_factor = float(boost_factor)
        self.current_noise = self.initial_noise
        self.reward_history: list[float] = []
        self.stagnation_count = 0
        self.last_avg_reward = -float("inf")

    def noise_for_distance(self, distance_world: float) -> float:
        multiplier = min(3.0, 1.0 + 0.1 * float(distance_world))
        return float(min(3.0 * self.current_noise, self.current_noise * multiplier))

    def update(self, episode_reward: float) -> None:
        self.reward_history.append(float(episode_reward))
        if len(self.reward_history) >= self.stagnation_threshold:
            current_avg = float(
                np.mean(self.reward_history[-self.stagnation_threshold :])
            )
            if current_avg <= self.last_avg_reward + 1e-3:
                self.stagnation_count += 1
                if self.stagnation_count >= 3:
                    self.current_noise = min(
                        self.initial_noise,
                        self.current_noise * self.boost_factor,
                    )
                    self.stagnation_count = 0
            else:
                self.stagnation_count = 0
            self.last_avg_reward = current_avg
        self.current_noise = max(
            self.min_noise,
            self.current_noise * self.decay_rate,
        )


def _schedule(start: float, end: float, fraction: float, episode: int, episodes: int):
    decay_steps = max(1.0, float(episodes) * float(fraction))
    progress = min(1.0, max(0.0, float(episode - 1) / decay_steps))
    return float(start + (end - start) * progress)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _new_world(algorithm: str, level: str) -> ICCRewardWorld:
    config = ICCRewardWorldConfig(level=level)
    return ICCRewardWorld(
        ORDERS[algorithm][level],
        PROTOCOL_V15.payloads(level),
        config=config,
    )


def _common_run_config(args) -> dict:
    return {
        "schema_version": 1,
        "experiment": "icc-style-reward-curve",
        "algorithm": args.algorithm,
        "display_name": DISPLAY_NAMES[args.algorithm],
        "level": args.level,
        "order": ORDERS[args.algorithm][args.level],
        "payloads_mb": PROTOCOL_V15.payloads(args.level).tolist(),
        "episodes": int(args.episodes),
        "horizon_steps": int(ICC_HORIZON_STEPS),
        "delta_t_s": float(ICC_DELTA_T_S),
        "speed_max_mps": float(ICC_SPEED_MAX_MPS),
        "displacement_max_world": float(ICC_DISPLACEMENT_MAX_WORLD),
        "acceptance_radius_m": float(ICC_ACCEPTANCE_RADIUS_M),
        "state_dim": 5,
        "state_schema": (
            "icc-five-state: [uav_x, uav_y, target_x, target_y, "
            "pending_data_mb] in current 0..20 world coordinates"
        ),
        "action_schema": (
            "icc-absolute-action: [heading_rad in [-pi,pi], "
            "displacement_world in [0, vmax*dt/100]]"
        ),
        "td3_actor_parameterization": args.td3_actor_parameterization,
        "td3_exploration_strategy": args.td3_exploration_strategy,
        "seed": int(args.seed),
        "gamma": float(args.gamma),
        "device": args.device,
        "map_directory": str(Path(PROTOCOL_V15.map_directory).resolve()),
        "a2g_upload_model": "deterministic current-paper nominal map rate",
        "g2a_outage_reward_enabled": False,
        "qos_constraint_enabled": False,
        "reward_schema": {
            "progress": "100 * max(0, distance_before - distance_after)",
            "stay": (
                "-10 when abs(net target-distance progress) < 5 m; "
                "doubled while transmit is true"
            ),
            "boundary": (
                "reject whole out-of-bounds action and restore previous "
                "position; penalty = 100 * (exceed_x^2 + exceed_y^2)"
            ),
            "arrival": "+1000 if upload complete, otherwise -3 * remaining_mb",
            "completion": "+2000 + (horizon_steps - step)",
            "timeout": "-1000",
        },
        "timestep_adaptations": {
            "stay_threshold": (
                "archived ICC criterion: "
                "abs(distance_before - distance_after) < 0.05 world unit"
            ),
            "stay_progress_threshold_m": float(
                ICC_STAY_PROGRESS_THRESHOLD_M
            ),
            "upload": "min(data_size, a2g_rate_mb_s * delta_t_s)",
        },
    }


def _empty_episode_lists() -> dict[str, list]:
    return {
        "episode_rewards": [],
        "episode_steps": [],
        "episode_time_s": [],
        "episode_terminal": [],
        "episode_visited_points": [],
        "episode_uploaded_mb": [],
        "episode_boundary_violations": [],
        "episode_losses": [],
        "episode_exploration_heading": [],
        "episode_exploration_speed": [],
        **{name: [] for name in REWARD_ACCUMULATORS},
    }


def _append_episode(
    history: dict[str, list],
    *,
    world: ICCRewardWorld,
    episode_rewards: list[float],
    episode_terms: dict[str, float],
    losses: list[float],
    exploration_heading: float,
    exploration_speed: float,
    losses_available: bool = True,
) -> None:
    summary = world.episode_summary()
    history["episode_rewards"].append(float(sum(episode_rewards)))
    history["episode_steps"].append(int(summary["steps"]))
    history["episode_time_s"].append(float(summary["time_s"]))
    history["episode_terminal"].append(bool(summary["terminal"]))
    history["episode_visited_points"].append(
        int(summary["visited_inspection_points"])
    )
    history["episode_uploaded_mb"].append(float(summary["uploaded_total_mb"]))
    history["episode_boundary_violations"].append(
        int(summary["boundary_violations"])
    )
    history["episode_losses"].append(
        float(np.mean(losses))
        if losses_available and losses
        else float("nan")
    )
    history["episode_exploration_heading"].append(float(exploration_heading))
    history["episode_exploration_speed"].append(float(exploration_speed))
    for name in REWARD_ACCUMULATORS:
        history[name].append(float(episode_terms[name]))


def _record_terms(terms: dict[str, float], info: dict) -> None:
    terms["progress_reward"] += float(info["progress_reward"])
    terms["stay_penalty"] += float(info["stay_penalty"])
    terms["boundary_penalty"] += float(info["boundary_penalty"])
    terms["uploaded_mb"] += float(info["uploaded_mb"])
    terms["arrival_reward"] += float(info["arrival_reward"])
    terms["arrival_penalty"] += float(info["arrival_penalty"])
    terms["completion_reward"] += float(info["completion_reward"])
    terms["timeout_penalty"] += float(info["timeout_penalty"])


def _save_history(output_dir: Path, history: dict[str, list]) -> None:
    arrays = {
        name: np.asarray(values)
        for name, values in history.items()
    }
    np.savez_compressed(output_dir / "training_history.npz", **arrays)


def _td3_action(
    agent: TD3,
    state: np.ndarray,
    rng: np.random.Generator,
    *,
    strategy: str,
    adaptive_noise: float,
    displacement_noise_scale: float,
    epsilon: float,
    heading_sigma: float,
    speed_sigma_mps: float,
) -> tuple[np.ndarray, np.ndarray]:
    deterministic = np.asarray(agent.select_action(state), dtype=float)
    if strategy == "epsilon_greedy" and rng.random() < epsilon:
        noisy = np.asarray(
            [
                rng.uniform(-math.pi, math.pi),
                rng.uniform(0.0, ICC_DISPLACEMENT_MAX_WORLD),
            ],
            dtype=float,
        )
    elif strategy == "icc_adaptive":
        noise = rng.normal(
            0.0,
            adaptive_noise,
            size=2,
        )
        noise[1] *= float(displacement_noise_scale)
        noisy = deterministic + noise
    else:
        displacement_sigma = (
            speed_sigma_mps * ICC_DELTA_T_S / 100.0
        )
        noisy = deterministic + np.asarray(
            [
                rng.normal(0.0, heading_sigma),
                rng.normal(0.0, displacement_sigma),
            ]
        )
    action = np.clip(
        noisy,
        [-math.pi, 0.0],
        [math.pi, ICC_DISPLACEMENT_MAX_WORLD],
    ).astype(np.float32)
    return action, deterministic


def run_td3(args, output_dir: Path) -> dict:
    seed = int(args.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    world = _new_world(args.algorithm, args.level)
    tb_dir = output_dir / "tensorboard"
    tb_dir.mkdir(parents=True, exist_ok=True)
    agent = TD3(
        env_with_Dead=True,
        state_dim=5,
        action_dim=2,
        max_action=[math.pi, ICC_DISPLACEMENT_MAX_WORLD],
        train_path=str(tb_dir),
        gamma=float(args.gamma),
        net_width=int(args.net_width),
        a_lr=float(args.actor_lr),
        c_lr=float(args.critic_lr),
        Q_batchsize=int(args.batch_size),
        device=args.device,
        action_order="legacy",
        heading_representation="absolute",
        navigation_speed_floor_mps=0.0,
        boundary_heading_projection=False,
    )
    if args.td3_actor_parameterization == "icc_legacy":
        agent.actor = ICCLegacyActor(
            5,
            2,
            int(args.net_width),
            agent.max_action,
        ).to(agent.device)
        agent.actor_target = copy.deepcopy(agent.actor)
        agent.actor_optimizer = torch.optim.Adam(
            agent.actor.parameters(),
            lr=float(args.actor_lr),
        )
    replay = ReplayBuffer(
        state_dim=5,
        action_dim=2,
        max_size=int(args.replay_size),
        device=args.device,
    )
    history = _empty_episode_lists()
    global_step = 0
    explorer = ICCAdaptiveExploration(
        initial_noise=float(args.icc_exploration_start),
        min_noise=float(args.icc_exploration_min),
        decay_rate=float(args.icc_exploration_decay),
        stagnation_threshold=int(args.icc_stagnation_window),
        boost_factor=float(args.icc_stagnation_boost),
    )
    for episode in range(1, int(args.episodes) + 1):
        state = world.reset()
        episode_rewards: list[float] = []
        episode_terms = {name: 0.0 for name in REWARD_ACCUMULATORS}
        losses: list[float] = []
        heading_sigma = _schedule(
            args.heading_noise_start,
            args.heading_noise_end,
            args.noise_decay_fraction,
            episode,
            args.episodes,
        )
        speed_sigma = _schedule(
            args.speed_noise_start,
            args.speed_noise_end,
            args.noise_decay_fraction,
            episode,
            args.episodes,
        )
        if args.td3_exploration_strategy == "epsilon_greedy":
            current_exploration = _schedule(
                args.td3_epsilon_start,
                args.td3_epsilon_end,
                1.0,
                episode,
                args.episodes,
            )
        elif args.td3_exploration_strategy == "icc_adaptive":
            current_exploration = explorer.current_noise
        else:
            current_exploration = heading_sigma
        done = False
        while not done:
            if args.td3_exploration_strategy == "icc_adaptive":
                adaptive_noise = explorer.noise_for_distance(
                    float(np.linalg.norm(world.position - world.target))
                )
            else:
                adaptive_noise = 0.0
            action, _ = _td3_action(
                agent,
                state,
                rng,
                strategy=args.td3_exploration_strategy,
                adaptive_noise=adaptive_noise,
                displacement_noise_scale=float(
                    args.icc_displacement_noise_scale
                ),
                epsilon=current_exploration,
                heading_sigma=heading_sigma,
                speed_sigma_mps=speed_sigma,
            )
            next_state, reward, done, info = world.step(action)
            replay.add(
                state,
                action,
                reward,
                next_state,
                float(done),
            )
            state = next_state
            global_step += 1
            episode_rewards.append(float(reward))
            _record_terms(episode_terms, info)
            if (
                replay.total_size >= int(args.warmup_steps)
                and global_step % int(args.train_frequency) == 0
            ):
                agent.train(replay)
        _append_episode(
            history,
            world=world,
            episode_rewards=episode_rewards,
            episode_terms=episode_terms,
            losses=losses,
            exploration_heading=heading_sigma,
            exploration_speed=speed_sigma,
            losses_available=False,
        )
        if args.td3_exploration_strategy == "icc_adaptive":
            explorer.update(history["episode_rewards"][-1])
        if episode <= 5 or episode % 10 == 0 or episode == int(args.episodes):
            print(
                f"[{args.algorithm}] ep={episode}/{args.episodes} "
                f"reward={history['episode_rewards'][-1]:.2f} "
                f"steps={history['episode_steps'][-1]} "
                f"visited={history['episode_visited_points'][-1]} "
                f"complete={history['episode_terminal'][-1]}",
                flush=True,
            )
    checkpoint = output_dir / "actor_final.pth"
    torch.save(
        {
            "schema": "icc-reward-td3-v1",
            "state_dim": 5,
            "action_dim": 2,
            "actor_state_dict": agent.actor.state_dict(),
            "critic_state_dict": agent.q_critic.state_dict(),
            "metadata": {
                "algorithm": args.algorithm,
                "level": args.level,
                "order": ORDERS[args.algorithm][args.level],
                "global_steps": global_step,
                "actor_parameterization": args.td3_actor_parameterization,
                "exploration_strategy": args.td3_exploration_strategy,
            },
        },
        checkpoint,
    )
    _save_history(output_dir, history)
    return history


def _d3qn_env_action(codec: ICCDiscreteActionCodec, index: int) -> np.ndarray:
    speed_mps, heading = codec.decode(index)
    displacement = float(speed_mps) * ICC_DELTA_T_S / 100.0
    return np.asarray([float(heading), displacement], dtype=np.float32)


def run_d3qn(args, output_dir: Path) -> dict:
    seed = int(args.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    world = _new_world(args.algorithm, args.level)
    codec = ICCDiscreteActionCodec()
    agent = D3QNAgent(
        state_dim=5,
        action_dim=len(codec),
        hidden_dim=int(args.net_width),
        learning_rate=float(args.d3qn_lr),
        gamma=float(args.gamma),
        batch_size=int(args.batch_size),
        target_update_interval=int(args.target_update_interval),
        seed=seed,
        device=args.device,
    )
    agent.n_step_weight = 0.0
    replay = DiscreteReplayBuffer(
        state_dim=5,
        capacity=int(args.replay_size),
        seed=seed,
        demo_capacity=1,
        demo_fraction=0.0,
    )
    assembler = NStepAssembler(1, float(args.gamma))
    history = _empty_episode_lists()
    global_step = 0
    for episode in range(1, int(args.episodes) + 1):
        state = world.reset()
        episode_rewards: list[float] = []
        episode_terms = {name: 0.0 for name in REWARD_ACCUMULATORS}
        losses: list[float] = []
        epsilon = _schedule(
            args.epsilon_start,
            args.epsilon_end,
            args.epsilon_decay_fraction,
            episode,
            args.episodes,
        )
        done = False
        while not done:
            action_index = agent.select_action(state, epsilon=epsilon)
            action = _d3qn_env_action(codec, action_index)
            next_state, reward, done, info = world.step(action)
            for record in assembler.push(
                state,
                action_index,
                reward,
                next_state,
                done,
            ):
                (
                    record_state,
                    record_action,
                    record_reward,
                    record_next,
                    record_done,
                    nstep_reward,
                    nstep_next,
                    nstep_done,
                    nstep_gamma,
                ) = record
                replay.add(
                    record_state,
                    record_action,
                    record_reward,
                    record_next,
                    record_done,
                    nstep=(
                        nstep_reward,
                        nstep_next,
                        nstep_done,
                        nstep_gamma,
                    ),
                )
            state = next_state
            global_step += 1
            episode_rewards.append(float(reward))
            _record_terms(episode_terms, info)
            if (
                len(replay) >= int(args.batch_size)
                and global_step >= int(args.warmup_steps)
                and global_step % int(args.train_frequency) == 0
            ):
                loss = agent.learn(replay)
                losses.append(float(loss["loss"]))
        _append_episode(
            history,
            world=world,
            episode_rewards=episode_rewards,
            episode_terms=episode_terms,
            losses=losses,
            exploration_heading=float("nan"),
            exploration_speed=float("nan"),
        )
        if episode <= 5 or episode % 10 == 0 or episode == int(args.episodes):
            print(
                f"[d3qn] ep={episode}/{args.episodes} "
                f"reward={history['episode_rewards'][-1]:.2f} "
                f"steps={history['episode_steps'][-1]} "
                f"visited={history['episode_visited_points'][-1]} "
                f"complete={history['episode_terminal'][-1]} eps={epsilon:.3f}",
                flush=True,
            )
    agent.save(
        output_dir / "agent_final.pt",
        metadata={
            "algorithm": args.algorithm,
            "level": args.level,
            "order": ORDERS[args.algorithm][args.level],
            "global_steps": global_step,
        },
    )
    _save_history(output_dir, history)
    return history


def run_ppo(args, output_dir: Path) -> dict:
    seed = int(args.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    world = _new_world(args.algorithm, args.level)
    agent = PPOAgent(
        state_dim=5,
        action_dim=2,
        max_action=[math.pi, ICC_DISPLACEMENT_MAX_WORLD],
        net_width=int(args.net_width),
        actor_lr=float(args.ppo_actor_lr),
        critic_lr=float(args.critic_lr),
        gamma=float(args.gamma),
        gae_lambda=float(args.gae_lambda),
        clip_ratio=float(args.clip_ratio),
        entropy_coef=float(args.entropy_coef),
        value_coef=0.5,
        max_grad_norm=0.5,
        seed=seed,
        device=args.device,
        action_order="legacy",
        heading_representation="absolute",
        initial_log_std=(float(args.ppo_log_std_heading), float(args.ppo_log_std_distance)),
        log_std_min=(-5.0, -5.0),
        physical_noise_policy=False,
    )
    history = _empty_episode_lists()
    rollout_states = []
    rollout_actions = []
    rollout_log_probs = []
    rollout_rewards = []
    rollout_values = []
    rollout_next_values = []
    rollout_dones = []
    pending_episode: dict | None = None
    losses: list[float] = []
    global_step = 0

    def flush_rollout() -> None:
        nonlocal rollout_states, rollout_actions, rollout_log_probs
        nonlocal rollout_rewards, rollout_values, rollout_next_values, rollout_dones
        if not rollout_states:
            return
        returns, advantages = generalized_advantage_estimate(
            rollout_rewards,
            rollout_values,
            rollout_next_values,
            rollout_dones,
            gamma=float(args.gamma),
            lam=float(args.gae_lambda),
        )
        metrics = agent.update(
            states=np.asarray(rollout_states, dtype=np.float32),
            actions=np.asarray(rollout_actions, dtype=np.float32),
            old_log_probs=np.asarray(rollout_log_probs, dtype=np.float32),
            returns=returns,
            advantages=advantages,
            epochs=int(args.ppo_epochs),
            batch_size=int(args.batch_size),
            demo=None,
            bc_weight=0.0,
        )
        losses.append(
            float(metrics["policy_loss"]) + float(metrics["value_loss"])
        )
        rollout_states = []
        rollout_actions = []
        rollout_log_probs = []
        rollout_rewards = []
        rollout_values = []
        rollout_next_values = []
        rollout_dones = []

    for episode in range(1, int(args.episodes) + 1):
        state = world.reset()
        pending_episode = {
            "rewards": [],
            "terms": {name: 0.0 for name in REWARD_ACCUMULATORS},
            "losses": [],
        }
        done = False
        while not done:
            action, log_prob, value = agent.sample_action(state)
            action = np.clip(
                np.asarray(action, dtype=np.float32),
                np.asarray([-math.pi, 0.0], dtype=np.float32),
                np.asarray(
                    [math.pi, ICC_DISPLACEMENT_MAX_WORLD],
                    dtype=np.float32,
                ),
            )
            next_state, reward, done, info = world.step(action)
            next_value = 0.0 if done else agent.value_of(next_state)
            rollout_states.append(np.asarray(state, dtype=np.float32))
            rollout_actions.append(np.asarray(action, dtype=np.float32))
            rollout_log_probs.append(float(log_prob))
            rollout_rewards.append(float(reward))
            rollout_values.append(float(value))
            rollout_next_values.append(float(next_value))
            rollout_dones.append(float(done))
            pending_episode["rewards"].append(float(reward))
            _record_terms(pending_episode["terms"], info)
            state = next_state
            global_step += 1
            if len(rollout_states) >= int(args.ppo_rollout_steps):
                before = len(losses)
                flush_rollout()
                pending_episode["losses"].extend(losses[before:])
        _append_episode(
            history,
            world=world,
            episode_rewards=pending_episode["rewards"],
            episode_terms=pending_episode["terms"],
            losses=pending_episode["losses"],
            exploration_heading=float(
                torch.exp(agent.log_std[0]).detach().cpu()
                * math.pi
            ),
            exploration_speed=float(
                torch.exp(agent.log_std[1]).detach().cpu()
            ),
        )
        if episode <= 5 or episode % 10 == 0 or episode == int(args.episodes):
            print(
                f"[ppo] ep={episode}/{args.episodes} "
                f"reward={history['episode_rewards'][-1]:.2f} "
                f"steps={history['episode_steps'][-1]} "
                f"visited={history['episode_visited_points'][-1]} "
                f"complete={history['episode_terminal'][-1]}",
                flush=True,
            )
    if rollout_states:
        before = len(losses)
        flush_rollout()
        if pending_episode is not None:
            pending_episode["losses"].extend(losses[before:])
            history["episode_losses"][-1] = float(np.mean(pending_episode["losses"]))
    torch.save(
        {
            "schema": "icc-reward-ppo-v1",
            "state_dim": 5,
            "action_dim": 2,
            "actor_state_dict": agent.actor.state_dict(),
            "value_state_dict": agent.value.state_dict(),
            "log_std": agent.log_std.detach().cpu(),
            "metadata": {
                "algorithm": "ppo",
                "level": args.level,
                "order": ORDERS[args.algorithm][args.level],
                "global_steps": global_step,
            },
        },
        output_dir / "agent_final.pt",
    )
    _save_history(output_dir, history)
    return history


def run_algorithm(args, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    config = _common_run_config(args)
    config.update(
        {
            "algorithm_parameters": _algorithm_parameters(args),
            "warmup_steps": int(args.warmup_steps),
            "train_frequency": int(args.train_frequency),
            "network_width": int(args.net_width),
            "batch_size": int(args.batch_size),
            "actor_lr": float(
                args.actor_lr
                if args.algorithm in ("ca_td3", "td3")
                else args.d3qn_lr
                if args.algorithm == "d3qn"
                else args.ppo_actor_lr
            ),
            "critic_lr": float(args.critic_lr),
            "loss_curve_policy": (
                "mean of training-update losses recorded in each episode; "
                "empty episodes store NaN; TD3 loss arrays are not captured "
                "by the reused trainer and store NaN"
            ),
        }
    )
    _write_json(output_dir / "run_config.json", config)
    started = time.time()
    if args.algorithm in ("ca_td3", "td3"):
        history = run_td3(args, output_dir)
    elif args.algorithm == "d3qn":
        history = run_d3qn(args, output_dir)
    elif args.algorithm == "ppo":
        history = run_ppo(args, output_dir)
    else:
        raise ValueError(args.algorithm)
    config["elapsed_s"] = time.time() - started
    _write_json(output_dir / "run_config.json", config)
    return history


def _algorithm_parameters(args) -> dict:
    if args.algorithm in ("ca_td3", "td3"):
        return {
            "type": "TD3",
            "action_order": "legacy ICC [heading, displacement]",
            "heading_representation": "absolute",
            "exploration_strategy": args.td3_exploration_strategy,
            "icc_exploration_strategy": args.td3_exploration_strategy,
            "icc_exploration_start": float(args.icc_exploration_start),
            "icc_exploration_min": float(args.icc_exploration_min),
            "icc_exploration_decay": float(args.icc_exploration_decay),
            "icc_exploration_displacement_noise_scale": float(
                args.icc_displacement_noise_scale
            ),
            "icc_distance_multiplier": "1 + 0.1*distance_world, capped at 3x",
            "icc_stagnation_window": int(args.icc_stagnation_window),
            "icc_stagnation_boost": float(args.icc_stagnation_boost),
            "td3_epsilon_start": float(args.td3_epsilon_start),
            "td3_epsilon_end": float(args.td3_epsilon_end),
            "actor_parameterization": args.td3_actor_parameterization,
            "heading_noise_start_rad": float(args.heading_noise_start),
            "heading_noise_end_rad": float(args.heading_noise_end),
            "speed_noise_start_mps": float(args.speed_noise_start),
            "speed_noise_end_mps": float(args.speed_noise_end),
            "noise_decay_fraction": float(args.noise_decay_fraction),
            "actor_update_frequency": 1,
        }
    if args.algorithm == "d3qn":
        return {
            "type": "Dueling Double DQN",
            "action_count": 33,
            "action_schema": (
                "hover + 8 absolute headings at 12.5, 25, 37.5 and 50 m/s; "
                "converted to [heading, speed*dt/100]"
            ),
            "epsilon_start": float(args.epsilon_start),
            "epsilon_end": float(args.epsilon_end),
            "epsilon_decay_fraction": float(args.epsilon_decay_fraction),
            "learning_rate": float(args.d3qn_lr),
            "target_update_interval": int(args.target_update_interval),
            "n_step": 1,
            "n_step_weight": 0.0,
        }
    return {
        "type": "PPO",
        "action_order": "legacy ICC [heading, displacement]",
        "heading_representation": "absolute",
        "actor_lr": float(args.ppo_actor_lr),
        "gae_lambda": float(args.gae_lambda),
        "clip_ratio": float(args.clip_ratio),
        "entropy_coef": float(args.entropy_coef),
        "rollout_steps": int(args.ppo_rollout_steps),
        "epochs": int(args.ppo_epochs),
        "initial_log_std_heading": float(args.ppo_log_std_heading),
        "initial_log_std_distance": float(args.ppo_log_std_distance),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=ALGORITHMS, required=True)
    parser.add_argument(
        "--level",
        choices=("low", "medium", "high"),
        default="medium",
    )
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output_root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--net_width", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--replay_size", type=int, default=200_000)
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=ICC_WARMUP_STEPS,
    )
    parser.add_argument(
        "--train_frequency",
        type=int,
        default=ICC_TRAIN_FREQUENCY,
    )
    parser.add_argument("--actor_lr", type=float, default=1e-4)
    parser.add_argument("--critic_lr", type=float, default=1e-3)
    parser.add_argument(
        "--td3_actor_parameterization",
        choices=("icc_legacy", "current_nonnegative"),
        default="icc_legacy",
    )
    parser.add_argument(
        "--td3_exploration_strategy",
        choices=("icc_adaptive", "gaussian", "epsilon_greedy"),
        default="icc_adaptive",
    )
    parser.add_argument("--icc_exploration_start", type=float, default=0.7)
    parser.add_argument("--icc_exploration_min", type=float, default=0.2)
    parser.add_argument("--icc_exploration_decay", type=float, default=0.9995)
    parser.add_argument(
        "--icc_displacement_noise_scale",
        type=float,
        default=ICC_DISPLACEMENT_MAX_WORLD / 0.25,
        help=(
            "Preserve the archived ICC displacement-noise/action-max ratio "
            "when dt and vmax change."
        ),
    )
    parser.add_argument("--icc_stagnation_window", type=int, default=50)
    parser.add_argument("--icc_stagnation_boost", type=float, default=1.5)
    parser.add_argument("--td3_epsilon_start", type=float, default=0.7)
    parser.add_argument("--td3_epsilon_end", type=float, default=0.2)
    parser.add_argument("--heading_noise_start", type=float, default=0.35)
    parser.add_argument("--heading_noise_end", type=float, default=0.15)
    parser.add_argument("--speed_noise_start", type=float, default=1.5)
    parser.add_argument("--speed_noise_end", type=float, default=0.75)
    parser.add_argument("--noise_decay_fraction", type=float, default=0.65)
    parser.add_argument("--epsilon_start", type=float, default=1.0)
    parser.add_argument("--epsilon_end", type=float, default=0.15)
    parser.add_argument("--epsilon_decay_fraction", type=float, default=0.65)
    parser.add_argument("--d3qn_lr", type=float, default=1e-4)
    parser.add_argument("--target_update_interval", type=int, default=1_000)
    parser.add_argument("--ppo_actor_lr", type=float, default=3e-4)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--clip_ratio", type=float, default=0.2)
    parser.add_argument("--entropy_coef", type=float, default=0.01)
    parser.add_argument("--ppo_rollout_steps", type=int, default=1_024)
    parser.add_argument("--ppo_epochs", type=int, default=10)
    parser.add_argument("--ppo_log_std_heading", type=float, default=-0.7)
    parser.add_argument("--ppo_log_std_distance", type=float, default=-0.5)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    torch.set_num_threads(1)
    output_dir = Path(args.output_root) / args.algorithm / args.level
    run_algorithm(args, output_dir)


if __name__ == "__main__":
    main()
