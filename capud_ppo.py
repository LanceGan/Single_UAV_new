"""CAPUD-inspired PPO adapted to the frozen P3 UAV control protocol.

This module implements the load-bearing mechanisms retained from Oh et al.:
continuous PPO, communication-zone reward shaping, and communication-aware
adaptive exploration. The original CAPUD hybrid association action is not
reproduced here; that adaptation is disclosed in ``adaptation_metadata``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from PPO import PPOAgent


@dataclass(frozen=True)
class CAPUDAdaptationConfig:
    poor_sinr_db: float = 0.0
    good_sinr_db: float = 10.0
    poor_gate_probability: float = 0.10
    fair_gate_probability: float = 0.35
    good_gate_probability: float = 0.65
    poor_noise_scale: float = 0.20
    fair_noise_scale: float = 0.50
    good_noise_scale: float = 1.00
    speed_noise_mps: float = 0.5
    heading_noise_rad: float = 0.10
    zone_rewards: tuple[float, float, float] = (-0.02, 0.0, 0.02)
    progress_reward_weight: float = 0.02
    outage_penalty_weight: float = 0.05
    reward_scale: float = 1.0
    exploration_mode: str = "legacy_post_sample"
    policy_std_gain: float = 1.0

    def validate(self):
        if not self.poor_sinr_db < self.good_sinr_db:
            raise ValueError("poor_sinr_db must be below good_sinr_db")
        probabilities = (
            self.poor_gate_probability,
            self.fair_gate_probability,
            self.good_gate_probability,
        )
        if any(not 0.0 <= value <= 1.0 for value in probabilities):
            raise ValueError("gate probabilities must be in [0, 1]")
        if not 0.0 <= self.poor_noise_scale <= self.fair_noise_scale <= self.good_noise_scale:
            raise ValueError("noise scales must be nondecreasing")
        if min(
            self.speed_noise_mps,
            self.heading_noise_rad,
            self.progress_reward_weight,
            self.outage_penalty_weight,
        ) < 0.0:
            raise ValueError("noise and reward weights must be non-negative")
        if self.reward_scale < 0.0 or self.policy_std_gain < 0.0:
            raise ValueError(
                "reward_scale and policy_std_gain must be non-negative"
            )
        if len(self.zone_rewards) != 3:
            raise ValueError("zone_rewards must contain poor/fair/good values")
        if self.exploration_mode not in (
            "legacy_post_sample",
            "policy_std",
        ):
            raise ValueError(
                "exploration_mode must be 'legacy_post_sample' or 'policy_std'"
            )


def _config(config):
    result = CAPUDAdaptationConfig() if config is None else config
    if not isinstance(result, CAPUDAdaptationConfig):
        raise TypeError("config must be CAPUDAdaptationConfig")
    result.validate()
    return result


def sinr_zone(sinr_db: float, config: CAPUDAdaptationConfig | None = None) -> str:
    config = _config(config)
    value = float(sinr_db)
    if value < config.poor_sinr_db:
        return "poor"
    if value < config.good_sinr_db:
        return "fair"
    return "good"


def communication_auxiliary_reward(
    *,
    sinr_db: float,
    progress_m: float = 0.0,
    max_speed_mps: float = 20.0,
    delta_t_s: float = 0.1,
    outage_probability: float = 0.0,
    config: CAPUDAdaptationConfig | None = None,
) -> dict[str, float | str]:
    """Return P3-adapted CAPUD reward terms, separate from task reward."""
    config = _config(config)
    if max_speed_mps <= 0.0 or delta_t_s <= 0.0:
        raise ValueError("speed and time slot must be positive")
    zone = sinr_zone(sinr_db, config)
    zone_index = {"poor": 0, "fair": 1, "good": 2}[zone]
    full_speed_progress_m = max_speed_mps * delta_t_s
    normalized_progress = float(
        np.clip(progress_m / full_speed_progress_m, -1.0, 1.0)
    )
    probability = float(np.clip(outage_probability, 0.0, 1.0))
    scale = float(config.reward_scale)
    zone_term = float(config.zone_rewards[zone_index] * scale)
    progress_term = float(
        config.progress_reward_weight * normalized_progress * scale
    )
    outage_term = float(
        -config.outage_penalty_weight * probability * scale
    )
    return {
        "zone": zone,
        "zone_reward": zone_term,
        "progress_reward": progress_term,
        "outage_penalty": outage_term,
        "total": zone_term + progress_term + outage_term,
    }


def adaptive_exploration_profile(
    sinr_db: float,
    config: CAPUDAdaptationConfig | None = None,
) -> dict[str, float | str]:
    """Map channel quality to a bounded stochastic execution perturbation."""
    config = _config(config)
    zone = sinr_zone(sinr_db, config)
    probabilities = {
        "poor": config.poor_gate_probability,
        "fair": config.fair_gate_probability,
        "good": config.good_gate_probability,
    }
    scales = {
        "poor": config.poor_noise_scale,
        "fair": config.fair_noise_scale,
        "good": config.good_noise_scale,
    }
    return {
        "zone": zone,
        "gate_probability": float(probabilities[zone]),
        "noise_scale": float(scales[zone]),
    }


def adaptive_policy_std_profile(
    sinr_db: float,
    config: CAPUDAdaptationConfig | None = None,
) -> dict[str, float | str]:
    """Map channel quality to an on-policy Gaussian standard-deviation scale.

    This is the on-policy counterpart of post-sample execution perturbation:
    the same state-dependent standard deviation is used both when sampling the
    rollout action and when recomputing its PPO likelihood during updates.
    """
    config = _config(config)
    profile = adaptive_exploration_profile(sinr_db, config)
    multiplier = 1.0 + float(config.policy_std_gain) * float(
        profile["gate_probability"]
    ) * float(profile["noise_scale"])
    return {
        **profile,
        "std_multiplier": float(multiplier),
    }


def apply_adaptive_exploration(
    latent_action,
    *,
    sinr_db: float,
    rng: np.random.Generator,
    max_speed_mps: float,
    config: CAPUDAdaptationConfig | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Apply a bounded perturbation to the environment-facing action.

    PPO ratios remain defined on ``latent_action``; the returned executed action
    is the action passed to World after the communication-adaptive gate.
    """
    config = _config(config)
    latent = np.asarray(latent_action, dtype=float).reshape(2).copy()
    latent[0] = float(np.clip(latent[0], 0.0, max_speed_mps))
    latent[1] = float(
        math.atan2(math.sin(latent[1]), math.cos(latent[1]))
    )
    profile = adaptive_exploration_profile(sinr_db, config)
    applied = bool(float(rng.random()) < float(profile["gate_probability"]))
    executed = latent.copy()
    if applied:
        scale = float(profile["noise_scale"])
        executed += rng.normal(
            0.0,
            [config.speed_noise_mps * scale, config.heading_noise_rad * scale],
        )
        executed[0] = float(np.clip(executed[0], 0.0, max_speed_mps))
        executed[1] = math.atan2(math.sin(executed[1]), math.cos(executed[1]))
    return executed, {
        **profile,
        "applied": applied,
        "latent_action": latent.tolist(),
        "executed_action": executed.tolist(),
    }


def compute_gae(
    rewards,
    values,
    next_values,
    dones,
    *,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Standard GAE for a finite rollout segment."""
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    next_values = np.asarray(next_values, dtype=np.float32)
    dones = np.asarray(dones, dtype=np.float32)
    if not (
        rewards.shape == values.shape == next_values.shape == dones.shape
    ):
        raise ValueError("GAE arrays must have equal shapes")
    advantages = np.zeros_like(rewards)
    last = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        not_done = 1.0 - dones[index]
        delta = (
            rewards[index]
            + gamma * next_values[index] * not_done
            - values[index]
        )
        last = delta + gamma * gae_lambda * not_done * last
        advantages[index] = last
    return advantages + values, advantages


class CAPUDPPOAgent:
    """PPO with CAPUD-inspired communication adaptation for P3 final actions."""

    def __init__(
        self,
        *,
        state_dim,
        action_dim=2,
        max_action,
        net_width=256,
        gamma=0.999,
        gae_lambda=0.95,
        seed=1,
        device="cpu",
        action_order="final",
        adaptation=None,
        heading_representation="absolute",
        heading_residual_limit_rad=math.pi,
        navigation_speed_floor_mps=0.0,
        navigation_goal_radius_m=10.0,
        zero_heading_residual_init=True,
        initial_log_std=(-1.4, -1.5),
        log_std_min=(-5.0, -5.0),
    ):
        if action_order != "final":
            raise ValueError(
                "CAPUD P3 adaptation requires [speed, heading] final actions"
            )
        self.adaptation = _config(adaptation)
        self.seed = int(seed)
        self.max_speed_mps = float(max_action[0])
        self.navigation_speed_floor_mps = float(
            navigation_speed_floor_mps
        )
        self.navigation_goal_radius_m = float(navigation_goal_radius_m)
        self.rng = np.random.default_rng(self.seed)
        self.policy = PPOAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            max_action=max_action,
            net_width=net_width,
            gamma=gamma,
            gae_lambda=gae_lambda,
            seed=seed,
            device=device,
            action_order=action_order,
            heading_representation=heading_representation,
            heading_residual_limit_rad=heading_residual_limit_rad,
            navigation_speed_floor_mps=self.navigation_speed_floor_mps,
            navigation_goal_radius_m=self.navigation_goal_radius_m,
            zero_heading_residual_init=zero_heading_residual_init,
            initial_log_std=initial_log_std,
            log_std_min=log_std_min,
        )

    def _apply_navigation_speed_floor(self, state, action):
        executed = np.asarray(action, dtype=float).reshape(2).copy()
        target_distance_m = (
            math.hypot(float(state[2]), float(state[3])) * 2000.0
        )
        if (
            self.navigation_speed_floor_mps > 0.0
            and target_distance_m > self.navigation_goal_radius_m
        ):
            executed[0] = max(
                executed[0],
                self.navigation_speed_floor_mps,
            )
        return executed

    def sample_action(self, state, *, sinr_db=None, rng=None):
        """Sample a latent PPO action, then optionally perturb execution."""
        if (
            sinr_db is not None
            and self.adaptation.exploration_mode == "policy_std"
        ):
            profile = adaptive_policy_std_profile(
                sinr_db,
                self.adaptation,
            )
            latent, log_prob, value = self.policy.sample_action(
                state,
                policy_std_scale=float(profile["std_multiplier"]),
            )
            executed = latent.copy()
            return latent, executed, log_prob, value, {
                **profile,
                "mode": "policy_std",
                "applied": bool(profile["gate_probability"] > 0.0),
                "latent_action": latent.tolist(),
                "executed_action": executed.tolist(),
                "policy_std_scale": float(profile["std_multiplier"]),
            }

        latent, log_prob, value = self.policy.sample_action(state)
        if sinr_db is None:
            executed = self._apply_navigation_speed_floor(state, latent)
            return latent, executed, log_prob, value, {
                "mode": "disabled",
                "zone": "disabled",
                "applied": False,
                "latent_action": latent.tolist(),
                "executed_action": executed.tolist(),
                "gate_probability": 0.0,
                "noise_scale": 0.0,
                "policy_std_scale": 1.0,
            }
        executed, metadata = apply_adaptive_exploration(
            latent,
            sinr_db=float(sinr_db),
            rng=self.rng if rng is None else rng,
            max_speed_mps=self.max_speed_mps,
            config=self.adaptation,
        )
        executed = self._apply_navigation_speed_floor(state, executed)
        metadata = {
            **metadata,
            "mode": "legacy_post_sample",
            "executed_action": executed.tolist(),
            "policy_std_scale": 1.0,
        }
        return latent, executed, log_prob, value, metadata

    def deterministic_action(self, state):
        return self.policy.deterministic_action(state)

    def value_of(self, state):
        return self.policy.value_of(state)

    def evaluate_actions(
        self,
        states,
        latent_actions,
        policy_std_scales=None,
    ):
        return self.policy.evaluate_actions(
            states,
            latent_actions,
            policy_std_scales,
        )

    def update(self, **kwargs):
        return self.policy.update(**kwargs)

    def pretrain_actor(self, states, actions, **kwargs):
        return self.policy.pretrain_actor(states, actions, **kwargs)

    def set_navigation_anchor(self, states, actions, weight):
        return self.policy.set_navigation_anchor(states, actions, weight)

    def save_actor(self, checkpoint):
        self.policy.save_actor(checkpoint)

    def load_actor(self, checkpoint):
        state = torch.load(checkpoint, map_location=self.policy.device, weights_only=True)
        self.policy.actor.load_state_dict(state, strict=True)
        self.policy.actor.eval()

    @staticmethod
    def adaptation_metadata():
        return {
            "method": "CAPUD-inspired PPO (P3 adapted)",
            "source": "Oh et al., CAPUD",
            "retained": [
                "continuous PPO",
                "G2A SINR-zone auxiliary reward",
                "G2A communication-aware adaptive exploration",
                "latent-action PPO ratios",
            ],
            "adapted_away": [
                "hybrid/association action head",
                "three-dimensional displacement parameterization",
                "handover-specific reward terms absent from P3",
            ],
            "ppo_log_prob_scope": "tanh-squashed latent action",
            "execution_noise_scope": "environment transformation outside PPO ratio",
            "radio_map_access": "G2A outage/probability only; no A2G uplink map",
        }


__all__ = [
    "CAPUDAdaptationConfig",
    "CAPUDPPOAgent",
    "adaptive_exploration_profile",
    "apply_adaptive_exploration",
    "communication_auxiliary_reward",
    "compute_gae",
    "sinr_zone",
]
