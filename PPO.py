"""Minimal PPO agent for the bounded continuous UAV control problem."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import math

from td3_actor import Actor, FinalActor, TargetBearingResidualActor


class ValueNetwork(nn.Module):
    def __init__(self, state_dim: int, net_width: int = 256):
        super().__init__()
        self.l1 = nn.Linear(state_dim, net_width)
        self.l2 = nn.Linear(net_width, net_width)
        self.l3 = nn.Linear(net_width, net_width)
        self.l4 = nn.Linear(net_width, 1)

    def forward(self, state):
        value = F.relu(self.l1(state))
        value = F.relu(self.l2(value))
        value = F.relu(self.l3(value))
        return self.l4(value).squeeze(-1)


class PPOAgent:
    """Clipped-objective PPO with Gaussian exploration around a bounded actor."""

    def __init__(
        self,
        *,
        state_dim,
        action_dim,
        max_action,
        net_width=256,
        actor_lr=3e-4,
        critic_lr=1e-3,
        gamma=0.995,
        gae_lambda=0.95,
        clip_ratio=0.2,
        entropy_coef=0.01,
        value_coef=0.5,
        max_grad_norm=0.5,
        seed=1,
        device=None,
        action_order="legacy",
        heading_representation="absolute",
        heading_residual_limit_rad=math.pi,
        navigation_speed_floor_mps=0.0,
        navigation_goal_radius_m=10.0,
        zero_heading_residual_init=True,
        initial_log_std=(-1.4, -1.5),
        log_std_min=(-5.0, -5.0),
        sector_count=0,
        physical_noise_policy=False,
    ):
        if action_order not in ("legacy", "final"):
            raise ValueError("action_order must be 'legacy' or 'final'")
        if heading_representation not in ("absolute", "target_bearing_residual"):
            raise ValueError(
                "heading_representation must be 'absolute' or "
                "'target_bearing_residual'"
            )
        if action_order == "legacy" and heading_representation != "absolute":
            raise ValueError(
                "target_bearing_residual requires final action order"
            )
        self.sector_count = int(sector_count)
        self.physical_noise_policy = bool(physical_noise_policy)
        if self.sector_count < 0:
            raise ValueError("sector_count must be non-negative")
        if self.sector_count > 0 and not (
            action_order == "final"
            and heading_representation == "target_bearing_residual"
        ):
            raise ValueError(
                "discrete sector control requires final target-bearing "
                "residual actions"
            )
        heading_residual_limit_rad = float(heading_residual_limit_rad)
        if not 0.0 < heading_residual_limit_rad <= math.pi:
            raise ValueError("heading_residual_limit_rad must be in (0, pi]")
        self.action_order = action_order
        self.heading_representation = heading_representation
        self.heading_residual_limit_rad = heading_residual_limit_rad
        self.navigation_speed_floor_mps = float(
            navigation_speed_floor_mps
        )
        self.navigation_goal_radius_m = float(navigation_goal_radius_m)
        if (
            self.navigation_speed_floor_mps < 0.0
            or self.navigation_speed_floor_mps
            > float(torch.as_tensor(max_action).reshape(-1)[0])
        ):
            raise ValueError(
                "navigation_speed_floor_mps must be in [0, max speed]"
            )
        if self.navigation_goal_radius_m <= 0.0:
            raise ValueError("navigation_goal_radius_m must be positive")
        initial_log_std = tuple(float(value) for value in initial_log_std)
        log_std_min = tuple(float(value) for value in log_std_min)
        if len(initial_log_std) != 2 or len(log_std_min) != 2:
            raise ValueError("initial_log_std and log_std_min need two values")
        if any(value < -5.0 or value > 1.0 for value in initial_log_std):
            raise ValueError("initial_log_std values must be in [-5, 1]")
        if any(
            minimum < -5.0
            or minimum > initial
            for minimum, initial in zip(log_std_min, initial_log_std)
        ):
            raise ValueError(
                "log_std_min must be in [-5, 1] and no larger than initial_log_std"
            )
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.log_std_min = torch.tensor(
            log_std_min,
            dtype=torch.float32,
            device=self.device,
        )
        torch.manual_seed(seed)
        max_action = torch.as_tensor(max_action, dtype=torch.float32, device=self.device)
        self.max_action = max_action
        if action_order == "final":
            self.min_action = torch.tensor(
                [0.0, -max_action[1].item()], dtype=torch.float32, device=self.device
            )
        else:
            self.min_action = torch.tensor(
                [-max_action[0].item(), 0.0], dtype=torch.float32, device=self.device
            )
        if (
            action_order == "final"
            and heading_representation == "target_bearing_residual"
        ):
            self.actor = TargetBearingResidualActor(
                state_dim,
                net_width,
                max_action,
                heading_residual_limit_rad=heading_residual_limit_rad,
                navigation_speed_floor_mps=self.navigation_speed_floor_mps,
                navigation_goal_radius_m=self.navigation_goal_radius_m,
                zero_heading_residual_init=zero_heading_residual_init,
                sector_count=self.sector_count,
            ).to(self.device)
        else:
            actor_class = FinalActor if action_order == "final" else Actor
            if actor_class is FinalActor:
                self.actor = FinalActor(
                    state_dim,
                    action_dim,
                    net_width,
                    max_action,
                    navigation_speed_floor_mps=self.navigation_speed_floor_mps,
                    navigation_goal_radius_m=self.navigation_goal_radius_m,
                ).to(self.device)
            else:
                self.actor = actor_class(
                    state_dim,
                    action_dim,
                    net_width,
                    max_action,
                ).to(self.device)
        self.value = ValueNetwork(state_dim, net_width).to(self.device)
        self.log_std = nn.Parameter(
            torch.tensor(
                initial_log_std,
                dtype=torch.float32,
                device=self.device,
            )
        )
        # The first action component keeps physical scale; heading/distance noise
        # is deliberately smaller because those components use radians or a
        # bounded displacement.
        self.std_scale = torch.tensor(
            [1.0, 0.1],
            dtype=torch.float32,
            device=self.device,
        )
        self.actor_optimizer = torch.optim.Adam(
            [*self.actor.parameters(), self.log_std], lr=actor_lr
        )
        self.value_optimizer = torch.optim.Adam(self.value.parameters(), lr=critic_lr)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_ratio = float(clip_ratio)
        self.entropy_coef = float(entropy_coef)
        self.value_coef = float(value_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.action_dim = int(action_dim)
        self.navigation_anchor_weight = 0.0
        self.navigation_anchor_states = None
        self.navigation_anchor_actions = None
        self.navigation_anchor_loss = 0.0

    def set_navigation_anchor(self, states, actions, weight):
        self.navigation_anchor_weight = float(weight)
        if self.navigation_anchor_weight < 0.0:
            raise ValueError("navigation anchor weight must be non-negative")
        self.navigation_anchor_states = torch.as_tensor(
            states,
            dtype=torch.float32,
            device=self.device,
        )
        self.navigation_anchor_actions = torch.as_tensor(
            actions,
            dtype=torch.float32,
            device=self.device,
        )

    def _tensor_state(self, state):
        return torch.as_tensor(state, dtype=torch.float32, device=self.device).reshape(1, -1)

    def _raw_mean(self, states):
        hidden = torch.tanh(self.actor.l1(states))
        hidden = torch.tanh(self.actor.l2(hidden))
        hidden = torch.tanh(self.actor.l3(hidden))
        if self.heading_representation == "target_bearing_residual":
            return torch.cat(
                (
                    self.actor.speed_head(hidden),
                    self.actor.heading_residual_head(hidden),
                ),
                dim=1,
            )
        return self.actor.l4(hidden)

    def _sector_distribution(self, states):
        if self.sector_count <= 0:
            return None
        logits = self.actor.sector_logits(states)
        return torch.distributions.Categorical(logits=logits)

    def _bounded_action(self, raw, states=None):
        tanh_raw = torch.tanh(raw)
        if self.action_order == "final":
            speed = (tanh_raw[:, :1] + 1.0) * 0.5 * self.max_action[0]
            if (
                self.navigation_speed_floor_mps > 0.0
                and states is not None
            ):
                target_distance_m = (
                    torch.sqrt(
                        states[:, 2].square() + states[:, 3].square()
                    ).unsqueeze(1)
                    * 2000.0
                )
                speed = torch.where(
                    target_distance_m > self.navigation_goal_radius_m,
                    torch.maximum(
                        speed,
                        torch.as_tensor(
                            self.navigation_speed_floor_mps,
                            dtype=speed.dtype,
                            device=speed.device,
                        ),
                    ),
                    speed,
                )
            if self.heading_representation == "target_bearing_residual":
                if states is None:
                    raise ValueError(
                        "states are required for residual heading decoding"
                    )
                target_bearing = torch.atan2(
                    states[:, 3],
                    states[:, 2],
                ).unsqueeze(1)
                heading = (
                    target_bearing
                    + tanh_raw[:, 1:2]
                    * self.heading_residual_limit_rad
                )
                heading = torch.atan2(
                    torch.sin(heading),
                    torch.cos(heading),
                )
            else:
                heading = tanh_raw[:, 1:2] * self.max_action[1]
            return torch.cat((speed, heading), dim=1)
        heading = tanh_raw[:, :1] * self.max_action[0]
        distance = (tanh_raw[:, 1:2] + 1.0) * 0.5 * self.max_action[1]
        return torch.cat((heading, distance), dim=1)

    def _unbounded_action(self, action, states=None):
        action = torch.as_tensor(
            action, dtype=torch.float32, device=self.device
        )
        if self.action_order == "final":
            if self.heading_representation == "target_bearing_residual":
                if states is None:
                    raise ValueError(
                        "states are required for residual heading encoding"
                    )
                target_bearing = torch.atan2(states[:, 3], states[:, 2])
                heading = torch.atan2(
                    torch.sin(action[:, 1] - target_bearing),
                    torch.cos(action[:, 1] - target_bearing),
                )
                heading_normalized = (
                    heading / self.heading_residual_limit_rad
                )
            else:
                heading_normalized = action[:, 1] / self.max_action[1]
            normalized = torch.stack(
                (
                    action[:, 0] / self.max_action[0] * 2.0 - 1.0,
                    heading_normalized,
                ),
                dim=1,
            )
        else:
            normalized = torch.stack(
                (
                    action[:, 0] / self.max_action[0],
                    action[:, 1] / self.max_action[1] * 2.0 - 1.0,
                ),
                dim=1,
            )
        eps = 1e-6
        normalized = torch.clamp(normalized, -1.0 + eps, 1.0 - eps)
        return torch.atanh(normalized)

    def _transformed_log_prob(self, raw, distribution):
        tanh_raw = torch.tanh(raw)
        scale = (
            torch.stack(
                (
                    0.5 * self.max_action[0],
                    torch.as_tensor(
                        self.heading_residual_limit_rad,
                        dtype=torch.float32,
                        device=self.device,
                    )
                    if self.heading_representation
                    == "target_bearing_residual"
                    else self.max_action[1],
                )
            )
            if self.action_order == "final"
            else torch.stack((self.max_action[0], 0.5 * self.max_action[1]))
        )
        correction = torch.log(
            torch.clamp(1.0 - tanh_raw.pow(2), min=1e-6)
        ) + torch.log(scale)
        return (distribution.log_prob(raw) - correction).sum(dim=-1)

    def _distribution(self, states, policy_std_scales=None):
        raw_mean = self._raw_mean(states)
        std = (
            torch.exp(
                torch.maximum(
                    torch.clamp(self.log_std, -5.0, 1.0),
                    self.log_std_min,
                )
            )
            .expand_as(raw_mean)
            * self.std_scale
        )
        if policy_std_scales is not None:
            scales = torch.as_tensor(
                policy_std_scales,
                dtype=torch.float32,
                device=self.device,
            )
            if scales.ndim == 0:
                scales = scales.reshape(1, 1)
            elif scales.ndim == 1:
                scales = scales.reshape(-1, 1)
            elif scales.ndim != 2 or scales.shape[1] != 1:
                raise ValueError(
                    "policy_std_scales must be scalar, [N], or [N, 1]"
                )
            if (
                scales.shape[0] not in (1, raw_mean.shape[0])
                or not bool(torch.isfinite(scales).all())
                or bool((scales <= 0.0).any())
            ):
                raise ValueError(
                    "policy_std_scales must be positive finite values "
                    "matching the state batch"
                )
            std = std * scales
        return raw_mean, torch.distributions.Normal(raw_mean, std)

    def _behavior_cloning_loss(self, prediction, target):
        if self.action_order == "final":
            heading = (
                1.0 - torch.cos(prediction[:, 1:2] - target[:, 1:2])
            ).mean()
            speed = (
                (prediction[:, :1] - target[:, :1])
                / self.max_action[0]
            ).pow(2).mean()
        else:
            heading = (
                1.0 - torch.cos(prediction[:, :1] - target[:, :1])
            ).mean()
            distance = (
                (prediction[:, 1:2] - target[:, 1:2])
                / self.max_action[1]
            ).pow(2).mean()
        return heading + (speed if self.action_order == "final" else distance)

    def deterministic_action(self, state):
        with torch.no_grad():
            states = self._tensor_state(state)
            raw_mean = self._raw_mean(states)
            action = self._bounded_action(raw_mean, states)[0].cpu().numpy()
            if self.sector_count > 0:
                sector = int(
                    torch.argmax(
                        self.actor.sector_logits(states),
                        dim=-1,
                    )[0].item()
                )
                return np.concatenate((action, np.asarray([sector])))
            return action

    def value_of(self, state):
        with torch.no_grad():
            return float(self.value(self._tensor_state(state)).item())

    def sample_action(self, state, policy_std_scale=1.0):
        if self.sector_count > 0:
            action, sector, log_prob, value = (
                self.sample_action_with_sector(
                    state,
                    policy_std_scale=policy_std_scale,
                )
            )
            return (
                np.concatenate((action, np.asarray([sector], dtype=float))),
                log_prob,
                value,
            )
        with torch.no_grad():
            states = self._tensor_state(state)
            _, distribution = self._distribution(
                states,
                policy_std_scale,
            )
            raw = distribution.rsample()
            action = self._bounded_action(raw, states)
            log_prob = self._transformed_log_prob(raw, distribution)
            value = self.value(states)
        return (
            action[0].cpu().numpy(),
            float(log_prob.item()),
            float(value.item()),
        )

    def sample_action_with_sector(self, state, policy_std_scale=1.0):
        if self.sector_count <= 0:
            raise RuntimeError("agent does not define discrete sector actions")
        with torch.no_grad():
            states = self._tensor_state(state)
            _, distribution = self._distribution(
                states,
                policy_std_scale,
            )
            raw = distribution.rsample()
            action = self._bounded_action(raw, states)
            continuous_log_prob = self._transformed_log_prob(
                raw,
                distribution,
            )
            sector_distribution = self._sector_distribution(states)
            sector = sector_distribution.sample()
            log_prob = continuous_log_prob + sector_distribution.log_prob(
                sector
            )
            value = self.value(states)
        return (
            action[0].cpu().numpy(),
            int(sector[0].item()),
            float(log_prob.item()),
            float(value.item()),
        )

    def _scheduled_distribution(self, states, action_stds):
        mean = self._bounded_action(self._raw_mean(states), states)
        action_stds = torch.as_tensor(
            action_stds,
            dtype=torch.float32,
            device=self.device,
        )
        if action_stds.ndim == 1:
            action_stds = action_stds.reshape(1, 2)
        if action_stds.ndim != 2 or action_stds.shape[1] != 2:
            raise ValueError(
                "scheduled action_stds must have shape [2] or [N, 2]"
            )
        if action_stds.shape[0] == 1 and mean.shape[0] != 1:
            action_stds = action_stds.expand(mean.shape[0], -1)
        if action_stds.shape[0] != mean.shape[0]:
            raise ValueError(
                "one action standard deviation per state is required"
            )
        if (
            not bool(torch.isfinite(action_stds).all())
            or bool((action_stds <= 0.0).any())
        ):
            raise ValueError(
                "scheduled action standard deviations must be positive "
                "finite values"
            )
        return mean, torch.distributions.Normal(mean, action_stds)

    @staticmethod
    def _execute_scheduled_continuous_action(
        latent,
        max_action,
    ):
        speed = torch.clamp(latent[:, 0:1], 0.0, max_action[0])
        heading = torch.atan2(
            torch.sin(latent[:, 1:2]),
            torch.cos(latent[:, 1:2]),
        )
        return torch.cat((speed, heading), dim=1)

    def sample_scheduled_action(self, state, action_stds):
        if not self.physical_noise_policy:
            raise RuntimeError(
                "scheduled physical-noise sampling is not enabled"
            )
        with torch.no_grad():
            states = self._tensor_state(state)
            _, distribution = self._scheduled_distribution(
                states,
                action_stds,
            )
            latent = distribution.rsample()
            executed = self._execute_scheduled_continuous_action(
                latent,
                self.max_action,
            )
            log_prob = distribution.log_prob(latent).sum(dim=-1)
            value = self.value(states)
        return (
            latent[0].cpu().numpy(),
            executed[0].cpu().numpy(),
            float(log_prob.item()),
            float(value.item()),
        )

    def sample_scheduled_action_with_sector(self, state, action_stds):
        if not self.physical_noise_policy or self.sector_count <= 0:
            raise RuntimeError(
                "scheduled hybrid sampling requires scheduled physical "
                "noise and a discrete association head"
            )
        with torch.no_grad():
            states = self._tensor_state(state)
            _, distribution = self._scheduled_distribution(
                states,
                action_stds,
            )
            latent = distribution.rsample()
            executed = self._execute_scheduled_continuous_action(
                latent,
                self.max_action,
            )
            continuous_log_prob = distribution.log_prob(
                latent
            ).sum(dim=-1)
            sector_distribution = self._sector_distribution(states)
            sector = sector_distribution.sample()
            log_prob = continuous_log_prob + sector_distribution.log_prob(
                sector
            )
            value = self.value(states)
        return (
            latent[0].cpu().numpy(),
            executed[0].cpu().numpy(),
            int(sector[0].item()),
            float(log_prob.item()),
            float(value.item()),
        )

    def evaluate_scheduled_actions(
        self,
        states,
        latent_actions,
        action_stds,
        sector_actions=None,
    ):
        states = torch.as_tensor(
            states,
            dtype=torch.float32,
            device=self.device,
        )
        latent_actions = torch.as_tensor(
            latent_actions,
            dtype=torch.float32,
            device=self.device,
        )
        _, distribution = self._scheduled_distribution(
            states,
            action_stds,
        )
        log_prob = distribution.log_prob(latent_actions).sum(dim=-1)
        entropy = distribution.entropy().sum(dim=-1)
        if self.sector_count > 0:
            if sector_actions is None:
                raise ValueError(
                    "sector_actions are required for hybrid PPO evaluation"
                )
            sector_actions = torch.as_tensor(
                sector_actions,
                dtype=torch.long,
                device=self.device,
            ).reshape(-1)
            if sector_actions.shape[0] != states.shape[0]:
                raise ValueError(
                    "sector_actions must provide one value per state"
                )
            sector_distribution = self._sector_distribution(states)
            log_prob = log_prob + sector_distribution.log_prob(
                sector_actions
            )
            entropy = entropy + sector_distribution.entropy()
        return log_prob, entropy

    def evaluate_state_action(self, state, action):
        """Return the log probability and value of a supplied action."""
        with torch.no_grad():
            states = self._tensor_state(state)
            actions = torch.as_tensor(
                np.asarray(action, dtype=np.float32),
                device=self.device,
            ).reshape(1, -1)
            log_prob, _ = self.evaluate_actions(states, actions)
            value = self.value(states)
        return float(log_prob.item()), float(value.item())

    def evaluate_actions(
        self,
        states,
        actions,
        policy_std_scales=None,
        sector_actions=None,
    ):
        _, distribution = self._distribution(
            states,
            policy_std_scales,
        )
        continuous_actions = actions
        if self.sector_count > 0:
            if actions.ndim == 2 and actions.shape[1] == 3:
                if sector_actions is None:
                    sector_actions = actions[:, 2]
                continuous_actions = actions[:, :2]
            elif actions.ndim != 2 or actions.shape[1] != 2:
                raise ValueError(
                    "hybrid PPO actions must have two continuous components"
                )
            if sector_actions is None:
                raise ValueError(
                    "sector_actions are required for hybrid PPO evaluation"
                )
            sector_actions = torch.as_tensor(
                sector_actions,
                dtype=torch.long,
                device=self.device,
            ).reshape(-1)
            if sector_actions.shape[0] != states.shape[0]:
                raise ValueError(
                    "sector_actions must provide one value per state"
                )
        raw = self._unbounded_action(continuous_actions, states)
        log_prob = self._transformed_log_prob(raw, distribution)
        entropy = distribution.entropy().sum(dim=-1)
        if self.sector_count > 0:
            sector_distribution = self._sector_distribution(states)
            log_prob = log_prob + sector_distribution.log_prob(
                sector_actions
            )
            entropy = entropy + sector_distribution.entropy()
        return log_prob, entropy

    def update(
        self,
        *,
        states,
        actions,
        old_log_probs,
        returns,
        advantages,
        epochs=10,
        batch_size=256,
        demo=None,
        bc_weight=0.0,
        demo_fraction=0.25,
        policy_std_scales=None,
        sector_actions=None,
        physical_action_stds=None,
    ):
        states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        if self.sector_count > 0:
            if actions.ndim == 2 and actions.shape[1] == 3:
                if sector_actions is None:
                    sector_actions = actions[:, 2]
                actions = actions[:, :2]
            if sector_actions is None:
                raise ValueError(
                    "sector_actions are required for hybrid PPO updates"
                )
            sector_actions = torch.as_tensor(
                sector_actions,
                dtype=torch.long,
                device=self.device,
            ).reshape(-1)
            if sector_actions.shape[0] != states.shape[0]:
                raise ValueError(
                    "sector_actions must provide one value per transition"
                )
        if policy_std_scales is None:
            std_scales = None
        else:
            std_scales = torch.as_tensor(
                policy_std_scales,
                dtype=torch.float32,
                device=self.device,
            ).reshape(-1)
            if std_scales.shape[0] != states.shape[0]:
                raise ValueError(
                    "policy_std_scales must provide one value per transition"
                )
        if physical_action_stds is not None:
            physical_stds = torch.as_tensor(
                physical_action_stds,
                dtype=torch.float32,
                device=self.device,
            )
            if physical_stds.ndim != 2 or physical_stds.shape != (
                states.shape[0],
                2,
            ):
                raise ValueError(
                    "physical_action_stds must have shape [N, 2]"
                )
        else:
            physical_stds = None
        if self.physical_noise_policy and physical_stds is None:
            raise ValueError(
                "physical_action_stds are required for a physical-noise PPO"
            )
        demo_pair = None
        if demo is not None and bc_weight > 0:
            demo_states, demo_actions = demo
            demo_pair = (
                torch.as_tensor(demo_states, dtype=torch.float32, device=self.device),
                torch.as_tensor(demo_actions, dtype=torch.float32, device=self.device),
            )
            demo_batch = max(1, int(batch_size * float(demo_fraction)))
        old_log_probs = torch.as_tensor(old_log_probs, dtype=torch.float32, device=self.device)
        returns = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
        advantages = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        count = states.shape[0]
        indices = np.arange(count)
        policy_losses, value_losses, entropies = [], [], []
        anchor_losses = []

        for _ in range(int(epochs)):
            np.random.shuffle(indices)
            for start in range(0, count, int(batch_size)):
                batch = indices[start:start + int(batch_size)]
                batch_states = states[batch]
                batch_actions = actions[batch]
                batch_sector_actions = (
                    None
                    if sector_actions is None
                    else sector_actions[batch]
                )
                batch_old = old_log_probs[batch]
                batch_returns = returns[batch]
                batch_advantages = advantages[batch]

                batch_scales = (
                    None
                    if std_scales is None
                    else std_scales[batch].reshape(-1, 1)
                )
                if self.physical_noise_policy:
                    log_probs, entropy = self.evaluate_scheduled_actions(
                        batch_states,
                        batch_actions,
                        physical_stds[batch],
                        sector_actions=batch_sector_actions,
                    )
                else:
                    log_probs, entropy = self.evaluate_actions(
                        batch_states,
                        batch_actions,
                        batch_scales,
                        sector_actions=batch_sector_actions,
                    )
                ratio = torch.exp(log_probs - batch_old)
                unclipped = ratio * batch_advantages
                clipped = torch.clamp(
                    ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio
                ) * batch_advantages
                policy_loss = -torch.minimum(unclipped, clipped).mean()
                if demo_pair is not None:
                    demo_states, demo_actions = demo_pair
                    demo_idx = torch.randint(0, demo_states.shape[0], (demo_batch,), device=self.device)
                    pred = self.actor(demo_states[demo_idx])
                    bc_loss = self._behavior_cloning_loss(
                        pred,
                        demo_actions[demo_idx],
                    )
                    policy_loss = policy_loss + bc_weight * bc_loss
                anchor_loss_value = 0.0
                if (
                    self.navigation_anchor_weight > 0.0
                    and self.navigation_anchor_states is not None
                ):
                    anchor_count = min(
                        max(1, int(batch_size * 0.5)),
                        len(self.navigation_anchor_states),
                    )
                    anchor_indices = torch.randint(
                        0,
                        len(self.navigation_anchor_states),
                        (anchor_count,),
                        device=self.device,
                    )
                    anchor_prediction = self.actor(
                        self.navigation_anchor_states[anchor_indices]
                    )
                    anchor_loss = self._behavior_cloning_loss(
                        anchor_prediction,
                        self.navigation_anchor_actions[anchor_indices],
                    )
                    policy_loss = (
                        policy_loss
                        + self.navigation_anchor_weight * anchor_loss
                    )
                    anchor_loss_value = float(anchor_loss.detach())

                values = self.value(batch_states)
                value_loss = F.mse_loss(values, batch_returns)
                entropy_mean = entropy.mean()
                loss = (
                    policy_loss
                    + self.value_coef * value_loss
                    - self.entropy_coef * entropy_mean
                )

                self.actor_optimizer.zero_grad()
                self.value_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [*self.actor.parameters(), self.log_std], self.max_grad_norm
                )
                torch.nn.utils.clip_grad_norm_(
                    self.value.parameters(), self.max_grad_norm
                )
                self.actor_optimizer.step()
                self.value_optimizer.step()

                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float(entropy_mean.item()))
                anchor_losses.append(anchor_loss_value)

        self.navigation_anchor_loss = float(np.mean(anchor_losses))
        return {
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)),
            "navigation_anchor_loss": self.navigation_anchor_loss,
        }

    def pretrain_actor(self, states, actions, updates=5000, batch_size=256):
        if len(states) == 0 or int(updates) <= 0:
            return 0.0
        states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        losses = []
        for _ in range(int(updates)):
            indices = torch.randint(0, states.shape[0], (min(int(batch_size), states.shape[0]),))
            predicted = self.actor(states[indices])
            target = actions[indices]
            loss = self._behavior_cloning_loss(predicted, target)
            self.actor_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [*self.actor.parameters(), self.log_std], self.max_grad_norm
            )
            self.actor_optimizer.step()
            losses.append(float(loss.item()))
        return float(np.mean(losses))

    def save_actor(self, checkpoint):
        torch.save(self.actor.state_dict(), checkpoint)


def generalized_advantage_estimate(rewards, values, next_values, dones, gamma=0.995, lam=0.95):
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    next_values = np.asarray(next_values, dtype=np.float32)
    dones = np.asarray(dones, dtype=np.float32)
    advantages = np.zeros_like(rewards)
    last = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        not_done = 1.0 - dones[index]
        delta = rewards[index] + gamma * next_values[index] * not_done - values[index]
        last = delta + gamma * lam * not_done * last
        advantages[index] = last
    returns = advantages + values
    return returns, advantages
