"""TD3 actor network without device initialization side effects."""

import math

import torch
import torch.nn as nn

from simulation_protocol import PROTOCOL


def project_boundary_safe_action(
    state,
    action,
    *,
    enabled,
    margin_m=0.0,
    area_m=PROTOCOL.area_m,
    delta_t_s=PROTOCOL.delta_t_s,
):
    """Project an unsafe final-format action toward the current target.

    Final-protocol states contain normalized absolute position in columns 0:2
    and the target offset in columns 2:4. Both the current position and target
    lie inside the rectangular operating area, so the target-bearing heading is
    always a safe fallback. The projection activates only when the commanded
    step would enter the configured boundary margin.
    """
    if not enabled:
        return action
    if state.shape[-1] < 4 or action.shape[-1] != 2:
        raise ValueError(
            "boundary projection requires state[:, 2:4] and [speed, heading]"
        )
    margin_m = float(margin_m)
    if margin_m < 0.0:
        raise ValueError("boundary_guard_margin_m must be non-negative")
    if area_m <= 0.0 or delta_t_s <= 0.0:
        raise ValueError("boundary projection area and delta_t must be positive")

    speed = action[..., 0]
    heading = action[..., 1]
    step_norm = speed * float(delta_t_s) / float(area_m)
    # Include a numerical inward guard so an exactly tangent projected step
    # cannot be counted as outside because of floating-point round-off.
    margin_norm = max(margin_m / float(area_m), 1e-5)
    next_x = state[..., 0] + step_norm * torch.cos(heading)
    next_y = state[..., 1] + step_norm * torch.sin(heading)
    unsafe = (
        (next_x < margin_norm)
        | (next_x > 1.0 - margin_norm)
        | (next_y < margin_norm)
        | (next_y > 1.0 - margin_norm)
    )
    target_heading = torch.atan2(state[..., 3], state[..., 2])
    safe_heading = torch.where(unsafe, target_heading, heading)
    return torch.stack((speed, safe_heading), dim=-1)


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, net_width, maxaction):
        super().__init__()
        self.l1 = nn.Linear(state_dim, net_width)
        self.l2 = nn.Linear(net_width, net_width)
        self.l3 = nn.Linear(net_width, net_width)
        self.l4 = nn.Linear(net_width, action_dim)
        self.maxaction = maxaction

    def forward(self, state):
        action = torch.tanh(self.l1(state))
        action = torch.tanh(self.l2(action))
        action = torch.tanh(self.l3(action))
        raw = torch.tanh(self.l4(action))
        angle = raw[:, :1] * self.maxaction[0]
        distance = (raw[:, 1:2] + 1.0) * 0.5 * self.maxaction[1]
        return torch.cat([angle, distance], dim=1)


class FinalActor(nn.Module):
    """Actor whose output order is the paper-defined ``[speed, heading]``."""

    def __init__(
        self,
        state_dim,
        action_dim,
        net_width,
        maxaction,
        navigation_speed_floor_mps=0.0,
        navigation_goal_radius_m=10.0,
    ):
        super().__init__()
        self.l1 = nn.Linear(state_dim, net_width)
        self.l2 = nn.Linear(net_width, net_width)
        self.l3 = nn.Linear(net_width, net_width)
        self.l4 = nn.Linear(net_width, action_dim)
        self.maxaction = maxaction
        self.navigation_speed_floor_mps = float(
            navigation_speed_floor_mps
        )
        self.navigation_goal_radius_m = float(navigation_goal_radius_m)
        if not 0.0 <= self.navigation_speed_floor_mps <= float(maxaction[0]):
            raise ValueError(
                "navigation_speed_floor_mps must be in [0, max speed]"
            )
        if self.navigation_goal_radius_m <= 0.0:
            raise ValueError("navigation_goal_radius_m must be positive")

    def forward(self, state):
        action = torch.tanh(self.l1(state))
        action = torch.tanh(self.l2(action))
        action = torch.tanh(self.l3(action))
        raw = torch.tanh(self.l4(action))
        speed = (raw[:, :1] + 1.0) * 0.5 * self.maxaction[0]
        heading = raw[:, 1:2] * self.maxaction[1]
        if self.navigation_speed_floor_mps > 0.0:
            target_distance_m = (
                torch.sqrt(
                    state[:, 2].square() + state[:, 3].square()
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
        return torch.cat([speed, heading], dim=1)


class TargetBearingResidualActor(nn.Module):
    """Final-protocol actor with an absolute-action output.

    The heading is parameterized as target bearing plus a learned residual, but
    the returned action remains the paper-defined ``[speed_mps, heading_rad]``.
    """

    def __init__(
        self,
        state_dim,
        net_width,
        maxaction,
        heading_residual_limit_rad=math.pi,
        navigation_speed_floor_mps=0.0,
        navigation_goal_radius_m=10.0,
        boundary_heading_projection=False,
        boundary_guard_margin_m=0.0,
        boundary_area_m=PROTOCOL.area_m,
        boundary_delta_t_s=PROTOCOL.delta_t_s,
        zero_heading_residual_init=True,
    ):
        super().__init__()
        self.l1 = nn.Linear(state_dim, net_width)
        self.l2 = nn.Linear(net_width, net_width)
        self.l3 = nn.Linear(net_width, net_width)
        self.speed_head = nn.Linear(net_width, 1)
        self.heading_residual_head = nn.Linear(net_width, 1)
        self.maxaction = maxaction
        self.heading_residual_limit_rad = float(heading_residual_limit_rad)
        self.navigation_speed_floor_mps = float(navigation_speed_floor_mps)
        self.navigation_goal_radius_m = float(navigation_goal_radius_m)
        self.boundary_heading_projection = bool(boundary_heading_projection)
        self.boundary_guard_margin_m = float(boundary_guard_margin_m)
        self.boundary_area_m = float(boundary_area_m)
        self.boundary_delta_t_s = float(boundary_delta_t_s)
        self.zero_heading_residual_init = bool(
            zero_heading_residual_init
        )
        if not 0.0 < self.heading_residual_limit_rad <= math.pi:
            raise ValueError(
                "heading_residual_limit_rad must be in (0, pi]"
            )
        if not 0.0 <= self.navigation_speed_floor_mps <= float(maxaction[0]):
            raise ValueError(
                "navigation_speed_floor_mps must be in [0, max speed]"
            )
        if self.navigation_goal_radius_m <= 0.0:
            raise ValueError("navigation_goal_radius_m must be positive")
        if self.boundary_guard_margin_m < 0.0:
            raise ValueError("boundary_guard_margin_m must be non-negative")
        if self.boundary_area_m <= 0.0 or self.boundary_delta_t_s <= 0.0:
            raise ValueError("boundary area and delta_t must be positive")
        if self.zero_heading_residual_init:
            nn.init.zeros_(self.heading_residual_head.weight)
            nn.init.zeros_(self.heading_residual_head.bias)

    def forward(self, state):
        hidden = torch.tanh(self.l1(state))
        hidden = torch.tanh(self.l2(hidden))
        hidden = torch.tanh(self.l3(hidden))
        speed_raw = torch.tanh(self.speed_head(hidden))
        heading_raw = torch.tanh(self.heading_residual_head(hidden))[:, 0]
        speed = (speed_raw + 1.0) * 0.5 * self.maxaction[0]
        target_bearing = torch.atan2(state[:, 3], state[:, 2])
        heading = (
            target_bearing
            + heading_raw * self.heading_residual_limit_rad
        )
        heading = torch.atan2(torch.sin(heading), torch.cos(heading))
        if self.navigation_speed_floor_mps > 0.0:
            # The final World stores target offsets normalized by its 20-unit
            # square, so each state unit represents 2000 m / 20 = 100 m.
            target_distance_m = torch.sqrt(
                state[:, 2].square() + state[:, 3].square()
            ).unsqueeze(1) * 2000.0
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
        action = torch.cat([speed, heading.unsqueeze(1)], dim=1)
        return project_boundary_safe_action(
            state,
            action,
            enabled=self.boundary_heading_projection,
            margin_m=self.boundary_guard_margin_m,
            area_m=self.boundary_area_m,
            delta_t_s=self.boundary_delta_t_s,
        )
