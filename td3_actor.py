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
        a2g_upload_slowdown_enabled=False,
        a2g_upload_slowdown_speed_mps=0.0,
        a2g_upload_safety_margin_s=0.0,
        a2g_snr_min_db=None,
        a2g_snr_max_db=None,
        bandwidth_mhz=None,
        max_payload_mb=None,
        sector_count=0,
    ):
        super().__init__()
        self.l1 = nn.Linear(state_dim, net_width)
        self.l2 = nn.Linear(net_width, net_width)
        self.l3 = nn.Linear(net_width, net_width)
        self.speed_head = nn.Linear(net_width, 1)
        self.heading_residual_head = nn.Linear(net_width, 1)
        self.sector_count = int(sector_count)
        if self.sector_count < 0:
            raise ValueError("sector_count must be non-negative")
        self.sector_head = (
            nn.Linear(net_width, self.sector_count)
            if self.sector_count > 0
            else None
        )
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
        self.a2g_upload_slowdown_enabled = bool(
            a2g_upload_slowdown_enabled
        )
        self.a2g_upload_slowdown_speed_mps = float(
            a2g_upload_slowdown_speed_mps
        )
        self.a2g_upload_safety_margin_s = float(
            a2g_upload_safety_margin_s
        )
        self.a2g_snr_min_db = (
            None if a2g_snr_min_db is None else float(a2g_snr_min_db)
        )
        self.a2g_snr_max_db = (
            None if a2g_snr_max_db is None else float(a2g_snr_max_db)
        )
        self.bandwidth_mhz = (
            None if bandwidth_mhz is None else float(bandwidth_mhz)
        )
        self.max_payload_mb = (
            None if max_payload_mb is None else float(max_payload_mb)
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
        if not 0.0 <= self.a2g_upload_slowdown_speed_mps <= float(
            maxaction[0]
        ):
            raise ValueError(
                "a2g upload slowdown speed must be in [0, max speed]"
            )
        if self.a2g_upload_safety_margin_s < 0.0:
            raise ValueError(
                "a2g upload safety margin must be non-negative"
            )
        if self.a2g_upload_slowdown_enabled:
            if not (
                self.a2g_upload_slowdown_speed_mps
                < self.navigation_speed_floor_mps
            ):
                raise ValueError(
                    "a2g upload slowdown speed must be below the normal speed floor"
                )
            if not (
                0.0 <= self.a2g_upload_slowdown_speed_mps
                <= float(maxaction[0])
            ):
                raise ValueError(
                    "a2g upload slowdown speed must be a legal speed"
                )
            if state_dim < 7:
                raise ValueError(
                    "a2g upload slowdown requires A2G and pending-data features"
                )
            if any(
                value is None
                for value in (
                    self.a2g_snr_min_db,
                    self.a2g_snr_max_db,
                    self.bandwidth_mhz,
                    self.max_payload_mb,
                )
            ):
                raise ValueError(
                    "a2g upload slowdown requires map-rate and payload metadata"
                )
            if self.a2g_snr_max_db <= self.a2g_snr_min_db:
                raise ValueError(
                    "a2g SNR maximum must exceed its minimum"
                )
            if self.bandwidth_mhz <= 0.0 or self.max_payload_mb <= 0.0:
                raise ValueError(
                    "bandwidth and maximum payload must be positive"
                )
        if self.zero_heading_residual_init:
            nn.init.zeros_(self.heading_residual_head.weight)
            nn.init.zeros_(self.heading_residual_head.bias)
        if self.sector_head is not None:
            if int(state_dim) < self.sector_count:
                raise ValueError(
                    "sector state block must fit inside state_dim"
                )
            with torch.no_grad():
                self.sector_head.weight.zero_()
                self.sector_head.bias.zero_()

    def _encoded(self, state):
        hidden = torch.tanh(self.l1(state))
        hidden = torch.tanh(self.l2(hidden))
        return torch.tanh(self.l3(hidden))

    def raw_continuous(self, state, hidden=None):
        hidden = self._encoded(state) if hidden is None else hidden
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
            speed_floor = torch.full_like(
                speed,
                self.navigation_speed_floor_mps,
            )
            if self.a2g_upload_slowdown_enabled:
                snr_span = self.a2g_snr_max_db - self.a2g_snr_min_db
                mean_a2g_snr_db = (
                    self.a2g_snr_min_db + state[:, 6:7] * snr_span
                )
                mean_rate_mb_s = (
                    self.bandwidth_mhz
                    * torch.log2(
                        1.0 + torch.pow(10.0, mean_a2g_snr_db / 10.0)
                    )
                    / 8.0
                )
                remaining_payload_mb = (
                    state[:, 4:5].clamp_min(0.0)
                    * self.max_payload_mb
                )
                remaining_to_arrival_m = (
                    target_distance_m - self.navigation_goal_radius_m
                ).clamp_min(0.0)
                normal_executed_speed = torch.maximum(
                    speed,
                    torch.full_like(
                        speed,
                        self.navigation_speed_floor_mps,
                    ),
                )
                arrival_time_s = (
                    remaining_to_arrival_m
                    / normal_executed_speed.clamp_min(1e-6)
                )
                upload_time_s = (
                    remaining_payload_mb
                    / mean_rate_mb_s.clamp_min(1e-6)
                )
                tight_upload = (
                    (remaining_payload_mb > 1e-9)
                    & (target_distance_m > self.navigation_goal_radius_m)
                    & (
                        arrival_time_s
                        < upload_time_s + self.a2g_upload_safety_margin_s
                    )
                )
                speed_floor = torch.where(
                    tight_upload,
                    torch.full_like(
                        speed,
                        self.a2g_upload_slowdown_speed_mps,
                    ),
                    speed_floor,
                )
            speed = torch.where(
                target_distance_m > self.navigation_goal_radius_m,
                torch.maximum(speed, speed_floor),
                speed,
            )
        return torch.cat([speed, heading.unsqueeze(1)], dim=1)

    def sector_logits(self, state, hidden=None):
        if self.sector_head is None:
            raise RuntimeError("actor does not define a G2A sector head")
        hidden = self._encoded(state) if hidden is None else hidden
        return self.sector_head(hidden)

    def forward(self, state):
        hidden = self._encoded(state)
        action = self.raw_continuous(state, hidden)
        action = project_boundary_safe_action(
            state,
            action,
            enabled=self.boundary_heading_projection,
            margin_m=self.boundary_guard_margin_m,
            area_m=self.boundary_area_m,
            delta_t_s=self.boundary_delta_t_s,
        )
        if self.sector_head is None:
            return action
        sector = torch.argmax(
            self.sector_logits(state, hidden),
            dim=1,
            keepdim=True,
        ).to(dtype=action.dtype)
        return torch.cat((action, sector), dim=1)
