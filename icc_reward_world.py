"""Standalone ICC-style five-state reward environment for reward-curve runs.

This module is intentionally isolated from the final v15 World and its reward
shaping.  It preserves the ICC convention:

* state = [uav_x, uav_y, target_x, target_y, pending_data_mb]
* action = [absolute_heading, displacement_per_slot]
* reward = forward progress, stay/boundary penalties, arrival/completion bonuses

Current-paper geometry, payloads, radio maps, and trained-inspection orders are
combined with the archived ICC kinematics and reward criteria.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from journal.final_radio_maps import FinalRadioMaps
from simulation_protocol_v15 import PROTOCOL_V15


STATE_DIM = 5
ACTION_DIM = 2
WORLD_UNITS_PER_100M = 1.0
ICC_DELTA_T_S = 0.5
ICC_HORIZON_STEPS = 2_000
ICC_SPEED_MAX_MPS = 20.0
ICC_DISPLACEMENT_MAX_WORLD = (
    ICC_SPEED_MAX_MPS * ICC_DELTA_T_S / 100.0
)
ICC_ACCEPTANCE_RADIUS_M = 50.0
ICC_STAY_PROGRESS_THRESHOLD_M = 5.0
ICC_WARMUP_STEPS = 10_000
ICC_TRAIN_FREQUENCY = 2


@dataclass(frozen=True)
class ICCRewardWorldConfig:
    """Configuration for the isolated ICC-style reward-curve environment."""

    level: str = "medium"
    delta_t_s: float = ICC_DELTA_T_S
    horizon_steps: int = ICC_HORIZON_STEPS
    speed_max_mps: float = ICC_SPEED_MAX_MPS
    acceptance_radius_m: float = ICC_ACCEPTANCE_RADIUS_M
    progress_reward_per_m: float = 1.0
    stay_progress_threshold_m: float = ICC_STAY_PROGRESS_THRESHOLD_M
    stay_penalty: float = 10.0
    arrival_reward: float = 1000.0
    incomplete_upload_penalty_per_mb: float = 3.0
    completion_reward: float = 2000.0
    timeout_penalty: float = 1000.0

    @property
    def world_length(self) -> float:
        return PROTOCOL_V15.area_m / 100.0

    @property
    def displacement_max_world(self) -> float:
        return self.speed_max_mps * self.delta_t_s / 100.0

    @property
    def acceptance_radius_world(self) -> float:
        return self.acceptance_radius_m / 100.0

    def validate(self) -> None:
        if self.delta_t_s <= 0.0:
            raise ValueError("delta_t_s must be positive")
        if self.horizon_steps <= 0:
            raise ValueError("horizon_steps must be positive")
        if self.speed_max_mps <= 0.0:
            raise ValueError("speed_max_mps must be positive")
        if self.acceptance_radius_m <= 0.0:
            raise ValueError("acceptance_radius_m must be positive")
        if self.progress_reward_per_m < 0.0:
            raise ValueError("progress_reward_per_m must be non-negative")
        if self.stay_progress_threshold_m < 0.0:
            raise ValueError("stay_progress_threshold_m must be non-negative")
        if self.arrival_reward < 0.0 or self.completion_reward < 0.0:
            raise ValueError("terminal rewards must be non-negative")
        if self.incomplete_upload_penalty_per_mb < 0.0:
            raise ValueError("upload penalty factor must be non-negative")
        if self.timeout_penalty < 0.0:
            raise ValueError("timeout penalty magnitude must be non-negative")


class ICCRewardWorld:
    """Five-dimensional ICC-style navigation and upload environment."""

    state_dim = STATE_DIM
    action_dim = ACTION_DIM

    def __init__(
        self,
        inspection_order: Sequence[int],
        payloads_mb: Sequence[float],
        *,
        config: ICCRewardWorldConfig | None = None,
        maps: FinalRadioMaps | None = None,
    ):
        self.config = config or ICCRewardWorldConfig()
        self.config.validate()
        self.order = tuple(int(node) for node in inspection_order)
        self.payloads_mb = np.asarray(payloads_mb, dtype=float)
        if len(self.order) != 8 or sorted(self.order) != list(range(1, 9)):
            raise ValueError("inspection_order must be a permutation of 1..8")
        if len(self.payloads_mb) != len(self.order):
            raise ValueError("payloads_mb must provide one value per inspection point")
        if np.any(self.payloads_mb < 0.0):
            raise ValueError("payloads_mb must be non-negative")

        self.maps = (
            FinalRadioMaps(PROTOCOL_V15.map_directory)
            if maps is None
            else maps
        )
        self.start = np.asarray(PROTOCOL_V15.start_xy_m, dtype=float) / 100.0
        self.end = np.asarray(PROTOCOL_V15.end_xy_m, dtype=float) / 100.0
        self.inspection_points = (
            np.asarray(PROTOCOL_V15.inspection_xy_m, dtype=float) / 100.0
        )

        self.position = self.start.copy()
        self.target = self.start.copy()
        self.target_node: int | str | None = None
        self.data_size = 0.0
        self.transmit = True
        self.t = 0
        self.done = False
        self.terminal = False
        self.visited_count = 0
        self.total_reward = 0.0
        self.uploaded_total_mb = 0.0
        self.boundary_violations = 0
        self.arrivals: list[dict] = []
        self._last_info: dict = {}
        self.reset()

    @property
    def displacement_max_world(self) -> float:
        return self.config.displacement_max_world

    @property
    def speed_max_mps(self) -> float:
        return self.config.speed_max_mps

    def action_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.asarray([-math.pi, 0.0], dtype=np.float32),
            np.asarray([math.pi, self.displacement_max_world], dtype=np.float32),
        )

    def reset(self) -> np.ndarray:
        self.position = self.start.copy()
        self.target_node = self.order[0]
        self.target = self.inspection_points[self.target_node - 1].copy()
        self.data_size = 0.0
        self.transmit = True
        self.t = 0
        self.done = False
        self.terminal = False
        self.visited_count = 0
        self.total_reward = 0.0
        self.uploaded_total_mb = 0.0
        self.boundary_violations = 0
        self.arrivals = []
        self._last_info = {}
        return self.state()

    def state(self) -> np.ndarray:
        return np.asarray(
            [
                self.position[0],
                self.position[1],
                self.target[0],
                self.target[1],
                self.data_size,
            ],
            dtype=np.float32,
        )

    def _boundary_exceed(self, position: np.ndarray) -> tuple[float, float]:
        return (
            max(-float(position[0]), float(position[0]) - self.config.world_length, 0.0),
            max(-float(position[1]), float(position[1]) - self.config.world_length, 0.0),
        )

    def _a2g_rate_mb_s(self, position_world: np.ndarray) -> float:
        return float(
            self.maps.a2g_nominal_rate_mb_s(
                position_world * 100.0,
            )
        )

    def step(self, action: Sequence[float]) -> tuple[np.ndarray, float, bool, dict]:
        if self.done:
            raise RuntimeError("cannot step a completed episode")
        action_array = np.asarray(action, dtype=float).reshape(-1)
        if action_array.size != ACTION_DIM or not np.isfinite(action_array).all():
            raise ValueError("action must be finite [heading, displacement]")

        heading = float(np.clip(action_array[0], -math.pi, math.pi))
        requested_displacement = float(
            np.clip(action_array[1], 0.0, self.displacement_max_world)
        )
        previous_position = self.position.copy()
        distance_before = float(np.linalg.norm(previous_position - self.target))
        tentative = previous_position + requested_displacement * np.asarray(
            [math.cos(heading), math.sin(heading)],
            dtype=float,
        )

        exceed_x, exceed_y = self._boundary_exceed(tentative)
        boundary_penalty = 100.0 * (exceed_x**2 + exceed_y**2)
        boundary_rejected = bool(exceed_x > 0.0 or exceed_y > 0.0)
        if boundary_rejected:
            self.boundary_violations += 1
            new_position = previous_position.copy()
        else:
            new_position = tentative
        self.position = new_position
        self.t += 1

        distance_after = float(np.linalg.norm(self.position - self.target))
        signed_progress_world = distance_before - distance_after
        progress_world = max(0.0, signed_progress_world)
        progress_reward = (
            self.config.progress_reward_per_m * progress_world * 100.0
        )
        actual_move_m = float(
            np.linalg.norm(self.position - previous_position) * 100.0
        )
        actual_speed_mps = actual_move_m / self.config.delta_t_s
        stay_penalty = 0.0
        signed_progress_m = signed_progress_world * 100.0
        if (
            abs(signed_progress_m)
            < self.config.stay_progress_threshold_m
        ):
            stay_penalty = -self.config.stay_penalty
            if self.transmit:
                stay_penalty *= 2.0

        reward = progress_reward - boundary_penalty + stay_penalty

        a2g_rate_mb_s = 0.0
        uploaded_mb = 0.0
        if not self.transmit and self.data_size > 0.0:
            a2g_rate_mb_s = self._a2g_rate_mb_s(self.position)
            uploaded_mb = min(
                self.data_size,
                max(0.0, a2g_rate_mb_s) * self.config.delta_t_s,
            )
            self.data_size = max(0.0, self.data_size - uploaded_mb)
            self.uploaded_total_mb += uploaded_mb
            if self.data_size <= 1e-12:
                self.data_size = 0.0
                self.transmit = True

        arrival_reward = 0.0
        arrival_penalty = 0.0
        completion_reward = 0.0
        timeout_penalty = 0.0
        arrived = False

        if distance_after <= self.config.acceptance_radius_world:
            arrived = True
            if self.transmit:
                arrival_reward = self.config.arrival_reward
            else:
                arrival_penalty = (
                    -self.config.incomplete_upload_penalty_per_mb
                    * self.data_size
                )
            reward += arrival_reward + arrival_penalty
            arrived_node = self.target_node
            self.arrivals.append(
                {
                    "node": arrived_node,
                    "time_s": self.t * self.config.delta_t_s,
                    "step": self.t,
                    "upload_complete": bool(self.transmit),
                    "remaining_mb": float(self.data_size),
                    "arrival_reward": float(arrival_reward),
                    "arrival_penalty": float(arrival_penalty),
                }
            )

            if arrived_node == "end":
                self.terminal = True
                self.done = True
                completion_reward = (
                    self.config.completion_reward
                    + float(self.config.horizon_steps - self.t)
                )
                reward += completion_reward
            else:
                node = int(arrived_node)
                self.visited_count += 1
                self.data_size = float(self.payloads_mb[node - 1])
                self.transmit = self.data_size <= 0.0
                if self.visited_count < len(self.order):
                    self.target_node = self.order[self.visited_count]
                    self.target = self.inspection_points[
                        int(self.target_node) - 1
                    ].copy()
                else:
                    self.target_node = "end"
                    self.target = self.end.copy()
        if not self.terminal and self.t >= self.config.horizon_steps:
            self.done = True
            self.terminal = False
            timeout_penalty = -self.config.timeout_penalty
            reward += timeout_penalty

        self.total_reward += reward
        self._last_info = {
            "time_s": self.t * self.config.delta_t_s,
            "step": self.t,
            "heading_rad": heading,
            "requested_displacement_m": requested_displacement * 100.0,
            "executed_speed_mps": actual_speed_mps,
            "signed_progress_m": signed_progress_m,
            "progress_m": progress_world * 100.0,
            "progress_reward": float(progress_reward),
            "boundary_penalty": float(boundary_penalty),
            "boundary_rejected": boundary_rejected,
            "stay_penalty": float(stay_penalty),
            "a2g_rate_mb_s": float(a2g_rate_mb_s),
            "uploaded_mb": float(uploaded_mb),
            "arrived": arrived,
            "arrival_reward": float(arrival_reward),
            "arrival_penalty": float(arrival_penalty),
            "completion_reward": float(completion_reward),
            "timeout_penalty": float(timeout_penalty),
            "reward": float(reward),
            "done": bool(self.done),
            "terminal": bool(self.terminal),
            "visited_count": int(self.visited_count),
            "target_node": self.target_node,
            "remaining_mb": float(self.data_size),
            "upload_complete": bool(self.transmit),
        }
        return self.state(), float(reward), bool(self.done), dict(self._last_info)

    def episode_summary(self) -> dict:
        return {
            "steps": int(self.t),
            "time_s": self.t * self.config.delta_t_s,
            "total_reward": float(self.total_reward),
            "done": bool(self.done),
            "terminal": bool(self.terminal),
            "mission_complete": bool(self.terminal),
            "visited_inspection_points": int(self.visited_count),
            "uploaded_total_mb": float(self.uploaded_total_mb),
            "boundary_violations": int(self.boundary_violations),
            "remaining_mb": float(self.data_size),
            "arrivals": list(self.arrivals),
        }


__all__ = [
    "ACTION_DIM",
    "ICC_ACCEPTANCE_RADIUS_M",
    "ICC_DELTA_T_S",
    "ICC_DISPLACEMENT_MAX_WORLD",
    "ICC_HORIZON_STEPS",
    "ICC_SPEED_MAX_MPS",
    "ICC_STAY_PROGRESS_THRESHOLD_M",
    "ICC_TRAIN_FREQUENCY",
    "ICC_WARMUP_STEPS",
    "ICCRewardWorld",
    "ICCRewardWorldConfig",
    "STATE_DIM",
]
