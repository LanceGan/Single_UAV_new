"""Run complete MCO-A* + EEAP-PSO under the frozen final protocol."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from final_sequences import mco_astar_eeap_pso_final
from mco_astar import MCOAStarGuide
from simulation_protocol import PROTOCOL
from World import World


ROOT = Path(__file__).resolve().parent


class FinalGridGraph:
    """10 m eight-neighbour lattice with 2 m World execution substeps."""

    def __init__(
        self,
        length: float,
        spacing: float,
        *,
        outage_probability=None,
        outage_threshold: float = 0.5,
        transition_spacing: float | None = None,
        special_points=(),
    ):
        self.spacing = float(spacing)
        self.transition_spacing = float(
            spacing if transition_spacing is None else transition_spacing
        )
        self.nx = int(round(length / spacing)) + 1
        self.ny = self.nx
        x = np.arange(self.nx) * spacing
        y = np.arange(self.ny) * spacing
        xx, yy = np.meshgrid(x, y, indexing="xy")
        self.positions = np.column_stack((xx.ravel(), yy.ravel()))
        self._grid_count = len(self.positions)
        special_positions = np.asarray(special_points, dtype=float).reshape(-1, 2)
        append_positions = []
        special_neighbors = []
        grid_special_neighbors = {}
        for point in special_positions:
            if np.any(point < 0.0) or np.any(point > float(length)):
                raise ValueError("special point lies outside the grid")
            distances = np.linalg.norm(self.positions - point, axis=1)
            nearest = int(np.argmin(distances))
            if distances[nearest] <= 1e-10:
                continue
            special_index = len(append_positions)
            append_positions.append(point)
            special_neighbors.append([nearest])
            grid_special_neighbors.setdefault(nearest, []).append(
                self._grid_count + special_index
            )
        if append_positions:
            self.positions = np.vstack(
                (self.positions, np.asarray(append_positions, dtype=float))
            )
        self.neighbors = _LazyEightNeighbors(
            self.nx,
            self.ny,
            grid_count=self._grid_count,
            special_neighbors=special_neighbors,
            grid_special_neighbors=grid_special_neighbors,
        )
        self.outage_probability = outage_probability
        self.outage_threshold = float(outage_threshold)

    def transition_samples(self, source: int, target: int) -> tuple[np.ndarray, ...]:
        """Return World-step endpoints used by one lattice transition."""
        source_point = self.positions[int(source)]
        target_point = self.positions[int(target)]
        delta = target_point - source_point
        distance = float(np.linalg.norm(delta))
        if distance <= 1e-12:
            return (np.asarray(target_point, dtype=float),)
        steps = max(
            1,
            int(
                np.ceil(
                    distance
                    / self.transition_spacing
                    - 1e-12
                )
            ),
        )
        unit = delta / distance
        return tuple(
            source_point
            + min(step * self.transition_spacing, distance) * unit
            for step in range(1, steps + 1)
        )

    def is_outage_at(self, point_world: np.ndarray) -> bool:
        if self.outage_probability is None:
            return False
        point_m = np.asarray(point_world, dtype=float).reshape(-1)[:2] * 100.0
        return bool(
            self.outage_probability(point_m) >= self.outage_threshold
        )


class _LazyEightNeighbors:
    def __init__(
        self,
        nx: int,
        ny: int,
        *,
        grid_count: int,
        special_neighbors=(),
        grid_special_neighbors=None,
    ):
        self.nx = int(nx)
        self.ny = int(ny)
        self.grid_count = int(grid_count)
        self.special_neighbors = list(special_neighbors)
        self.grid_special_neighbors = grid_special_neighbors or {}

    def __len__(self):
        return self.grid_count + len(self.special_neighbors)

    def __getitem__(self, node):
        node = int(node)
        if node >= self.grid_count:
            return tuple(self.special_neighbors[node - self.grid_count])
        x, y = node % self.nx, node // self.nx
        neighbors = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx = x + dx
                ny = y + dy
                if 0 <= nx < self.nx and 0 <= ny < self.ny:
                    neighbors.append(ny * self.nx + nx)
        neighbors.extend(self.grid_special_neighbors.get(node, ()))
        return tuple(neighbors)


def _hashes() -> dict[str, str]:
    directory = Path(PROTOCOL.map_directory)
    return {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in ("RadioMap_G2A.npz", "RadioMap_A2G.npz")
    }


def run(level: str, order: tuple[int, ...]) -> dict:
    payloads = PROTOCOL.payloads(level)
    world = World(
        length=PROTOCOL.world_length,
        width=PROTOCOL.world_length,
        uav_num=1,
        dist_max=PROTOCOL.world_speed_max,
        delta_t=PROTOCOL.delta_t_s,
        t=PROTOCOL.horizon_steps,
        uav_h=PROTOCOL.uav_altitude_m / 100.0,
        data_sizes=payloads,
        outage_max_s=PROTOCOL.outage_budget_s,
        ini_loc=PROTOCOL.start_world,
        end_loc=PROTOCOL.end_world,
        users_name=str(ROOT / "results" / "datas" / "Users_8.txt"),
        BS_loc=PROTOCOL.gbs_world,
        traverse_sequence=list(order),
        outage_probability_threshold=PROTOCOL.outage_probability_threshold,
        qos_enforcement="continue",
        bandwidth_mhz=PROTOCOL.bandwidth_mhz,
        protocol_mode="final",
        acceptance_radius_override_m=PROTOCOL.acceptance_radius_m,
        arrival_mode=PROTOCOL.arrival_mode,
        # Match every learning baseline: arriving at the next inspection
        # target with an unfinished upload terminates the mission as failed.
        allow_incomplete_inspection_progress=False,
    )
    # Preserve the source paper's 10 m eight-neighbour search lattice. Each
    # edge is expanded into 2 m World substeps for continuous-time outage
    # accounting, while exact endpoints connect off-grid inspection targets.
    graph = FinalGridGraph(
        length=PROTOCOL.world_length,
        spacing=0.1,
        transition_spacing=PROTOCOL.world_speed_max,
        outage_probability=world.radio_maps.g2a_probability,
        outage_threshold=PROTOCOL.outage_probability_threshold,
        special_points=(
            np.asarray(PROTOCOL.start_xy_m, dtype=float) / 100.0,
            *(np.asarray(PROTOCOL.inspection_xy_m, dtype=float) / 100.0),
            np.asarray(PROTOCOL.end_xy_m, dtype=float) / 100.0,
        ),
    )
    with contextlib.redirect_stdout(io.StringIO()):
        state, step = world.reset()
    guide = MCOAStarGuide(
        world=world,
        graph=graph,
        arrival_radius=PROTOCOL.acceptance_radius_m / 100.0,
        guard_margin=0.0,
        max_expansions_per_search=1_000_000,
        max_runtime_s_per_search=300.0,
        qos_slots_override=int(
            round(PROTOCOL.outage_budget_s / PROTOCOL.delta_t_s)
        ),
        profile="final-hard-qos-binary-outage-state",
        freeze_path=True,
    )
    positions = [
        np.asarray([world.UAVs[0].x, world.UAVs[0].y], dtype=float)
    ]
    actions = [np.zeros(2)]
    times = [0.0]
    current_outage = [0.0]
    peak_outage = [0.0]
    cumulative_outage = [0.0]
    visited_points = [0]
    data_rates = [float(getattr(world, "data_rate", 0.0))]
    pending = [float(world.data_size)]
    done = False
    terminal = False
    failure = None
    uploaded = 0.0
    while not done:
        try:
            action = guide.action()
        except Exception as error:
            failure = {"type": type(error).__name__, "message": str(error)}
            break
        with contextlib.redirect_stdout(io.StringIO()):
            state, _, done, step, terminal = world.step_inside(action, state, step)
        uploaded += world.last_uploaded_data
        positions.append(
            np.asarray([world.UAVs[0].x, world.UAVs[0].y], dtype=float)
        )
        actions.append(np.asarray(action, dtype=float))
        times.append(step * PROTOCOL.delta_t_s)
        current_outage.append(world.current_contiguous_outage_s)
        peak_outage.append(world.max_contiguous_outage_s)
        cumulative_outage.append(world.out_time)
        visited_points.append(world.Traverse_order)
        data_rates.append(world.data_rate)
        pending.append(world.data_size)

    positions_array = np.asarray(positions, dtype=float)
    flight_distance_m = float(
        np.sum(np.linalg.norm(np.diff(positions_array, axis=0), axis=1))
        * 100.0
    )
    trajectory_duration_s = float(step * PROTOCOL.delta_t_s)
    mean_rate = (
        float(np.mean(data_rates))
        if data_rates
        else 0.0
    )
    upload_active_rates = [
        rate for rate, pending_mb in zip(data_rates, pending)
        if pending_mb > 0.0
    ]
    upload_active_mean_rate = (
        float(np.mean(upload_active_rates))
        if upload_active_rates
        else 0.0
    )

    mission_complete = bool(
        failure is None
        and terminal
        and world.Traverse_order == 8
        and uploaded >= float(payloads.sum()) - 1e-7
    )
    qos_feasible = bool(
        mission_complete
        and world.max_contiguous_outage_s <= PROTOCOL.outage_budget_s
    )
    if qos_feasible:
        reason = "success"
    elif failure is not None:
        reason = f"planner_failure:{failure['type']}"
    elif mission_complete:
        reason = "qos_violation"
    elif done and step >= PROTOCOL.horizon_steps:
        reason = "timeout"
    elif done and not terminal:
        reason = "incomplete_upload_at_target"
    else:
        reason = "incomplete_mission"
    return {
        "algorithm": "MCO-A* + EEAP-PSO",
        "pipeline_id": "mco_astar_eeap_pso",
        "level": level,
        "protocol_version": PROTOCOL.version,
        "protocol": PROTOCOL.as_dict(),
        "inspection_order": list(order),
        "payloads_mb": payloads.tolist(),
        "success": qos_feasible,
        "mission_complete": mission_complete,
        "qos_feasible": qos_feasible,
        "termination_reason": reason,
        "failure": failure,
        "visited_inspection_points": int(world.Traverse_order),
        "expected_inspection_points": 8,
        "uploaded_mb": float(uploaded),
        "expected_upload_mb": float(payloads.sum()),
        "task_time_s": float(step * PROTOCOL.delta_t_s),
        "transmission_delay_s": float(world.trans_delay * PROTOCOL.delta_t_s),
        "flight_distance_m": flight_distance_m,
        "average_speed_mps": (
            flight_distance_m / trajectory_duration_s
            if trajectory_duration_s > 0.0
            else 0.0
        ),
        "mean_uplink_rate_mb_s": mean_rate,
        "mean_upload_rate_mb_s": upload_active_mean_rate,
        "objective_s": (
            float(step * PROTOCOL.delta_t_s + world.trans_delay * PROTOCOL.delta_t_s)
            if mission_complete
            else None
        ),
        "max_continuous_outage_s": float(world.max_contiguous_outage_s),
        "cumulative_probability_integral_s": float(world.out_time),
        "qos_limit_s": PROTOCOL.outage_budget_s,
        "acceptance_radius_m": PROTOCOL.acceptance_radius_m,
        "arrival_mode": PROTOCOL.arrival_mode,
        "trajectory_steps": int(step),
        "boundary_clips": int(world.boundary_clip_count),
        "trajectory_units": {
            "positions": "world units (1 unit = 100 m)",
            "actions": "[speed_mps, heading_rad]",
            "time": "s",
            "pending": "MB",
            "outage": "s",
        },
        "planner": guide.planner_audit(),
        "planning_a2g": False,
        "path_frozen_before_evaluation": True,
        "upload_policy": (
            "continuous in-flight upload; no upload-aware hovering or waiting; "
            "segment upload completion is enforced on inspection arrival"
        ),
        "upload_completion_policy": "strict_segment_completion",
        "planning_note": (
            "MCO-A* implements the source paper-average model on a 10 m "
            "eight-neighbour lattice: endpoint outage probabilities are "
            "averaged, the 0.5 s outage state is bucketed, and A* minimizes "
            "physical distance. World replay uses the final 0.1 s "
            "continuous-outage ledger. Each inspection segment uses the "
            "shared strict upload rule: the mission fails if the UAV arrives "
            "while the previous point's payload is still pending. MCO-A* "
            "plans only the two-point trajectory, follows the continuous "
            "polyline at the configured 20 m/s cruise speed, and does not "
            "insert upload-aware waits."
        ),
        "map_hashes": _hashes(),
        "trace": {
            "positions": positions_array,
            "positions_world": np.asarray(positions, dtype=float),
            "actions": np.asarray(actions, dtype=float),
            "time_s": np.asarray(times, dtype=float),
            "current_continuous_outage_s": np.asarray(current_outage),
            "current_contiguous_outage_s": np.asarray(current_outage),
            "outage_s": np.asarray(current_outage),
            "total_outage_s": np.asarray(cumulative_outage),
            "max_continuous_outage_s": np.asarray(peak_outage),
            "pending_mb": np.asarray(pending),
            "visited_points": np.asarray(visited_points, dtype=int),
            "data_rate_mb_s": np.asarray(data_rates, dtype=float),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", choices=("low", "medium", "high"), required=True)
    parser.add_argument("--order", default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.order:
        order = tuple(int(value) for value in args.order.split(",") if value.strip())
        sequence_meta = {
            "method": "precomputed EEAP-PSO order",
            "order_source": "command line",
        }
    else:
        order, sequence_meta = mco_astar_eeap_pso_final(
            args.level, seed=PROTOCOL.training_seed
        )
        order = tuple(order)
    if sorted(order) != list(range(1, 9)):
        raise ValueError("order must contain inspection points 1 through 8 exactly once")
    result = run(args.level, order)
    result["sequence_meta"] = sequence_meta
    trace = result.pop("trace")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output / "eval_history.json").write_text(
        json.dumps(
            {
                "eval_best": result,
                "history": [
                    {
                        "episode": 0,
                        **{
                            key: result.get(key)
                            for key in (
                                "success",
                                "mission_complete",
                                "qos_feasible",
                                "termination_reason",
                                "task_time_s",
                                "transmission_delay_s",
                                "max_continuous_outage_s",
                                "uploaded_mb",
                                "visited_inspection_points",
                            )
                        },
                    }
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (output / "run_config.json").write_text(
        json.dumps(
            {
                "algorithm": "mco_deterministic",
                "protocol_mode": "final",
                "protocol_version": PROTOCOL.version,
                "protocol": PROTOCOL.as_dict(),
                "data_level": args.level,
                "episodes": 0,
                "training_episodes": 0,
                "total_steps": PROTOCOL.horizon_steps,
                "seed": PROTOCOL.training_seed,
                "order": list(order),
                "payloads_mb": PROTOCOL.payloads(args.level).tolist(),
                "map_hashes": _hashes(),
                "qos_enforcement": "continue",
                "qos_constraint": "max_contiguous_outage",
                "dist_max": PROTOCOL.world_speed_max,
                "delta_t_s": PROTOCOL.delta_t_s,
                "acceptance_radius_m": PROTOCOL.acceptance_radius_m,
                "arrival_mode": PROTOCOL.arrival_mode,
                "bandwidth_mhz": PROTOCOL.bandwidth_mhz,
                "planning_note": result["planning_note"],
                "allow_incomplete_inspection_progress": False,
                "upload_completion_policy": "strict_segment_completion",
                "planning_a2g": False,
                "path_frozen_before_evaluation": True,
                "trajectory_units": {
                    "positions_world": "world units (1 unit = 100 m)",
                    "actions": "[speed_mps, heading_rad]",
                    "time_s": "s",
                    "pending_mb": "MB",
                    "outage_s": "s",
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    np.savez(output / "trajectory.npz", **trace)
    np.savez(
        output / "training_history.npz",
        episode_rewards=np.asarray([0.0]),
        deterministic=True,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    raise SystemExit(0 if result["mission_complete"] else 1)


if __name__ == "__main__":
    main()
