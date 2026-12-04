"""Run the Wu et al. dual-radio-map A* + PSO baseline on P3."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import numpy as np

from simulation_protocol import PROTOCOL
from World import World
from wu_dual_radio import (
    WU_P3_ADAPTED_RSRP_THRESHOLD_DBM,
    WuAStarPlanner,
    WuMapSettings,
    WuPathLibrary,
    WuRadioMaps,
)
from wu_pso import WuPSOSettings, route_metrics, solve_order_with_wu_pso


ROOT = Path(__file__).resolve().parent


class WuPathController:
    """Follow the precomputed A* paths using World's 2 m moves."""

    def __init__(self, world: World, library: WuPathLibrary, order: Sequence[int]):
        self.world = world
        self.library = library
        self.order = [int(value) for value in order]
        self.route = (0, *[node + 1 for node in self.order], 9)
        self.leg = 0
        self.waypoints = np.empty((0, 2), dtype=float)
        self.index = 0
        self._load_leg()

    def _load_leg(self):
        if self.leg >= len(self.route) - 1:
            self.waypoints = np.empty((0, 2), dtype=float)
            return
        path = self.library.path(self.route[self.leg], self.route[self.leg + 1])
        if not path.success:
            raise RuntimeError(
                f"Wu path {self.route[self.leg]}->{self.route[self.leg + 1]} "
                f"is unavailable: {path.status}"
            )
        current = np.asarray(
            [self.world.UAVs[0].x, self.world.UAVs[0].y], dtype=float
        ) * 100.0
        points = np.asarray(path.points_m, dtype=float)
        if np.linalg.norm(points[0] - current) > 1e-8:
            points = np.vstack((current, points))
        self.waypoints = points
        self.index = 1

    def action(self) -> np.ndarray:
        world = self.world
        position = np.asarray(
            [world.UAVs[0].x, world.UAVs[0].y], dtype=float
        ) * 100.0
        if self.index >= len(self.waypoints):
            return np.zeros(2, dtype=float)
        target = self.waypoints[self.index]
        delta = target - position
        distance_world = float(np.linalg.norm(delta))
        if distance_world <= 1e-10:
            self.index += 1
            return self.action()
        max_step_m = PROTOCOL.speed_max_mps * PROTOCOL.delta_t_s
        move_m = min(distance_world, max_step_m)
        endpoint_m = position + move_m * delta / distance_world

        # Do not enter an inspection/endpoint disk while the preceding payload
        # remains. The UAV hovers at the current safe sample instead.
        if (
            not world.transmit
            and world._segment_disk_distance(
                position / 100.0,
                endpoint_m / 100.0,
                world.target_loc,
            )
            <= world.distance
        ):
            return np.zeros(2, dtype=float)

        if distance_world <= max_step_m + 1e-12:
            self.index += 1
        return np.asarray(
            [
                move_m / PROTOCOL.delta_t_s,
                math.atan2(delta[1], delta[0]),
            ],
            dtype=float,
        )

    def notify_arrival(self):
        if self.leg < len(self.route) - 1:
            self.leg += 1
            self._load_leg()


def _hashes() -> dict[str, str]:
    directory = Path(PROTOCOL.map_directory)
    return {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in ("RadioMap_G2A.npz", "RadioMap_A2G.npz")
    }


def replay(
    *,
    level: str,
    order: Sequence[int],
    library: WuPathLibrary,
    output: Path,
) -> dict[str, object]:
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
        traverse_sequence=[int(node) + 1 for node in order],
        outage_probability_threshold=PROTOCOL.outage_probability_threshold,
        qos_enforcement="continue",
        bandwidth_mhz=PROTOCOL.bandwidth_mhz,
        protocol_mode="final",
        acceptance_radius_override_m=PROTOCOL.acceptance_radius_m,
        arrival_mode=PROTOCOL.arrival_mode,
    )
    with contextlib.redirect_stdout(io.StringIO()):
        state, step = world.reset()
    controller = WuPathController(world, library, order)
    positions = [
        np.asarray([world.UAVs[0].x, world.UAVs[0].y], dtype=float)
    ]
    actions = [np.zeros(2)]
    times = [0.0]
    current_outage = [0.0]
    peak_outage = [0.0]
    pending = [0.0]
    uploaded = 0.0
    failure = None
    done = terminal = False
    while not done:
        previous_visit = int(world.Traverse_order)
        try:
            action = controller.action()
        except Exception as error:
            failure = {"type": type(error).__name__, "message": str(error)}
            break
        with contextlib.redirect_stdout(io.StringIO()):
            state, _, done, step, terminal = world.step_inside(action, state, step)
        uploaded += float(world.last_uploaded_data)
        positions.append(
            np.asarray([world.UAVs[0].x, world.UAVs[0].y], dtype=float)
        )
        actions.append(np.asarray(action, dtype=float))
        times.append(step * PROTOCOL.delta_t_s)
        current_outage.append(float(world.current_contiguous_outage_s))
        peak_outage.append(float(world.max_contiguous_outage_s))
        pending.append(float(world.data_size))
        if world.Traverse_order != previous_visit:
            controller.notify_arrival()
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
        reason = f"pipeline_failure:{failure['type']}"
    elif mission_complete:
        reason = "qos_violation"
    elif done and step >= PROTOCOL.horizon_steps:
        reason = "timeout"
    else:
        reason = "incomplete_mission"
    task_time = float(step * PROTOCOL.delta_t_s)
    transmission_delay = float(world.trans_delay * PROTOCOL.delta_t_s)
    report = {
        "algorithm": "Wu et al. dual-radio-map A*-PSO (P3 adapted)",
        "protocol_version": PROTOCOL.version,
        "protocol": PROTOCOL.as_dict(),
        "level": level,
        "inspection_order": [int(node) + 1 for node in order],
        "payloads_mb": payloads.tolist(),
        "success": qos_feasible,
        "mission_complete": mission_complete,
        "qos_feasible": qos_feasible,
        "termination_reason": reason,
        "failure": failure,
        "visited_inspection_points": int(world.Traverse_order),
        "uploaded_mb": float(uploaded),
        "expected_upload_mb": float(payloads.sum()),
        "task_time_s": task_time,
        "transmission_delay_s": transmission_delay,
        "objective_s": (
            task_time + transmission_delay if mission_complete else None
        ),
        "max_continuous_outage_s": float(world.max_contiguous_outage_s),
        "cumulative_probability_integral_s": float(world.out_time),
        "trajectory_steps": int(step),
        "boundary_clips": int(world.boundary_clip_count),
        "map_hashes": _hashes(),
        "acceptance_radius_m": PROTOCOL.acceptance_radius_m,
        "arrival_mode": PROTOCOL.arrival_mode,
        "planning_a2g": False,
        "path_frozen_before_evaluation": True,
        "upload_policy": (
            "continuous in-flight upload; hover outside the inspection "
            "acceptance disk if pending"
        ),
        "trajectory_units": {
            "positions_world": "world units (1 unit = 100 m)",
            "actions": "[speed_mps, heading_rad]",
            "time_s": "s",
            "pending_mb": "MB",
            "outage_s": "s",
        },
    }
    np.savez(
        output / "trajectory.npz",
        positions_world=np.asarray(positions),
        actions=np.asarray(actions),
        time_s=np.asarray(times),
        current_continuous_outage_s=np.asarray(current_outage),
        max_continuous_outage_s=np.asarray(peak_outage),
        pending_mb=np.asarray(pending),
    )
    return report


def run_level(
    *,
    level: str,
    output_root: Path,
    objective: str,
    planning_rate_source: str,
    map_settings: WuMapSettings,
    pso_settings: WuPSOSettings,
    constraint_mode: str,
) -> dict[str, object]:
    output = output_root / level
    output.mkdir(parents=True, exist_ok=True)
    maps = WuRadioMaps.from_directory(PROTOCOL.map_directory, map_settings)
    maps.save(output / "wu_dual_radio_maps.npz")
    library = WuPathLibrary.final_protocol(
        maps,
        planner=WuAStarPlanner(
            maps,
            max_expansions=1_000_000,
            constraint_mode=constraint_mode,
        ),
    ).build()
    order, pso_meta = solve_order_with_wu_pso(
        library,
        PROTOCOL.payloads(level),
        objective=objective,
        planning_rate_source=planning_rate_source,
        settings=pso_settings,
    )
    surrogate = route_metrics(
        library,
        order,
        PROTOCOL.payloads(level),
        include_upload=(objective == "mission"),
        rate_source=planning_rate_source,
    )
    report = replay(
        level=level,
        order=order,
        library=library,
        output=output,
    )
    report["pso"] = pso_meta
    report["planner_surrogate"] = surrogate
    report["planner"] = library.summary()
    (output / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output / "eval_history.json").write_text(
        json.dumps(
            {
                "eval_best": report,
                "history": [
                    {
                        "episode": 0,
                        **{
                            key: report[key]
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
                "algorithm": "wu_astar_pso",
                "method": "wu_astar_pso",
                "method_display_name": "Wu et al. A* + PSO (P3 adapted)",
                "protocol_mode": "final",
                "protocol_version": PROTOCOL.version,
                "protocol": PROTOCOL.as_dict(),
                "data_level": level,
                "level": level,
                "episodes": 0,
                "training_episodes": 0,
                "total_steps": PROTOCOL.horizon_steps,
                "seed": PROTOCOL.training_seed,
                "variant": "baseline",
                "qos_enforcement": "continue",
                "qos_constraint": "max_contiguous_outage",
                "dist_max": PROTOCOL.world_speed_max,
                "delta_t_s": PROTOCOL.delta_t_s,
                "bandwidth_mhz": PROTOCOL.bandwidth_mhz,
                "acceptance_radius_m": PROTOCOL.acceptance_radius_m,
                "arrival_mode": PROTOCOL.arrival_mode,
                "objective": objective,
                "planning_a2g": False,
                "planning_rate_source": planning_rate_source,
                "path_frozen_before_evaluation": True,
                "trajectory_units": {
                    "positions_world": "world units (1 unit = 100 m)",
                    "actions": "[speed_mps, heading_rad]",
                    "time_s": "s",
                    "pending_mb": "MB",
                    "outage_s": "s",
                },
                "objective_note": (
                    "energy follows the source paper; A2G is used only "
                    "after the order and path are frozen"
                ),
                "objective_w1": 0.5,
                "objective_w2": 0.5,
                "constraint_mode": constraint_mode,
                "map_settings": asdict(map_settings),
                "pso_settings": asdict(pso_settings),
                "order": [int(node) + 1 for node in order],
                "payloads_mb": PROTOCOL.payloads(level).tolist(),
                "map_hashes": _hashes(),
                "adaptation": {
                    "eq19": "minimum fading RSRP used",
                    "eq41": (
                        "max worst-case RSRP then associated COP"
                        if map_settings.association == "max_rsrp"
                        else "RSRP-feasible cells, then minimum associated COP"
                    ),
                    "association": map_settings.association,
                    "multi_trip": "single P3 start-to-end mission",
                    "speed_mps": PROTOCOL.speed_max_mps,
                    "map_grid_m": PROTOCOL.map_resolution_m,
                    "execution_step_m": PROTOCOL.speed_max_mps * PROTOCOL.delta_t_s,
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    np.savez(output / "training_history.npz", deterministic=True, episodes=0)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", choices=("low", "medium", "high"), required=True)
    parser.add_argument(
        "--output_root",
        type=Path,
        default=ROOT / "journal_results" / "v6-baselines" / "wu_astar_pso",
    )
    parser.add_argument("--objective", choices=("mission", "energy"), default="energy")
    parser.add_argument(
        "--planning_rate_source",
        choices=("none", "g2a_rsrp", "a2g"),
        default="none",
        help="rate model used only by the PSO order objective",
    )
    parser.add_argument(
        "--constraint_mode",
        choices=("p3_budget", "p3_budget_exact", "hard"),
        default="p3_budget",
        help="p3_budget replaces Wu's hard per-node COP block with P3 C_max<=5s; "
             "hard retains Wu's literal COP/RSRP passability",
    )
    parser.add_argument(
        "--p_threshold_dbm",
        type=float,
        default=WU_P3_ADAPTED_RSRP_THRESHOLD_DBM,
        help=(
            "worst-case RSRP floor; the P3-adapted default preserves "
            "map connectivity while final QoS remains C_max <= 5 s"
        ),
    )
    parser.add_argument("--cop_threshold", type=float, default=0.7)
    parser.add_argument(
        "--association",
        choices=("max_rsrp", "dual_quality"),
        default="dual_quality",
        help="max_rsrp follows the paper's strongest-RSRP wording; "
             "dual_quality selects the minimum COP among RSRP-feasible sectors",
    )
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--fading_seed", type=int, default=20261201)
    parser.add_argument("--particles", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=PROTOCOL.training_seed)
    args = parser.parse_args()
    report = run_level(
        level=args.level,
        output_root=args.output_root.resolve(),
        objective=args.objective,
        planning_rate_source=args.planning_rate_source,
        map_settings=WuMapSettings(
            samples=args.samples,
            fading_seed=args.fading_seed,
            p_threshold_dbm=args.p_threshold_dbm,
            cop_threshold=args.cop_threshold,
            association=args.association,
        ),
        pso_settings=WuPSOSettings(
            particles=args.particles,
            iterations=args.iterations,
            seed=args.seed,
        ),
        constraint_mode=args.constraint_mode,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    raise SystemExit(0 if report["success"] else 1)


if __name__ == "__main__":
    main()
