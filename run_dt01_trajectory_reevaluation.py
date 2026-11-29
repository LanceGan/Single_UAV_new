"""Resample retained deterministic trajectories on the 0.1 s evaluation grid."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
from pathlib import Path

import numpy as np

from evaluation_protocol import (
    DEFAULT_BANDWIDTH_MHZ,
    DEFAULT_EVAL_DELTA_T_S,
    TRAINING_CONTROL_INTERVAL_S,
    equivalent_step_count,
)
from training_config import load_fixed_payloads
from World import World


ROOT = Path(__file__).resolve().parent
START = np.array([2.62, 2.65], dtype=float)
END = np.array([18.95, 11.12], dtype=float)
BASE_STATIONS = np.array(
    [
        [4.77, 4.56, 0.25],
        [14.89, 4.89, 0.25],
        [4.63, 13.78, 0.25],
        [13.48, 14.89, 0.25],
    ],
    dtype=float,
)

METHODS = {
    "mco-astar": {
        "source": ROOT / "journal_results" / "v5-dt01-b20-control0p5" / "mco-astar",
        "display": "MCO-A* adaptation",
        "variant": "baseline",
    },
    "communication-tsp-ca-td3": {
        "source": ROOT / "journal_results" / "v5-mac" / "E5" / "communication_tsp_ca_td3",
        "display": "Communication-oriented TSP+CA-TD3",
        "variant": "A",
    },
    "dual-map-astar": {
        "source": ROOT / "journal_results" / "v5-dt01-b20-control0p5" / "dual-map-astar",
        "display": "Dual-map A*",
        "variant": "A",
    },
    "e4-low-qos5": {
        "source": ROOT / "sync_bundles" / "v4_eval_best_actors",
        "display": "E4 QoS 5",
        "variant": "A",
        "trajectory_path": ROOT / "sync_bundles" / "v4_eval_best_actors" / "low_qos5_trajectory.npz",
        "metrics_path": ROOT / "sync_bundles" / "v4_eval_best_actors" / "low_qos5_metrics.json",
        "inspection_order": [1, 6, 2, 3, 5, 4],
        "total_steps": 2000,
    },
}


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _build_world(level, order, *, delta_t, total_steps, bandwidth_mhz, variant):
    payloads = np.asarray(load_fixed_payloads(level), dtype=float)
    with contextlib.redirect_stdout(io.StringIO()):
        world = World(
            length=20,
            width=20,
            uav_num=1,
            dist_max=0.5 * float(delta_t),
            delta_t=float(delta_t),
            t=int(total_steps),
            uav_h=1.0,
            data_sizes=payloads,
            outage_max_s=6.0,
            ini_loc=START.tolist(),
            end_loc=END.tolist(),
            users_name=str(ROOT / "results" / "datas" / "Users_6.txt"),
            BS_loc=BASE_STATIONS,
            traverse_sequence=list(order),
            variant=variant,
            qos_enforcement="continue",
            bandwidth_mhz=float(bandwidth_mhz),
        )
    return world, payloads


def _replay(level, method_id, *, delta_t, bandwidth_mhz, output):
    method = METHODS[method_id]
    source_dir = Path(method["source"]) / level
    trajectory_path = Path(
        method.get("trajectory_path", source_dir / "trajectory.npz")
    )
    metrics_path = Path(method.get("metrics_path", source_dir / "metrics.json"))
    old_trace = np.load(trajectory_path)
    old_metrics = _read_json(metrics_path)
    source_config_path = Path(method["source"]) / "run_config.json"
    source_config = _read_json(source_config_path) if source_config_path.is_file() else {}
    order = tuple(
        int(value)
        for value in method.get("inspection_order", old_metrics.get(
            "inspection_order",
            source_config.get(
                "inspection_order", [1, 6, 5, 2, 3, 4]
            ),
        ))
    )
    source_total_steps = int(
        method.get(
            "total_steps",
            source_config.get("total_steps", 2000),
        )
    )
    total_steps = equivalent_step_count(
        source_total_steps,
        source_delta_t_s=TRAINING_CONTROL_INTERVAL_S,
        target_delta_t_s=delta_t,
    )
    repeats = int(round(TRAINING_CONTROL_INTERVAL_S / float(delta_t)))
    world, payloads = _build_world(
        level,
        order,
        delta_t=delta_t,
        total_steps=total_steps,
        bandwidth_mhz=bandwidth_mhz,
        variant=method["variant"],
    )
    with contextlib.redirect_stdout(io.StringIO()):
        state, step = world.reset()

    positions = np.asarray(old_trace["positions"], dtype=float)
    old_actions = (
        np.asarray(old_trace["actions"], dtype=float)
        if "actions" in old_trace.files
        else None
    )
    if old_actions is not None and len(positions) != len(old_actions):
        raise ValueError("legacy trajectory positions and actions must align")
    positions_out = [positions[0].tolist()]
    times = [0.0]
    outage = [0.0]
    total_outage = [0.0]
    current_outage = [0.0]
    pending = [float(world.data_size)]
    visited = [int(world.Traverse_order)]
    actions_out = [[0.0, 0.0]]
    uploaded_mb = 0.0
    flight_distance_m = 0.0
    total_reward = 0.0
    done = False
    terminal = False

    def action_steps():
        if old_actions is not None:
            for old_action in old_actions[1:]:
                absolute = world.action_to_absolute(
                    np.asarray(old_action, dtype=float)
                )
                for _ in range(repeats):
                    yield float(absolute[0]), float(old_action[1]) / repeats
            return
        for start, destination in zip(positions[:-1], positions[1:]):
            displacement = destination - start
            distance = float(np.linalg.norm(displacement))
            heading = (
                math.atan2(displacement[1], displacement[0])
                if distance > 1e-12
                else 0.0
            )
            for _ in range(repeats):
                yield heading, distance / repeats

    for heading, sub_distance in action_steps():
        if done:
            break
        action = world.absolute_to_action(
            np.array([heading, sub_distance], dtype=float)
        )
        previous = np.array([world.UAVs[0].x, world.UAVs[0].y])
        with contextlib.redirect_stdout(io.StringIO()):
            state, reward, done, step, terminal = world.step_inside(
                action, state, step
            )
        current = np.array([world.UAVs[0].x, world.UAVs[0].y])
        flight_distance_m += float(np.linalg.norm(current - previous) * 100.0)
        uploaded_mb += float(world.last_uploaded_data)
        total_reward += float(reward)
        positions_out.append(current.tolist())
        times.append(float(step * world.delta_T))
        outage.append(float(world.max_contiguous_outage_s))
        total_outage.append(float(world.out_time))
        current_outage.append(float(world.current_contiguous_outage_s))
        pending.append(float(world.data_size))
        visited.append(int(world.Traverse_order))
        actions_out.append(action.tolist())

    expected_upload = float(payloads.sum())
    mission_complete = bool(
        terminal
        and uploaded_mb >= expected_upload - 1e-7
        and world.Traverse_order >= len(order)
    )
    qos_feasible = bool(
        mission_complete and world.max_contiguous_outage_s <= world.outage_max_s
    )
    objective = (
        float(step * world.delta_T + world.trans_delay * world.delta_T)
        if mission_complete
        else None
    )
    report = {
        "method": method["display"],
        "level": level,
        "success": qos_feasible,
        "mission_complete": mission_complete,
        "qos_feasible": qos_feasible,
        "termination_reason": (
            "success"
            if qos_feasible
            else "qos_violation"
            if mission_complete
            else "incomplete"
        ),
        "task_time_s": float(step * world.delta_T),
        "transmission_delay_s": float(world.trans_delay * world.delta_T),
        "objective_s": objective,
        "outage_time_s": float(world.max_contiguous_outage_s),
        "total_outage_time_s": float(world.out_time),
        "visited_inspection_points": int(world.Traverse_order),
        "expected_inspection_points": len(order),
        "uploaded_mb": float(uploaded_mb),
        "expected_upload_mb": expected_upload,
        "flight_distance_m": flight_distance_m,
        "trajectory_steps": int(step),
        "mission_horizon_s": total_steps * float(delta_t),
        "evaluation_delta_t_s": float(delta_t),
        "policy_interval_s": TRAINING_CONTROL_INTERVAL_S,
        "action_repeat_slots": repeats,
        "bandwidth_mhz": float(bandwidth_mhz),
        "data_rate_unit": "MB/s",
        "inspection_order": list(order),
        "metric_scope": (
            "retained 0.5 s trajectory resampled at 0.1 s; upload and outage "
            "accounting rerun with 20 MHz and MB/s conversion"
        ),
        "source_trajectory": str(trajectory_path.resolve()),
        "total_return": total_reward,
    }
    target = Path(output) / method_id / level
    target.mkdir(parents=True, exist_ok=True)
    (target / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    np.savez(
        target / "trajectory.npz",
        positions=np.asarray(positions_out),
        time_s=np.asarray(times),
        outage_s=np.asarray(outage),
        total_outage_s=np.asarray(total_outage),
        current_contiguous_outage_s=np.asarray(current_outage),
        pending_mb=np.asarray(pending),
        visited_points=np.asarray(visited, dtype=int),
        actions=np.asarray(actions_out),
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=tuple(METHODS),
        default=tuple(METHODS),
    )
    parser.add_argument(
        "--levels",
        nargs="+",
        choices=("low", "medium", "high"),
        default=("low", "medium", "high"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "journal_results" / "v5-dt01-b20-eval" / "trajectory_replay",
    )
    parser.add_argument("--delta-t", type=float, default=DEFAULT_EVAL_DELTA_T_S)
    parser.add_argument("--bandwidth-mhz", type=float, default=DEFAULT_BANDWIDTH_MHZ)
    args = parser.parse_args()
    records = [
        _replay(
            level,
            method_id,
            delta_t=args.delta_t,
            bandwidth_mhz=args.bandwidth_mhz,
            output=args.output.resolve(),
        )
        for method_id in args.methods
        for level in args.levels
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps({"protocol": vars(args) | {"output": str(args.output)}, "records": records},
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    for record in records:
        print(
            json.dumps(
                {
                    "method": record["method"],
                    "level": record["level"],
                    "complete": record["mission_complete"],
                    "feasible": record["qos_feasible"],
                    "objective_s": record["objective_s"],
                    "outage_s": record["outage_time_s"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
