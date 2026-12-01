"""Stage-0 acceptance run for the frozen final simulation protocol."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from World import World
from map_guidance import MapGuide
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "journal_results" / "v6-stage0",
    )
    parser.add_argument("--level", choices=("low", "medium", "high"), default="low")
    parser.add_argument(
        "--order",
        default="1,2,3,4,5,6,7,8",
        help="comma-separated inspection-point IDs for the deterministic acceptance replay",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    order = [int(value) for value in args.order.split(",") if value.strip()]
    if sorted(order) != list(range(1, 9)):
        raise ValueError("acceptance order must contain inspection points 1 through 8 exactly once")

    map_dir = Path(PROTOCOL.map_directory)
    map_paths = {
        "G2A_SHA256": map_dir / "RadioMap_G2A.npz",
        "A2G_SHA256": map_dir / "RadioMap_A2G.npz",
    }
    payloads = PROTOCOL.payloads(args.level)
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
        traverse_sequence=order,
        outage_probability_threshold=PROTOCOL.outage_probability_threshold,
        qos_enforcement="continue",
        bandwidth_mhz=PROTOCOL.bandwidth_mhz,
        protocol_mode="final",
    )
    inspection_outage = [
        world.get_g2a_outage_probability(np.asarray(point).reshape(1, 2) / 100.0)
        for point in PROTOCOL.inspection_xy_m
    ]
    with contextlib.redirect_stdout(io.StringIO()):
        state, step = world.reset()
        guide = MapGuide(world)
        trace = [[world.UAVs[0].x, world.UAVs[0].y, 0.0, 0.0, 0.0]]
        uploaded = 0.0
        done = terminal = False
        while not done:
            state, _, done, step, terminal = world.step_inside(
                guide.action(), state, step
            )
            uploaded += world.last_uploaded_data
            trace.append(
                [
                    world.UAVs[0].x,
                    world.UAVs[0].y,
                    step * world.delta_T,
                    world.current_contiguous_outage_s,
                    world.max_contiguous_outage_s,
                ]
            )

    mission_complete = bool(
        terminal
        and world.Traverse_order == len(order)
        and uploaded >= float(payloads.sum()) - 1e-7
    )
    report = {
        "status": "pass" if mission_complete else "fail",
        "protocol_version": PROTOCOL.version,
        "protocol": PROTOCOL.as_dict(),
        "level": args.level,
        "order": order,
        "payloads_mb": payloads.tolist(),
        "payload_total_mb": float(payloads.sum()),
        "map_directory": str(map_dir),
        "map_hashes": {
            key: _sha256(path)
            for key, path in map_paths.items()
        },
        "inspection_outage_probability": inspection_outage,
        "inspection_outage_max": float(max(inspection_outage)),
        "inspection_points_below_0p1": bool(max(inspection_outage) < 0.1),
        "action_schema": "[speed_mps, absolute_heading_rad]",
        "delta_t_s": PROTOCOL.delta_t_s,
        "steps": int(step),
        "task_time_s": float(step * world.delta_T),
        "mission_horizon_s": PROTOCOL.mission_horizon_s,
        "mission_complete": mission_complete,
        "terminal": bool(terminal),
        "visited_inspection_points": int(world.Traverse_order),
        "uploaded_mb": float(uploaded),
        "max_continuous_outage_s": float(world.max_contiguous_outage_s),
        "cumulative_probability_integral_s": float(world.out_time),
        "qos_violation": bool(world.qos_violated),
        "qos_feasible": bool(
            mission_complete
            and world.max_contiguous_outage_s <= PROTOCOL.outage_budget_s
        ),
        "boundary_clips": int(world.boundary_clip_count),
        "map_boundary_clipped_queries": int(world.radio_maps.boundary_clip_count),
        "final_step_diagonal_m": float(
            np.hypot(*(np.asarray(trace[-1][:2]) - np.asarray(trace[-2][:2]))) * 100.0
        ),
    }
    (output / "environment_acceptance.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    np.savez(
        output / "environment_acceptance_trace.npz",
        trajectory_world=np.asarray(trace, dtype=float),
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    raise SystemExit(0 if report["qos_feasible"] else 1)


if __name__ == "__main__":
    main()
