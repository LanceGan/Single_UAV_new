#!/usr/bin/env python3
"""Export the frozen B20 E5 eight-algorithm comparison dataset."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from evaluate_d3qn import (
    evaluate_checkpoint as evaluate_d3qn_checkpoint,
    load_d3qn_run_context,
)
from evaluate_policy import (
    checkpoint_paths,
    evaluate_checkpoint,
    load_run_context,
)
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
SINGLE_UAV_ROOT = Path(
    os.environ.get(
        "SINGLE_UAV_ROOT",
        "/Users/ganruijie.1/grj/Single_UAV_final_mac",
    )
)
MATERIALIZED = Path(
    os.environ.get(
        "B20_SOURCE_ROOT",
        str(
            ROOT
            if (
                ROOT / "sync_bundles/win1_e5_official"
            ).is_dir()
            else ROOT.parent
        ),
    )
)
MAC_RUNS = (
    SINGLE_UAV_ROOT
    / "journal_results/e5-official-v3-repair-formal/mac"
)
OUTPUT = Path(
    os.environ.get(
        "B20_OUTPUT",
        str(SINGLE_UAV_ROOT / "journal_results/b20-eight-algorithms"),
    )
)
LEVELS = ("low", "medium", "high")
METHODS = (
    "DRM-HO",
    "Communication-TSP + CA-TD3",
    "Distance-TSP + CA-TD3",
    "MCO-A* + EEAP-PSO",
    "EEGA + TD3",
    "CAPUD-inspired PPO",
    "SA-D3QN",
    "Wu A* + PSO",
)
SOURCE_REVISIONS = {
    "win1": "38ba95c0edd0bd21c96e303f312daf93cdee05ba",
    "win2": "3324a8ec24f5bf7b93392285a587f88ffcdf7937",
    "mac": "4818b72825918a583484dbd912f5546f8c3589ea working tree",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha256_if_file(path: Path | None) -> str | None:
    return _sha256(path) if path is not None and Path(path).is_file() else None


def _slug(value: str) -> str:
    text = value.lower()
    text = text.replace("mco-a*", "mco-astar")
    text = text.replace("wu-a*", "wu-astar")
    text = text.replace(" + ", "-")
    text = text.replace("*", "astar")
    return "".join(char for char in text if char.isalnum() or char in "-_")


def _eval_best(run_dir: Path) -> dict:
    payload = json.loads(
        (run_dir / "eval_history.json").read_text(encoding="utf-8")
    )
    best = payload.get("eval_best") or payload.get("best")
    if not isinstance(best, dict) or not best:
        raise ValueError(f"missing eval_best in {run_dir}")
    return best


def _assert_report_matches(
    report: dict,
    saved: dict,
    *,
    time_tolerance_s: float = 1e-6,
    outage_tolerance_s: float = 1e-6,
) -> None:
    for key, tolerance in (
        ("task_time_s", time_tolerance_s),
        ("transmission_delay_s", 1e-6),
        ("uploaded_mb", 1e-6),
        ("outage_time_s", outage_tolerance_s),
    ):
        if saved.get(key) is None or not math.isclose(
            float(report[key]),
            float(saved[key]),
            rel_tol=0.0,
            abs_tol=tolerance,
        ):
            raise ValueError(f"re-evaluation mismatch for {key}")
    for key in (
        "visited_inspection_points",
        "expected_inspection_points",
        "mission_complete",
        "qos_feasible",
        "termination_reason",
    ):
        if report.get(key) != saved.get(key):
            raise ValueError(f"re-evaluation mismatch for {key}")


def _normalized_trace(trace: dict) -> dict:
    positions_key = (
        "positions"
        if "positions" in trace
        else "positions_world"
        if "positions_world" in trace
        else None
    )
    if positions_key is None:
        raise ValueError("trajectory has no positions/positions_world array")
    time_key = "time_s" if "time_s" in trace else "time"
    if time_key not in trace:
        raise ValueError("trajectory has no time_s/time array")
    normalized = {
        "positions_m": np.asarray(trace[positions_key], dtype=float) * 100.0,
        "time_s": np.asarray(trace[time_key], dtype=float),
    }
    for key in (
        "actions",
        "outage_s",
        "current_contiguous_outage_s",
        "total_outage_s",
        "pending_mb",
        "visited_points",
        "a2g_snr_db",
        "g2a_outage_probability",
    ):
        if key in trace:
            normalized[key] = np.asarray(trace[key])
    return normalized


def _save_trace(method: str, level: str, trace: dict) -> tuple[Path, dict]:
    normalized = _normalized_trace(trace)
    target = OUTPUT / "trajectories" / f"{_slug(method)}_{level}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **normalized)
    return target, normalized


def _canonical(
    *,
    method: str,
    level: str,
    machine: str,
    source_path: Path,
    saved: dict,
    trace: dict,
    actor: Path | None,
    trajectory_source: Path,
    best_episode,
    success: bool | None = None,
    replay_report: dict | None = None,
    trajectory_source_kind: str = "learning_replay",
) -> dict:
    measured = saved
    task_time = measured.get("task_time_s")
    delay = measured.get("transmission_delay_s")
    objective = (
        float(task_time) + float(delay)
        if task_time is not None and delay is not None
        else measured.get("objective_s")
    )
    actual_success = (
        bool(success)
        if success is not None
        else bool(measured.get("success", measured.get("mission_complete")))
    )
    return {
        "method": method,
        "level": level,
        "source_machine": machine,
        "source_revision": SOURCE_REVISIONS[machine],
        "source_path": str(source_path.resolve()),
        "protocol_version": PROTOCOL.version,
        "bandwidth_mhz": PROTOCOL.bandwidth_mhz,
        "delta_t_s": PROTOCOL.delta_t_s,
        "mission_horizon_s": PROTOCOL.mission_horizon_s,
        "g2a_sinr_threshold_db": PROTOCOL.g2a_sinr_threshold_db,
        "outage_budget_protocol_s": PROTOCOL.outage_budget_s,
        "map_hashes": measured.get("map_hashes", saved.get("map_hashes", {})),
        "best_episode": best_episode,
        "success": actual_success,
        "task_time_s": task_time,
        "transmission_delay_s": delay,
        "objective_s": objective,
        "T_s": task_time,
        "tau_s": delay,
        "T_plus_tau_s": objective,
        "max_contiguous_outage_s": measured.get(
            "max_continuous_outage_s",
            measured.get("outage_time_s"),
        ),
        "cumulative_outage_s": measured.get(
            "cumulative_probability_integral_s",
            measured.get(
                "total_outage_time_s",
                measured.get("total_outage_s"),
            ),
        ),
        "outage_budget_s": measured.get(
            "outage_limit_s",
            measured.get("outage_max_s", PROTOCOL.outage_budget_s),
        ),
        "visited_inspection_points": measured.get(
            "visited_inspection_points"
        ),
        "expected_inspection_points": measured.get(
            "expected_inspection_points",
            len(measured.get("inspection_order", PROTOCOL.inspection_xy_m)),
        ),
        "uploaded_mb": measured.get("uploaded_mb"),
        "expected_upload_mb": measured.get("expected_upload_mb"),
        "mission_complete": bool(measured.get("mission_complete")),
        "qos_feasible": bool(measured.get("qos_feasible")),
        "constraint_satisfied": bool(
            measured.get(
                "constraint_satisfied",
                measured.get("qos_feasible"),
            )
        ),
        "termination_reason": measured.get("termination_reason"),
        "flight_distance_m": measured.get("flight_distance_m"),
        "trajectory_steps": measured.get("trajectory_steps"),
        "average_speed_mps": measured.get("average_speed_mps"),
        "policy_mode": measured.get("policy_mode"),
        "inspection_order": list(
            measured.get(
                "inspection_order",
                trace.get("inspection_order", []),
            )
        ),
        "eval_history_task_time_s": saved.get("task_time_s"),
        "eval_history_transmission_delay_s": saved.get(
            "transmission_delay_s"
        ),
        "eval_history_max_contiguous_outage_s": saved.get(
            "outage_time_s",
            saved.get("max_continuous_outage_s"),
        ),
        "actor_path": str(actor.resolve()) if actor is not None else None,
        "actor_sha256": _sha256_if_file(actor),
        "source_eval_history_sha256": _sha256_if_file(
            source_path / "eval_history.json"
        ),
        "source_run_config_sha256": _sha256_if_file(
            source_path / "run_config.json"
        ),
        "trajectory_source_kind": trajectory_source_kind,
        "trajectory_source": str(trajectory_source.resolve()),
        "trajectory_sha256": _sha256(trajectory_source),
        "replay_task_time_s": replay_report.get("task_time_s")
        if replay_report
        else None,
        "replay_task_time_delta_s": (
            float(replay_report["task_time_s"]) - float(task_time)
            if replay_report and replay_report.get("task_time_s") is not None
            and task_time is not None
            else None
        ),
        "replay_transmission_delay_s": replay_report.get(
            "transmission_delay_s"
        )
        if replay_report
        else None,
        "replay_max_contiguous_outage_s": replay_report.get(
            "max_continuous_outage_s",
            replay_report.get("outage_time_s"),
        )
        if replay_report
        else None,
        "replay_uploaded_mb": replay_report.get("uploaded_mb")
        if replay_report
        else None,
        "replay_visited_inspection_points": replay_report.get(
            "visited_inspection_points"
        )
        if replay_report
        else None,
        "replay_termination_reason": replay_report.get("termination_reason")
        if replay_report
        else None,
    }


def _continuous_run(
    *,
    method: str,
    machine: str,
    level: str,
    run_dir: Path,
    actor: Path,
) -> tuple[dict, dict, dict]:
    saved = _eval_best(run_dir)
    context = load_run_context(run_dir)
    if machine == "win1":
        # Win1 actors were trained/evaluated before the navigation floor/goal
        # fields were added to RunContext. Reproduce the historical defaults.
        context = replace(
            context,
            navigation_speed_floor_mps=0.0,
            navigation_goal_radius_m=10.0,
        )
    report, trace = evaluate_checkpoint(context, actor)
    _assert_report_matches(
        report,
        saved,
        time_tolerance_s=0.5 if machine == "win1" else 1e-6,
        outage_tolerance_s=0.01 if machine == "win1" else 1e-6,
    )
    return saved, report, trace


def _d3qn_run(
    *,
    method: str,
    machine: str,
    level: str,
    run_dir: Path,
    actor: Path,
) -> tuple[dict, dict, dict]:
    saved = _eval_best(run_dir)
    context = load_d3qn_run_context(run_dir)
    report, trace = evaluate_d3qn_checkpoint(context, actor)
    _assert_report_matches(report, saved)
    return saved, report, trace


def _deterministic(
    *,
    method: str,
    machine: str,
    level: str,
    source_path: Path,
    metrics_path: Path,
    trajectory_path: Path,
) -> tuple[dict, dict, dict]:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    with np.load(trajectory_path) as payload:
        trace = {key: np.asarray(payload[key]) for key in payload.files}
    normalized = _normalized_trace(trace)
    if not math.isclose(
        float(normalized["time_s"][-1]),
        float(metrics["task_time_s"]),
        rel_tol=0.0,
        abs_tol=1e-6,
    ):
        raise ValueError(f"trajectory duration mismatch in {trajectory_path}")
    trajectory_steps = int(metrics.get("trajectory_steps", -1))
    if (
        trajectory_steps >= 0
        and trajectory_steps != len(normalized["time_s"]) - 1
    ):
        raise ValueError(f"trajectory step count mismatch in {trajectory_path}")
    saved_trace, _ = _save_trace(method, level, trace)
    record = _canonical(
        method=method,
        level=level,
        machine=machine,
        source_path=source_path,
        saved=metrics,
        trace=normalized,
        actor=None,
        trajectory_source=saved_trace,
        best_episode=None,
        replay_report=metrics,
        trajectory_source_kind="provided_deterministic",
    )
    return metrics, normalized, record


def _write_markdown(records: list[dict], target: Path) -> None:
    lines = [
        "# B20 eight-algorithm E5 results",
        "",
        (
            "All values below come from the frozen `paper-final-v1` protocol "
            "with 20 MHz bandwidth and eight inspection points. Learning "
            "results were replayed from `eval_best`; deterministic results "
            "were read from their validated run bundles."
        ),
        "",
        (
            "| Method | Load | Best ep. | T (s) | tau (s) | T+tau (s) | "
            "Max contiguous outage (s) | Cumulative outage (s) | Visits | "
            "Upload (MB) | Complete | QoS | Order |"
        ),
        (
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
            ":---:|:---:|---|"
        ),
    ]
    for row in records:
        order = ", ".join(str(item) for item in row["inspection_order"])
        lines.append(
            "| {method} | {level} | {best_episode} | {T_s:.1f} | "
            "{tau_s:.1f} | {T_plus_tau_s:.1f} | "
            "{max_contiguous_outage_s:.6f} | {cumulative_outage_s:.6f} | "
            "{visited_inspection_points}/{expected_inspection_points} | "
            "{uploaded_mb:.1f}/{expected_upload_mb:.1f} | "
            "{mission_complete} | {qos_feasible} | {order} |".format(
                order=order,
                **row,
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation guard",
            "",
            "- Infeasible here means the contiguous-outage QoS budget was "
            "violated, or the run did not complete the required upload.",
            "- `mission_complete` and `qos_feasible` are separate fields.",
            "- MCO-A* and Wu A* freeze one deterministic route per load; their "
            "flight time and outage trajectory can therefore repeat across "
            "load levels while transmission delay changes.",
            "",
        ]
    )
    target.write_text("\n".join(lines), encoding="utf-8")


def _write_provenance(target: Path) -> None:
    payload = {
        "schema": "b20-eight-algorithm-provenance-v1",
        "protocol_version": PROTOCOL.version,
        "bandwidth_mhz": PROTOCOL.bandwidth_mhz,
        "coordinate_conversion": "positions_m = positions_world * 100",
        "evaluation_policy": "deterministic actor only; no MapGuide or noise",
        "sources": {
            "win1": {
                "bundle": "e5-official-v2/win1 + win1_e5_official actors",
                "methods": ["DRM-HO", "CAPUD-inspired PPO"],
            },
            "win2": {
                "bundle": "e5-official-v2-repair/win2",
                "methods": [
                    "Distance-TSP + CA-TD3",
                    "SA-D3QN",
                    "MCO-A* + EEAP-PSO",
                ],
            },
            "mac": {
                "bundle": "e5-official-v3-repair-formal/mac",
                "methods": [
                    "Communication-TSP + CA-TD3",
                    "EEGA + TD3",
                    "Wu A* + PSO",
                ],
            },
        },
        "notes": [
            "Mac and Win2 B20 artifacts were generated from the code line at "
            "or after commit 4818b72825918a583484dbd912f5546f8c3589ea.",
            "Win2 INDEX.json declares commit "
            "31c2790c95494621eed0a5dd7c670121a9278d21. Its JSON hashes were "
            "created with CRLF bytes; Git LF normalization explains the JSON "
            "manifest mismatch. Actor and trajectory binary hashes match.",
            "Win1 artifacts branch from c3a40d3 and were generated before the "
            "later navigation-floor/goal-radius additions. Their historical "
            "evaluation defaults were used for replay; CPU replay differs from "
            "the saved Windows metrics by at most 0.2 s in task time.",
            "Mac Wu A* results predate the later B10 switch and were not "
            "reinterpreted with current B10 code or maps.",
        ],
    }
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = []
    arrays = {}

    win1 = MATERIALIZED / "journal_results/e5-official-v2/win1"
    win1_bundle = MATERIALIZED / "sync_bundles/win1_e5_official"
    win2 = MATERIALIZED / "sync_bundles/e5-official-v2-repair/win2"

    for method, pipeline, algorithm, bundle_prefix in (
        ("DRM-HO", "drm_ho", "td3_bc", "drm_ho"),
        ("CAPUD-inspired PPO", "capud_priga_ppo", "ppo", "capud"),
    ):
        for level in LEVELS:
            run_dir = win1 / pipeline / "baseline" / level / algorithm
            actor = win1_bundle / f"{bundle_prefix}_{level}_actor.pth"
            saved, replay, trace = _continuous_run(
                method=method,
                machine="win1",
                level=level,
                run_dir=run_dir,
                actor=actor,
            )
            saved_trace, normalized = _save_trace(method, level, trace)
            key = f"{method}|{level}"
            arrays[f"{key}|positions_m"] = normalized["positions_m"]
            arrays[f"{key}|time_s"] = normalized["time_s"]
            records.append(
                _canonical(
                    method=method,
                    level=level,
                    machine="win1",
                    source_path=run_dir,
                    saved=saved,
                    trace=normalized,
                    actor=actor,
                    trajectory_source=saved_trace,
                    best_episode=int(saved["episode"]),
                    replay_report=replay,
                )
            )

    for method, run_id, runner, extension in (
        ("Distance-TSP + CA-TD3", "distance_tsp_ca_td3", _continuous_run, "pth"),
        ("SA-D3QN", "sa_d3qn", _d3qn_run, "pt"),
    ):
        for level in LEVELS:
            bundle_id = f"{run_id}-{level}"
            run_dir = win2 / bundle_id
            actor = run_dir / f"actor_eval_best.{extension}"
            saved, replay, trace = runner(
                method=method,
                machine="win2",
                level=level,
                run_dir=run_dir,
                actor=actor,
            )
            saved_trace, normalized = _save_trace(method, level, trace)
            key = f"{method}|{level}"
            arrays[f"{key}|positions_m"] = normalized["positions_m"]
            arrays[f"{key}|time_s"] = normalized["time_s"]
            records.append(
                _canonical(
                    method=method,
                    level=level,
                    machine="win2",
                    source_path=run_dir,
                    saved=saved,
                    trace=normalized,
                    actor=actor,
                    trajectory_source=saved_trace,
                    best_episode=int(saved["episode"]),
                    replay_report=replay,
                )
            )

    for method, pipeline, algorithm in (
        ("Communication-TSP + CA-TD3", "communication_tsp_ca_td3", "td3_bc"),
        ("EEGA + TD3", "eega_td3", "td3"),
    ):
        for level in LEVELS:
            run_dir = MAC_RUNS / pipeline / "baseline" / level / algorithm
            context = load_run_context(run_dir)
            selected_episode = int(_eval_best(run_dir)["episode"])
            actor = checkpoint_paths(
                run_dir,
                algorithm,
                selected_episode,
            )["eval_best"]
            saved, replay, trace = _continuous_run(
                method=method,
                machine="mac",
                level=level,
                run_dir=run_dir,
                actor=actor,
            )
            saved_trace, normalized = _save_trace(method, level, trace)
            key = f"{method}|{level}"
            arrays[f"{key}|positions_m"] = normalized["positions_m"]
            arrays[f"{key}|time_s"] = normalized["time_s"]
            records.append(
                _canonical(
                    method=method,
                    level=level,
                    machine="mac",
                    source_path=run_dir,
                    saved=saved,
                    trace=normalized,
                    actor=actor,
                    trajectory_source=saved_trace,
                    best_episode=int(saved["episode"]),
                    replay_report=replay,
                )
            )

    for level in LEVELS:
        bundle = win2 / f"mco_astar_eeap_pso-{level}"
        metrics, trace, record = _deterministic(
            method="MCO-A* + EEAP-PSO",
            machine="win2",
            level=level,
            source_path=bundle,
            metrics_path=bundle / "metrics.json",
            trajectory_path=bundle / "trajectory.npz",
        )
        key = f"{record['method']}|{level}"
        arrays[f"{key}|positions_m"] = trace["positions_m"]
        arrays[f"{key}|time_s"] = trace["time_s"]
        records.append(record)

        wu = MAC_RUNS / "wu_astar_pso" / level
        metrics, trace, record = _deterministic(
            method="Wu A* + PSO",
            machine="mac",
            level=level,
            source_path=wu,
            metrics_path=wu / "metrics.json",
            trajectory_path=wu / "trajectory.npz",
        )
        key = f"{record['method']}|{level}"
        arrays[f"{key}|positions_m"] = trace["positions_m"]
        arrays[f"{key}|time_s"] = trace["time_s"]
        records.append(record)

    np.savez_compressed(OUTPUT / "trajectories.npz", **arrays)
    records.sort(key=lambda row: (METHODS.index(row["method"]), LEVELS.index(row["level"])))
    assert len(records) == 24
    assert len({(row["method"], row["level"]) for row in records}) == 24
    assert len({row["method"] for row in records}) == 8
    assert {row["level"] for row in records} == set(LEVELS)
    assert all(row["expected_inspection_points"] == 8 for row in records)
    assert all(row["expected_upload_mb"] is not None for row in records)
    (OUTPUT / "metrics.json").write_text(
        json.dumps(
            {
                "schema": "b20-eight-algorithm-metrics-v1",
                "protocol_version": PROTOCOL.version,
                "bandwidth_mhz": PROTOCOL.bandwidth_mhz,
                "map_directory": PROTOCOL.map_directory,
                "protocol": asdict(PROTOCOL),
                "records": records,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    columns = list(records[0])
    with (OUTPUT / "metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    _write_markdown(records, OUTPUT / "metrics.md")
    _write_provenance(OUTPUT / "provenance.json")
    print(
        json.dumps(
            {
                "output": str(OUTPUT),
                "records": len(records),
                "trajectory_arrays": len(arrays),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
