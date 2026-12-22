#!/usr/bin/env python3
"""Re-evaluate retained final assets with probability-weighted outage episodes.

Two distinct deterministic calculations are produced:

1. ``existing_trace_recompute`` keeps every historical trajectory unchanged
   and re-applies the probability-weighted continuous-outage rule to its
   logged G2A probabilities.
2. ``eval_best_actor_replay`` reloads each retained eval-best actor and runs a
   deterministic rollout in the updated World.  Because the actor observes the
   current continuous-outage state, its actions can change even though no
   network is retrained.

The original binary-threshold result directories are never modified.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from evaluate_d3qn import (
    evaluate_checkpoint as evaluate_d3qn_checkpoint,
    load_d3qn_run_context,
)
from evaluate_policy import (
    evaluate_checkpoint as evaluate_continuous_checkpoint,
    load_run_context,
)
from evaluation_protocol import (
    CONTIGUOUS_OUTAGE_MODE,
    probability_weighted_contiguous_outage_trace,
)
from final_sequences import solve_final_priga
from journal.final_radio_maps import FinalRadioMaps
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = ROOT / "journal_results"
E5_ROOT = RESULTS_ROOT / "e5-final-v13-all-results-v1"
E1_ROOT = RESULTS_ROOT / "e1-fixed-priga-v13-results-v1"
E2_ROOT = RESULTS_ROOT / "e2-ca-td3-inspection-orders-v1"
E3_ROOT = RESULTS_ROOT / "e5-v25-drm-a2g-blind-ablation-short-100ep-v1"
QOS_ROOT = RESULTS_ROOT / "e5-v26-drm-qos-scan-v13-1000ep-v1"
DEFAULT_OUTPUT = (
    RESULTS_ROOT / "probability-weighted-contiguous-outage-replay-v1"
)

LEVELS = ("low", "medium", "high")
PRIGA_ORDER = (1, 8, 6, 5, 3, 2, 7, 4)
E5_METHODS = (
    ("drm_ho", "DRM-HO", "actor_eval_best.pth"),
    (
        "distance_tsp_ca_td3",
        "Distance-TSP + CA-TD3",
        "actor_eval_best.pth",
    ),
    ("eega_td3", "EEGA + TD3", "actor_eval_best.pth"),
    (
        "capud_g2a_tsp_ppo",
        "CAPUD-inspired PPO",
        "actor_eval_best.pth",
    ),
    ("sa_d3qn", "SA-D3QN", "actor_eval_best.pt"),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


@dataclass(frozen=True)
class TraceJob:
    section: str
    method_id: str
    method: str
    level: str
    metrics_path: str
    trajectory_path: str
    order: tuple[int, ...] | None = None


@dataclass(frozen=True)
class ReplayJob:
    section: str
    method_id: str
    method: str
    level: str
    source_run_dir: str
    checkpoint: str
    output_dir: str
    order: tuple[int, ...] | None
    legacy_metrics_path: str | None
    legacy_history_path: str | None
    actor_source: str


def _existing_trace_jobs() -> list[TraceJob]:
    jobs: list[TraceJob] = []

    for level in LEVELS:
        directory = E5_ROOT / "drm_ho" / level
        jobs.append(
            TraceJob(
                "e3_a2g",
                "a2g_aware",
                "A2G-aware (DRM-HO)",
                level,
                str((directory / "metrics.json").resolve()),
                str((directory / "trajectory.npz").resolve()),
            )
        )

    e5 = _load_json(E5_ROOT / "summary.json")
    for record in e5["records"]:
        method_id = str(record["method_id"])
        level = str(record["level"])
        directory = E5_ROOT / method_id / level
        jobs.append(
            TraceJob(
                "e5",
                method_id,
                str(record["method"]),
                level,
                str((directory / "metrics.json").resolve()),
                str((directory / "trajectory.npz").resolve()),
            )
        )

    e1 = _load_json(E1_ROOT / "summary.json")
    for record in e1["records"]:
        jobs.append(
            TraceJob(
                "e1",
                str(record["method_id"]),
                str(record["method"]),
                str(record["level"]),
                str(Path(record["metrics_path"]).resolve()),
                str(Path(record["trajectory_path"]).resolve()),
                tuple(int(value) for value in record["inspection_order"]),
            )
        )

    e2 = _load_json(E2_ROOT / "summary.json")
    for record in e2["records"]:
        jobs.append(
            TraceJob(
                "e2",
                str(record["method_id"]),
                str(record["method"]),
                str(record["level"]),
                str(Path(record["metrics_path"]).resolve()),
                str(Path(record["trajectory_path"]).resolve()),
                tuple(int(value) for value in record["inspection_order"]),
            )
        )

    for level in LEVELS:
        directory = E3_ROOT / "blind_eval_best_trajectories" / level
        jobs.append(
            TraceJob(
                "e3_a2g",
                "a2g_blind",
                "A2G-blind",
                level,
                str((directory / "metrics.json").resolve()),
                str((directory / "trajectory.npz").resolve()),
            )
        )

    # Q=5 uses the retained E5 DRM-HO trace.  Other QoS runs did not retain a
    # complete eval-best rollout, so they are evaluated in the actor section.
    for record in e5["records"]:
        if record["method_id"] != "drm_ho":
            continue
        level = str(record["level"])
        directory = E5_ROOT / "drm_ho" / level
        jobs.append(
            TraceJob(
                "qos_scan_reference",
                "qos5",
                "Q=5 reference (DRM-HO)",
                level,
                str((directory / "metrics.json").resolve()),
                str((directory / "trajectory.npz").resolve()),
            )
        )
    return jobs


def _e2_order(method_id: str, level: str) -> tuple[int, ...]:
    source = {
        "eega_td3_order": "eega_td3",
        "sa_d3qn_order": "sa_d3qn",
        "capud_order": "capud_g2a_tsp_ppo",
        "mco_astar_order": "mco_astar_eeap_pso",
    }[method_id]
    config = _load_json(E5_ROOT / source / level / "run_config.json")
    return tuple(int(value) for value in config["order"])


def _actor_jobs(output_root: Path) -> list[ReplayJob]:
    jobs: list[ReplayJob] = []

    # E5: all retained learned eval-best actors.
    for method_id, display, checkpoint_name in E5_METHODS:
        for level in LEVELS:
            source = E5_ROOT / method_id / level
            jobs.append(
                ReplayJob(
                    "e5",
                    method_id,
                    display,
                    level,
                    str(source.resolve()),
                    str((source / checkpoint_name).resolve()),
                    str(
                        (
                            output_root
                            / "eval_best_actor_replay"
                            / "e5"
                            / method_id
                            / level
                        ).resolve()
                    ),
                    None,
                    str((source / "metrics.json").resolve()),
                    str((source / "eval_history.json").resolve()),
                    f"E5 retained eval-best actor: {method_id}/{level}",
                )
            )

    # E1: CA-TD3 duplicates E5 DRM-HO on the PRIGA order; replay the other
    # three learned actors on that common order.
    e1_sources = (
        ("eega_td3", "EEGA-TD3", "eega_td3", "actor_eval_best.pth"),
        (
            "capud_ppo",
            "CAPUD-PPO",
            "capud_g2a_tsp_ppo",
            "actor_eval_best.pth",
        ),
        ("sa_d3qn", "SA-D3QN", "sa_d3qn", "actor_eval_best.pt"),
    )
    for method_id, display, source_method, checkpoint_name in e1_sources:
        for level in LEVELS:
            source = E5_ROOT / source_method / level
            legacy = E1_ROOT / "runs" / method_id / level
            jobs.append(
                ReplayJob(
                    "e1",
                    method_id,
                    display,
                    level,
                    str(source.resolve()),
                    str((source / checkpoint_name).resolve()),
                    str(
                        (
                            output_root
                            / "eval_best_actor_replay"
                            / "e1"
                            / method_id
                            / level
                        ).resolve()
                    ),
                    PRIGA_ORDER,
                    str((legacy / "metrics.json").resolve()),
                    None,
                    f"E5 retained eval-best actor reused on E1 PRIGA order",
                )
            )

    # E2: replay the same DRM-HO CA-TD3 actor on the four alternative orders.
    e2_sources = (
        ("eega_td3_order", "EEGA-TD3"),
        ("sa_d3qn_order", "SA-D3QN"),
        ("capud_order", "CAPUD (G2A-aware TSP)"),
        ("mco_astar_order", "MCO-A*"),
    )
    for method_id, display in e2_sources:
        for level in LEVELS:
            source = E5_ROOT / "drm_ho" / level
            legacy = E2_ROOT / "orders" / method_id / "runs" / "ca_td3" / level
            jobs.append(
                ReplayJob(
                    "e2",
                    method_id,
                    display,
                    level,
                    str(source.resolve()),
                    str((source / "actor_eval_best.pth").resolve()),
                    str(
                        (
                            output_root
                            / "eval_best_actor_replay"
                            / "e2"
                            / method_id
                            / level
                        ).resolve()
                    ),
                    _e2_order(method_id, level),
                    str((legacy / "metrics.json").resolve()),
                    None,
                    "E5 DRM-HO CA-TD3 eval-best actor reused on E2 order",
                )
            )

    # E3 A2G-blind learned actors.  The aware arm reuses the E5 DRM-HO actor.
    for level in LEVELS:
        source = E3_ROOT / "drm_ho_a2g_blind" / "baseline" / level / "td3_bc"
        legacy = E3_ROOT / "blind_eval_best_trajectories" / level
        jobs.append(
            ReplayJob(
                "e3_a2g",
                "a2g_blind",
                "A2G-blind",
                level,
                str(source.resolve()),
                str(
                    (
                        source
                        / "models"
                        / "td3_bc_td3_actoreval_best.pth"
                    ).resolve()
                ),
                str(
                    (
                        output_root
                        / "eval_best_actor_replay"
                        / "e3_a2g"
                        / "a2g_blind"
                        / level
                    ).resolve()
                ),
                None,
                str((legacy / "metrics.json").resolve()),
                None,
                "retained 100-episode A2G-blind eval-best actor",
            )
        )

    # QoS sensitivity runs Q in {2,4,6,8,10}; Q=5 reuses E5 DRM-HO.
    for budget in (2, 4, 6, 8, 10):
        for level in LEVELS:
            source = (
                QOS_ROOT
                / f"qos{budget}"
                / "drm_ho"
                / "baseline"
                / level
                / "td3_bc"
            )
            jobs.append(
                ReplayJob(
                    "qos_scan",
                    f"qos{budget}",
                    f"DRM-HO (Q={budget} s)",
                    level,
                    str(source.resolve()),
                    str(
                        (
                            source
                            / "models"
                            / "td3_bc_td3_actoreval_best.pth"
                        ).resolve()
                    ),
                    str(
                        (
                            output_root
                            / "eval_best_actor_replay"
                            / "qos_scan"
                            / f"qos{budget}"
                            / level
                        ).resolve()
                    ),
                    None,
                    None,
                    str((source / "eval_history.json").resolve()),
                    f"retained QoS-scan Q={budget}s eval-best actor",
                )
            )
    return jobs


def _legacy_summary(
    *,
    metrics_path: str | None,
    history_path: str | None,
) -> dict:
    payload = {}
    if metrics_path and Path(metrics_path).is_file():
        payload = _load_json(Path(metrics_path))
    elif history_path and Path(history_path).is_file():
        history = _load_json(Path(history_path))
        payload = history.get("eval_best") or history.get("best") or {}
    return {
        "legacy_task_time_s": payload.get("task_time_s"),
        "legacy_transmission_delay_s": payload.get("transmission_delay_s"),
        "legacy_mission_complete": payload.get("mission_complete"),
        "legacy_uploaded_mb": payload.get("uploaded_mb"),
        "legacy_visited_inspection_points": payload.get(
            "visited_inspection_points"
        ),
        "legacy_max_contiguous_outage_s": payload.get(
            "outage_time_s",
            payload.get(
                "max_contiguous_outage_s",
                payload.get("max_continuous_outage_s"),
            ),
        ),
        "legacy_total_outage_time_s": payload.get("total_outage_time_s"),
        "legacy_qos_feasible": payload.get("qos_feasible"),
        "legacy_success": payload.get("success"),
        "legacy_termination_reason": payload.get("termination_reason"),
        "legacy_mean_uplink_rate_mb_s": payload.get("mean_uplink_rate_mb_s"),
    }


def _weighted_summary(report: dict) -> dict:
    return {
        "weighted_task_time_s": report.get("task_time_s"),
        "weighted_transmission_delay_s": report.get(
            "transmission_delay_s"
        ),
        "weighted_mission_complete": report.get("mission_complete"),
        "weighted_uploaded_mb": report.get("uploaded_mb"),
        "weighted_visited_inspection_points": report.get(
            "visited_inspection_points"
        ),
        "weighted_max_contiguous_outage_s": report.get(
            "outage_time_s",
            report.get("max_contiguous_outage_s"),
        ),
        "weighted_total_outage_time_s": report.get("total_outage_time_s"),
        "weighted_qos_feasible": report.get("qos_feasible"),
        "weighted_success": report.get("success"),
        "weighted_termination_reason": report.get("termination_reason"),
        "weighted_mean_uplink_rate_mb_s": report.get(
            "mean_uplink_rate_mb_s"
        ),
    }


def _recompute_one(job: TraceJob, output_root: Path) -> dict:
    metrics = _load_json(Path(job.metrics_path))
    probability_source = "logged_g2a_outage_probability"
    with np.load(job.trajectory_path, allow_pickle=False) as payload:
        time_s = np.asarray(payload["time_s"], dtype=float)
        if "g2a_outage_probability" in payload.files:
            probabilities = np.asarray(
                payload["g2a_outage_probability"], dtype=float
            )
        else:
            positions = np.asarray(
                payload["positions_world"]
                if "positions_world" in payload.files
                else payload["positions"],
                dtype=float,
            ).reshape(-1, 2)
            maps = FinalRadioMaps(PROTOCOL.map_directory)
            probabilities = np.asarray(
                [maps.g2a_probability(point * 100.0) for point in positions],
                dtype=float,
            )
            probability_source = (
                "recomputed_from_world_positions_using_G2A_radio_map"
            )
    if time_s.ndim != 1 or probabilities.shape != time_s.shape:
        raise ValueError(f"invalid outage trace shape: {job.trajectory_path}")
    if time_s.size:
        delta_t = np.diff(time_s)
        if np.any(delta_t <= 0.0):
            raise ValueError(f"time grid is not increasing: {job.trajectory_path}")
        current, peak = probability_weighted_contiguous_outage_trace(
            probabilities[1:],
            delta_t,
            PROTOCOL.outage_probability_threshold,
        )
        current = np.concatenate(([0.0], np.asarray(current)))
        peak = np.concatenate(([0.0], np.asarray(peak)))
    else:
        delta_t = np.zeros(0, dtype=float)
        current = np.zeros(0, dtype=float)
        peak = np.zeros(0, dtype=float)

    budget = float(
        metrics.get(
            "outage_limit_s",
            metrics.get("evaluation_outage_limit_s", PROTOCOL.outage_budget_s),
        )
    )
    weighted_peak = float(peak[-1]) if peak.size else 0.0
    mission_complete = bool(metrics.get("mission_complete", False))
    exceeded = bool(weighted_peak > budget)
    qos_feasible = bool(mission_complete and not exceeded)
    legacy_reason = str(metrics.get("termination_reason", ""))
    if exceeded:
        reason = "qos_violation"
    elif mission_complete:
        reason = "success"
    elif legacy_reason == "qos_violation":
        reason = "incomplete_mission"
    else:
        reason = legacy_reason

    updated = dict(metrics)
    legacy = {
        "mode": "binary_threshold_slots",
        "max_contiguous_outage_s": metrics.get(
            "outage_time_s",
            metrics.get(
                "max_contiguous_outage_s",
                metrics.get("max_continuous_outage_s"),
            ),
        ),
        "qos_feasible": metrics.get("qos_feasible"),
        "success": metrics.get("success"),
        "termination_reason": legacy_reason,
    }
    task_time = float(metrics.get("task_time_s", 0.0))
    updated.update(
        {
            "contiguous_outage_mode": CONTIGUOUS_OUTAGE_MODE,
            "outage_time_s": weighted_peak,
            "max_contiguous_outage_s": weighted_peak,
            "current_contiguous_outage_s": (
                float(current[-1]) if current.size else 0.0
            ),
            "outage_limit_s": budget,
            "outage_budget_exceeded": exceeded,
            "qos_feasible": qos_feasible,
            "constraint_satisfied": qos_feasible,
            "success": qos_feasible,
            "termination_reason": reason,
            "outage_fraction": (
                weighted_peak / task_time if task_time > 0.0 else 0.0
            ),
            "legacy_contiguous_outage": legacy,
            "recomputed_from_trace": job.trajectory_path,
            "weighted_probability_source": probability_source,
            "source_trace_sha256": _sha256(Path(job.trajectory_path)),
        }
    )
    target = (
        output_root
        / "existing_trace_recompute"
        / job.section
        / job.method_id
        / job.level
    )
    _write_json(target / "metrics.json", updated)
    np.savez_compressed(
        target / "weighted_outage_trace.npz",
        time_s=time_s,
        delta_t_s=delta_t,
        g2a_outage_probability=probabilities,
        current_contiguous_outage_s=current,
        max_contiguous_outage_s=peak,
    )
    return {
        "semantics": "existing_trajectory_recomputed_without_moving_uav",
        "section": job.section,
        "method_id": job.method_id,
        "method": job.method,
        "level": job.level,
        "inspection_order": (
            list(job.order)
            if job.order is not None
            else metrics.get("inspection_order")
        ),
        **_legacy_summary(metrics_path=job.metrics_path, history_path=None),
        **_weighted_summary(updated),
        "metrics_path": str((target / "metrics.json").resolve()),
        "trace_path": str(
            (target / "weighted_outage_trace.npz").resolve()
        ),
        "source_trajectory_path": job.trajectory_path,
    }


def _context_for_job(job: ReplayJob):
    common = {
        "delta_t": PROTOCOL.delta_t_s,
        "total_steps": PROTOCOL.horizon_steps,
        "policy_interval_s": PROTOCOL.delta_t_s,
        "bandwidth_mhz": PROTOCOL.bandwidth_mhz,
    }
    config = _load_json(Path(job.source_run_dir) / "run_config.json")
    algorithm = str(config["algorithm"])
    if algorithm == "d3qn":
        context = load_d3qn_run_context(job.source_run_dir, **common)
    else:
        context = load_run_context(job.source_run_dir, **common)
    if job.order is not None and tuple(context.order) != tuple(job.order):
        context = replace(context, order=tuple(job.order))
    return context, algorithm


def _replay_one(job: ReplayJob) -> dict:
    torch.set_num_threads(1)
    context, algorithm = _context_for_job(job)
    if algorithm == "d3qn":
        report, trace = evaluate_d3qn_checkpoint(
            context, Path(job.checkpoint)
        )
    else:
        report, trace = evaluate_continuous_checkpoint(
            context, Path(job.checkpoint)
        )
    output = Path(job.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    report = dict(report)
    report.update(
        {
            "replay_semantics": (
                "existing_eval_best_actor_deterministic_replay_under_"
                "probability_weighted_world_no_retraining"
            ),
            "contiguous_outage_mode": CONTIGUOUS_OUTAGE_MODE,
            "retrained": False,
            "source_actor_run_dir": str(Path(job.source_run_dir).resolve()),
            "source_checkpoint": str(Path(job.checkpoint).resolve()),
            "source_checkpoint_sha256": _sha256(Path(job.checkpoint)),
            "source_actor": job.actor_source,
            "replayed_inspection_order": list(context.order),
            "weighted_outage_reference_section": job.section,
            "weighted_outage_reference_method_id": job.method_id,
        }
    )
    _write_json(output / "metrics.json", report)
    np.savez(output / "trajectory.npz", **trace)
    legacy = _legacy_summary(
        metrics_path=job.legacy_metrics_path,
        history_path=job.legacy_history_path,
    )
    return {
        "semantics": (
            "existing_eval_best_actor_deterministic_replay_under_"
            "probability_weighted_world_no_retraining"
        ),
        "section": job.section,
        "method_id": job.method_id,
        "method": job.method,
        "level": job.level,
        "inspection_order": [int(value) for value in context.order],
        "source_checkpoint": job.checkpoint,
        "source_checkpoint_sha256": report["source_checkpoint_sha256"],
        **legacy,
        **_weighted_summary(report),
        "metrics_path": str((output / "metrics.json").resolve()),
        "trajectory_path": str((output / "trajectory.npz").resolve()),
    }


def _flatten_csv_row(row: dict) -> dict:
    output = dict(row)
    if isinstance(output.get("inspection_order"), (list, tuple)):
        output["inspection_order"] = " -> ".join(
            str(value) for value in output["inspection_order"]
        )
    return output


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(_flatten_csv_row(row))


def _priga_rows() -> list[dict]:
    rows = []
    for level in LEVELS:
        order, meta = solve_final_priga(level, seed=PROTOCOL.training_seed)
        rows.append(
            {
                "level": level,
                "inspection_order": [int(value) for value in order],
                "best_cost": meta["best_cost"],
                "route_contiguous_outage_proxy_s": meta[
                    "route_contiguous_outage_proxy_s"
                ],
                "contiguous_outage_mode": meta["contiguous_outage_mode"],
                "objective_variant": meta["objective_variant"],
                "flight_reference_s": meta["flight_reference_s"],
                "legacy_upload_reference_s": meta[
                    "legacy_upload_reference_s"
                ],
                "outage_reference_s": meta["outage_reference_s"],
                "formula": meta["formula"],
            }
        )
    return rows


def _combined_replay_rows(
    trace_rows: list[dict],
    replay_rows: list[dict],
) -> dict[str, list[dict]]:
    replay_by_key = {
        (row["section"], row["method_id"], row["level"]): row
        for row in replay_rows
    }
    trace_by_key = {
        (row["section"], row["method_id"], row["level"]): row
        for row in trace_rows
    }
    combined: dict[str, list[dict]] = {}

    def replay_row(section, method_id, level, display_method=None, output_id=None):
        row = dict(replay_by_key[(section, method_id, level)])
        if output_id is not None:
            row["method_id"] = output_id
        if display_method is not None:
            row["method"] = display_method
        row["final_result_source"] = "eval_best_actor_replay"
        return row

    def trace_row(section, method_id, level, display_method=None, output_id=None):
        row = dict(trace_by_key[(section, method_id, level)])
        if output_id is not None:
            row["method_id"] = output_id
        if display_method is not None:
            row["method"] = display_method
        row["final_result_source"] = "existing_trajectory_recompute"
        return row

    e5_rows = []
    for method_id, display, _ in E5_METHODS:
        for level in LEVELS:
            e5_rows.append(replay_row("e5", method_id, level, display, method_id))
    for level in LEVELS:
        e5_rows.append(
            trace_row(
                "e5",
                "mco_astar_eeap_pso",
                level,
                "MCO-A* + EEAP-PSO",
                "mco_astar_eeap_pso",
            )
        )
    combined["e5"] = e5_rows

    e1_rows = []
    for level in LEVELS:
        e1_rows.append(
            replay_row(
                "e5",
                "drm_ho",
                level,
                "CA-TD3",
                "ca_td3",
            )
        )
    for method_id, display in (
        ("eega_td3", "EEGA-TD3"),
        ("capud_ppo", "CAPUD-PPO"),
        ("sa_d3qn", "SA-D3QN"),
    ):
        for level in LEVELS:
            e1_rows.append(replay_row("e1", method_id, level, display, method_id))
    for level in LEVELS:
        e1_rows.append(trace_row("e1", "mco_astar", level, "MCO-A*", "mco_astar"))
    combined["e1"] = e1_rows

    e2_rows = []
    for level in LEVELS:
        e2_rows.append(replay_row("e5", "drm_ho", level, "PRIGA", "priga"))
    for method_id, display in (
        ("eega_td3_order", "EEGA-TD3"),
        ("sa_d3qn_order", "SA-D3QN"),
        ("capud_order", "CAPUD (G2A-aware TSP)"),
        ("mco_astar_order", "MCO-A*"),
    ):
        for level in LEVELS:
            e2_rows.append(replay_row("e2", method_id, level, display, method_id))
    combined["e2"] = e2_rows

    e3_rows = []
    for level in LEVELS:
        e3_rows.append(
            replay_row("e5", "drm_ho", level, "A2G-aware (DRM-HO)", "a2g_aware")
        )
        e3_rows.append(
            replay_row("e3_a2g", "a2g_blind", level, "A2G-blind", "a2g_blind")
        )
    combined["e3_a2g"] = e3_rows

    qos_rows = []
    for level in LEVELS:
        qos_rows.append(
            replay_row(
                "e5",
                "drm_ho",
                level,
                "Q=5 reference (DRM-HO)",
                "qos5",
            )
        )
        qos_rows[-1]["evaluated_qos_limit_s"] = PROTOCOL.outage_budget_s
    for budget in (2, 4, 6, 8, 10):
        for level in LEVELS:
            row = replay_row(
                "qos_scan",
                f"qos{budget}",
                level,
                f"DRM-HO (Q={budget} s)",
                f"qos{budget}",
            )
            row["evaluated_qos_limit_s"] = float(budget)
            qos_rows.append(row)
    combined["qos_scan"] = qos_rows
    return combined


def _write_summaries(
    output_root: Path,
    trace_rows: list[dict],
    replay_rows: list[dict],
    priga_rows: list[dict],
) -> dict:
    summary_root = output_root / "summary"
    trace_by_section = defaultdict(list)
    for row in trace_rows:
        trace_by_section[row["section"]].append(row)
    replay_by_section = defaultdict(list)
    for row in replay_rows:
        replay_by_section[row["section"]].append(row)
    for section, rows in trace_by_section.items():
        _write_rows(
            summary_root / f"existing_trace_recompute_{section}.csv",
            rows,
        )
        _write_json(
            summary_root / f"existing_trace_recompute_{section}.json",
            {"section": section, "records": rows},
        )
    for section, rows in replay_by_section.items():
        _write_rows(
            summary_root / f"actor_replay_{section}.csv",
            rows,
        )
        _write_json(
            summary_root / f"actor_replay_{section}.json",
            {"section": section, "records": rows},
        )
    _write_rows(summary_root / "existing_trace_recompute_all.csv", trace_rows)
    _write_json(
        summary_root / "existing_trace_recompute_all.json",
        {"records": trace_rows},
    )
    _write_rows(summary_root / "actor_replay_all.csv", replay_rows)
    _write_json(
        summary_root / "actor_replay_all.json",
        {"records": replay_rows},
    )
    _write_rows(summary_root / "priga_recompute.csv", priga_rows)
    _write_json(
        summary_root / "priga_recompute.json",
        {"records": priga_rows},
    )
    combined = _combined_replay_rows(trace_rows, replay_rows)
    for section, rows in combined.items():
        _write_rows(summary_root / f"combined_{section}.csv", rows)
        _write_json(
            summary_root / f"combined_{section}.json",
            {"section": section, "records": rows},
        )
    payload = {
        "schema_version": 1,
        "protocol_version": PROTOCOL.version,
        "contiguous_outage_mode": CONTIGUOUS_OUTAGE_MODE,
        "formula": (
            "if P_out >= threshold: C[n] = C[n-1] + P_out[n]*dt, "
            "else C[n] = 0; peak_contiguous_outage = max(C)"
        ),
        "retraining_performed": False,
        "existing_trace_recompute_count": len(trace_rows),
        "eval_best_actor_replay_count": len(replay_rows),
        "priga_recompute": priga_rows,
        "existing_trace_recompute": trace_rows,
        "eval_best_actor_replay": replay_rows,
        "combined_scenarios": combined,
    }
    _write_json(summary_root / "combined_summary.json", payload)
    (output_root / "README.md").write_text(
        "# Probability-weighted contiguous outage re-evaluation\n\n"
        "This bundle was generated without retraining any model and without "
        "modifying the original binary-threshold results.\n\n"
        "- `existing_trace_recompute/`: keeps each historical trajectory "
        "fixed and recomputes only the probability-weighted continuous "
        "outage ledger from logged G2A probabilities.\n"
        "- `eval_best_actor_replay/`: deterministically reloads retained "
        "eval-best actors and replays them in the updated World.  Because "
        "the actor observes the current continuous-outage state, these "
        "trajectories can differ from the original traces even with frozen "
        "weights.\n"
        "- `summary/`: machine-readable comparison tables and the combined "
        "manifest.\n",
        encoding="utf-8",
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--mode",
        choices=("all", "trace", "actor"),
        default="all",
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed actor-replay outputs.",
    )
    args = parser.parse_args()
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    trace_rows: list[dict] = []
    replay_rows: list[dict] = []
    if args.mode in ("all", "trace"):
        trace_jobs = _existing_trace_jobs()
        for index, job in enumerate(trace_jobs, start=1):
            trace_rows.append(_recompute_one(job, output_root))
            print(
                f"[trace {index}/{len(trace_jobs)}] "
                f"{job.section}/{job.method_id}/{job.level}",
                flush=True,
            )

    priga_rows: list[dict] = []
    if args.mode == "all":
        priga_rows = _priga_rows()

    if args.mode in ("all", "actor"):
        replay_jobs = _actor_jobs(output_root)
        pending = []
        for job in replay_jobs:
            output = Path(job.output_dir)
            complete = (
                (output / "metrics.json").is_file()
                and (output / "trajectory.npz").is_file()
            )
            if args.resume and complete:
                replay_rows.append(_load_existing_replay_row(job))
            else:
                pending.append(job)
        if args.workers == 1:
            results = [_replay_one(job) for job in pending]
            replay_rows.extend(results)
        elif pending:
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=args.workers
            ) as executor:
                future_by_job = {
                    executor.submit(_replay_one, job): job for job in pending
                }
                for future in concurrent.futures.as_completed(future_by_job):
                    job = future_by_job[future]
                    replay_rows.append(future.result())
                    print(
                        f"[actor] {job.section}/{job.method_id}/{job.level}",
                        flush=True,
                    )

    if args.mode == "all":
        _write_summaries(
            output_root,
            trace_rows,
            replay_rows,
            priga_rows,
        )
    print(json.dumps({
        "output_root": str(output_root),
        "trace_rows": len(trace_rows),
        "replay_rows": len(replay_rows),
    }, indent=2))


def _load_existing_replay_row(job: ReplayJob) -> dict:
    report = _load_json(Path(job.output_dir) / "metrics.json")
    return {
        "semantics": report["replay_semantics"],
        "section": job.section,
        "method_id": job.method_id,
        "method": job.method,
        "level": job.level,
        "inspection_order": report.get("replayed_inspection_order"),
        "source_checkpoint": job.checkpoint,
        "source_checkpoint_sha256": report.get("source_checkpoint_sha256"),
        **_legacy_summary(
            metrics_path=job.legacy_metrics_path,
            history_path=job.legacy_history_path,
        ),
        **_weighted_summary(report),
        "metrics_path": str(
            (Path(job.output_dir) / "metrics.json").resolve()
        ),
        "trajectory_path": str(
            (Path(job.output_dir) / "trajectory.npz").resolve()
        ),
    }


if __name__ == "__main__":
    main()
