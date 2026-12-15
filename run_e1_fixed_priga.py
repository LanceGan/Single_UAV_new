#!/usr/bin/env python3
"""Replay retained eval-best actors on one common PRIGA inspection order."""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from evaluate_d3qn import D3QNRunContext, evaluate_checkpoint as evaluate_d3qn
from evaluate_policy import RunContext, evaluate_checkpoint as evaluate_continuous
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
PRIGA_ORDER = (1, 8, 6, 5, 3, 2, 7, 4)
LEVELS = ("low", "medium", "high")
ACTOR_METHODS = ("ca_td3", "eega_td3", "capud_ppo", "sa_d3qn")
METHODS = (*ACTOR_METHODS, "mco_astar")
DISPLAY = {
    "ca_td3": "CA-TD3",
    "eega_td3": "EEGA-TD3",
    "capud_ppo": "CAPUD-PPO",
    "sa_d3qn": "SA-D3QN",
    "mco_astar": "MCO-A*",
}
DEFAULT_OUTPUT = (
    ROOT / "journal_results" / "e1-fixed-priga-component-results-v1"
)
SOURCE_METADATA = (
    ROOT / "journal_results" / "e5-final-six-algorithm-results-v1"
    / "source_metadata"
)
WIN1_BUNDLE = (
    DEFAULT_OUTPUT / "source_actors" / "win1" / "sync_bundles"
    / "win1_e5_v12_common_guidance"
)
WIN2_BUNDLE = (
    DEFAULT_OUTPUT / "source_actors" / "win2" / "sync_bundles"
    / "e5-official-v12-common-guidance" / "win2-done"
)
Q2_HIGH_DRM = (
    ROOT / "journal_results"
    / "e5-v24-drm-qos-strict-boost-1000ep-v1"
    / "qos2" / "drm_ho" / "baseline" / "high" / "td3_bc"
)


@dataclass(frozen=True)
class ActorRun:
    method: str
    level: str
    actor: Path
    source_config: Path
    source_history: Path
    source_label: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def actor_runs() -> list[ActorRun]:
    return [
        ActorRun(
            "ca_td3",
            "low",
            WIN1_BUNDLE / "drm_ho_low_td3_bc_td3_actoreval_best.pth",
            SOURCE_METADATA / "win1_drm_low" / "run_config.json",
            SOURCE_METADATA / "win1_drm_low" / "eval_history.json",
            "win1 DRM-HO eval-best CA-TD3 actor",
        ),
        ActorRun(
            "ca_td3",
            "medium",
            WIN1_BUNDLE / "drm_ho_medium_td3_bc_td3_actoreval_best.pth",
            SOURCE_METADATA / "win1_drm_medium" / "run_config.json",
            SOURCE_METADATA / "win1_drm_medium" / "eval_history.json",
            "win1 DRM-HO eval-best CA-TD3 actor",
        ),
        ActorRun(
            "ca_td3",
            "high",
            Q2_HIGH_DRM / "models" / "td3_bc_td3_actoreval_best.pth",
            Q2_HIGH_DRM / "run_config.json",
            Q2_HIGH_DRM / "eval_history.json",
            "local 1000ep Q=2 eval-best CA-TD3 actor",
        ),
        ActorRun(
            "capud_ppo",
            "low",
            WIN1_BUNDLE / "capud_low_ppo_ppo_actoreval_best.pth",
            SOURCE_METADATA / "win1_capud_low" / "run_config.json",
            SOURCE_METADATA / "win1_capud_low" / "eval_history.json",
            "win1 CAPUD eval-best PPO actor",
        ),
        ActorRun(
            "capud_ppo",
            "medium",
            WIN1_BUNDLE / "capud_medium_ppo_ppo_actoreval_best.pth",
            SOURCE_METADATA / "win1_capud_medium" / "run_config.json",
            SOURCE_METADATA / "win1_capud_medium" / "eval_history.json",
            "win1 CAPUD eval-best PPO actor",
        ),
        ActorRun(
            "capud_ppo",
            "high",
            WIN1_BUNDLE / "capud_high_ppo_ppo_actoreval_best.pth",
            SOURCE_METADATA / "win1_capud_high" / "run_config.json",
            SOURCE_METADATA / "win1_capud_high" / "eval_history.json",
            "win1 CAPUD eval-best PPO actor",
        ),
        ActorRun(
            "sa_d3qn",
            "low",
            WIN2_BUNDLE / "sa_d3qn-low" / "actor_eval_best.pt",
            SOURCE_METADATA / "win2_sa_low" / "run_config.json",
            WIN2_BUNDLE / "sa_d3qn-low" / "eval_history.json",
            "win2 SA-D3QN eval-best D3QN actor",
        ),
        ActorRun(
            "sa_d3qn",
            "medium",
            WIN2_BUNDLE / "sa_d3qn-medium" / "actor_eval_best.pt",
            SOURCE_METADATA / "win2_sa_medium" / "run_config.json",
            WIN2_BUNDLE / "sa_d3qn-medium" / "eval_history.json",
            "win2 SA-D3QN eval-best D3QN actor",
        ),
        ActorRun(
            "sa_d3qn",
            "high",
            WIN2_BUNDLE / "sa_d3qn-high" / "actor_eval_best.pt",
            SOURCE_METADATA / "win2_sa_high" / "run_config.json",
            WIN2_BUNDLE / "sa_d3qn-high" / "eval_history.json",
            "win2 SA-D3QN eval-best D3QN actor",
        ),
    ]


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _common_context_dict(
    source: dict,
    *,
    level: str,
    order: tuple[int, ...],
) -> dict:
    source = dict(source)
    source.update(
        {
            "data_level": level,
            "order": list(order),
            "payloads_mb": PROTOCOL.payloads(level).tolist(),
            # Preserve the actor's training-time outage normalisation.  The
            # common evaluation constraint is stored on RunContext instead.
            "outage_max_s": float(
                source.get("outage_max_s", PROTOCOL.outage_budget_s)
            ),
            "outage_probability_threshold": (
                PROTOCOL.outage_probability_threshold
            ),
            "qos_enforcement": "continue",
            "qos_constraint": "max_contiguous_outage",
            "delta_t_s": PROTOCOL.delta_t_s,
            "total_steps": PROTOCOL.horizon_steps,
            "bandwidth_mhz": PROTOCOL.bandwidth_mhz,
            "protocol_mode": "final",
            "protocol_version": PROTOCOL.version,
        }
    )
    return source


def build_context(
    run: ActorRun,
    *,
    order: tuple[int, ...] = PRIGA_ORDER,
):
    config = _common_context_dict(
        _load_json(run.source_config),
        level=run.level,
        order=order,
    )
    algorithm = str(config["algorithm"])
    payloads = PROTOCOL.payloads(run.level)
    common = {
        "run_dir": run.actor.parent.parent,
        "config": config,
        "algorithm": algorithm,
        "state_dim": int(config["state_dim"]),
        "net_width": int(config["net_width"]),
        "variant": str(config.get("variant", "baseline")),
        "order": order,
        "payloads_mb": payloads,
        "outage_max_s": PROTOCOL.outage_budget_s,
        "outage_probability_threshold": PROTOCOL.outage_probability_threshold,
        "a2g_blind": bool(config.get("a2g_blind", False)),
        "total_steps": PROTOCOL.horizon_steps,
        "qos_enforcement": "continue",
        "length": PROTOCOL.world_length,
        "width": PROTOCOL.world_length,
        "delta_t": PROTOCOL.delta_t_s,
        "dist_max": PROTOCOL.world_speed_max,
        "source_delta_t": float(config.get("delta_t_s", PROTOCOL.delta_t_s)),
        "policy_interval_s": PROTOCOL.delta_t_s,
        "bandwidth_mhz": PROTOCOL.bandwidth_mhz,
        "data_rate_in_mb": True,
        "protocol_mode": "final",
        "max_speed_mps": PROTOCOL.speed_max_mps,
        "acceptance_radius_m": PROTOCOL.acceptance_radius_m,
        "arrival_mode": PROTOCOL.arrival_mode,
    }
    if algorithm == "d3qn":
        return D3QNRunContext(
            **common,
            action_count=int(config.get("action_count", 33)),
            navigation_heading_limit_deg=float(
                config.get("navigation_heading_limit_deg", 45.0)
            ),
        )
    return RunContext(
        **common,
        map_neighborhood_steps=int(
            config.get("map_neighborhood_steps", 1)
        ),
        heading_representation=str(
            config.get("heading_representation", "absolute")
        ),
        heading_residual_limit_rad=math.radians(
            float(config.get("heading_residual_limit_deg", 180.0))
        ),
        navigation_speed_floor_mps=float(
            config.get("navigation_speed_floor_mps", 0.0)
        ),
        navigation_goal_radius_m=float(
            config.get("navigation_goal_radius_m", 10.0)
        ),
        boundary_heading_projection=bool(
            config.get("boundary_heading_projection", False)
        ),
        boundary_guard_margin_m=float(
            config.get("boundary_guard_margin_m", 0.0)
        ),
        progress_weight=float(config.get("progress_weight", 4.0)),
        progress_speed_weight=float(
            config.get("progress_speed_weight", 1.0)
        ),
    )


def _trajectory_mean_rate(trace: dict) -> float:
    rates = np.asarray(trace.get("data_rate_mb_s", []), dtype=float)
    return float(np.mean(rates)) if rates.size else 0.0


def evaluate_actor(
    run: ActorRun,
    output_root: Path,
    *,
    order: tuple[int, ...] = PRIGA_ORDER,
) -> dict:
    context = build_context(run, order=order)
    history = _load_json(run.source_history)
    eval_best = history.get("eval_best") or history.get("best") or {}
    evaluator = evaluate_d3qn if context.algorithm == "d3qn" else evaluate_continuous
    with contextlib.redirect_stdout(io.StringIO()):
        report, trace = evaluator(context, run.actor)
    report.update(
        {
            "component_method": DISPLAY[run.method],
            "component_method_id": run.method,
            "replay_level": run.level,
            "actor_source": run.source_label,
            "actor_sha256": _sha256(run.actor),
            "source_config": str(run.source_config.resolve()),
            "source_config_sha256": _sha256(run.source_config),
            "source_history_sha256": _sha256(run.source_history),
            "eval_best_episode": eval_best.get("episode"),
            "fixed_inspection_order": list(order),
            "evaluation_outage_limit_s": PROTOCOL.outage_budget_s,
            "state_outage_normalization_s": float(
                context.config["outage_max_s"]
            ),
            "mean_uplink_rate_mb_s": _trajectory_mean_rate(trace),
            "mean_uplink_rate_scope": (
                "arithmetic mean of all data_rate_mb_s samples on the complete "
                "replayed trajectory"
            ),
        }
    )
    target = output_root / "runs" / run.method / run.level
    target.mkdir(parents=True, exist_ok=True)
    (target / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    np.savez(target / "trajectory.npz", **trace)
    return _summary_row(
        report,
        run.method,
        run.level,
        target,
        order=order,
    )


def run_mco(
    level: str,
    output_root: Path,
    python: str,
    *,
    reuse_existing: bool = False,
) -> dict:
    target = output_root / "runs" / "mco_astar" / level
    metrics_path = target / "metrics.json"
    if not (reuse_existing and metrics_path.is_file()):
        command = [
            python,
            str(ROOT / "run_final_mco.py"),
            "--level",
            level,
            "--order",
            ",".join(str(node) for node in PRIGA_ORDER),
            "--output",
            str(target),
        ]
        result = subprocess.run(
            command,
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
        # Exit code 1 is an intentional incomplete-mission result.  Preserve
        # that row; only a missing artifact or a hard process failure aborts.
        if (
            result.returncode not in (0, 1)
            or not metrics_path.is_file()
        ):
            raise RuntimeError(
                f"MCO-A* failed for {level}:\n"
                f"{result.stdout}\n{result.stderr}"
            )
    report = _load_json(metrics_path)
    report.update(
        {
            "component_method": DISPLAY["mco_astar"],
            "component_method_id": "mco_astar",
            "replay_level": level,
            "mean_uplink_rate_scope": (
                "arithmetic mean of all data_rate_mb_s samples on the complete "
                "replayed trajectory"
            ),
            "fixed_inspection_order": list(PRIGA_ORDER),
        }
    )
    (target / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return _summary_row(report, "mco_astar", level, target)


def _summary_row(
    report: dict,
    method: str,
    level: str,
    target: Path,
    *,
    order: tuple[int, ...] = PRIGA_ORDER,
) -> dict:
    return {
        "method_id": method,
        "method": DISPLAY[method],
        "level": level,
        "eval_best_episode": report.get(
            "eval_best_episode",
            report.get("episode"),
        ),
        "mission_complete": bool(report.get("mission_complete", False)),
        "qos_feasible": bool(report.get("qos_feasible", False)),
        "visited_inspection_points": int(
            report.get("visited_inspection_points", 0)
        ),
        "expected_inspection_points": int(
            report.get("expected_inspection_points", 8)
        ),
        "uploaded_mb": float(report.get("uploaded_mb", 0.0)),
        "expected_upload_mb": float(report.get("expected_upload_mb", 0.0)),
        "flight_distance_m": float(report.get("flight_distance_m", 0.0)),
        "average_speed_mps": float(report.get("average_speed_mps", 0.0)),
        "mean_uplink_rate_mb_s": float(
            report.get("mean_uplink_rate_mb_s", 0.0)
        ),
        "upload_active_mean_rate_mb_s": float(
            report.get("mean_upload_rate_mb_s", 0.0)
        ),
        "task_time_s": float(report.get("task_time_s", 0.0)),
        "transmission_delay_s": float(
            report.get("transmission_delay_s", 0.0)
        ),
        "max_contiguous_outage_s": float(
            report.get(
                "outage_time_s",
                report.get("max_continuous_outage_s", 0.0),
            )
        ),
        "qos_limit_s": float(
            report.get("outage_limit_s", report.get("qos_limit_s", 5.0))
        ),
        "termination_reason": report.get("termination_reason", ""),
        "inspection_order": list(order),
        "metrics_path": str((target / "metrics.json").resolve()),
        "trajectory_path": str((target / "trajectory.npz").resolve()),
    }


def _blank_mco_row(level: str) -> dict:
    return {
        "method_id": "mco_astar",
        "method": DISPLAY["mco_astar"],
        "level": level,
        "eval_best_episode": None,
        "mission_complete": None,
        "qos_feasible": None,
        "visited_inspection_points": None,
        "expected_inspection_points": 8,
        "uploaded_mb": None,
        "expected_upload_mb": float(PROTOCOL.payloads(level).sum()),
        "flight_distance_m": None,
        "average_speed_mps": None,
        "mean_uplink_rate_mb_s": None,
        "upload_active_mean_rate_mb_s": None,
        "task_time_s": None,
        "transmission_delay_s": None,
        "max_contiguous_outage_s": None,
        "qos_limit_s": PROTOCOL.outage_budget_s,
        "termination_reason": "not_evaluated",
        "inspection_order": list(PRIGA_ORDER),
        "metrics_path": None,
        "trajectory_path": None,
    }


def write_summary(rows: list[dict], output_root: Path) -> None:
    rows = sorted(
        rows,
        key=lambda row: (
            METHODS.index(row["method_id"]),
            LEVELS.index(row["level"]),
        ),
    )
    payload = {
        "schema_version": 1,
        "protocol_version": PROTOCOL.version,
        "fixed_inspection_order": list(PRIGA_ORDER),
        "selection": (
            "CA-TD3, CAPUD-PPO and SA-D3QN replay existing eval-best actors on "
            "the common PRIGA order; MCO-A* is deterministic under the same order."
        ),
        "metric_definitions": {
            "flight_distance_m": "sum of consecutive trajectory-segment lengths",
            "average_speed_mps": "flight_distance_m / task_time_s",
            "qos_feasible": (
                "mission complete and max contiguous G2A outage <= 5 s"
            ),
            "mean_uplink_rate_mb_s": (
                "arithmetic mean of data_rate_mb_s over every trajectory sample"
            ),
            "upload_active_mean_rate_mb_s": (
                "arithmetic mean over samples with pending upload only"
            ),
        },
        "records": rows,
    }
    (output_root / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    fields = list(rows[0]) if rows else []
    with (output_root / "summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = dict(row)
            out["inspection_order"] = " -> ".join(
                str(value) for value in PRIGA_ORDER
            )
            writer.writerow(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--levels", nargs="+", choices=LEVELS, default=LEVELS)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHODS,
        default=ACTOR_METHODS,
    )
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Reuse already generated MCO-A* metrics instead of rerunning.",
    )
    args = parser.parse_args()
    output_root = args.output.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    selected_methods = set(args.methods)
    selected_levels = set(args.levels)
    runs = [
        run
        for run in actor_runs()
        if run.method in selected_methods and run.level in selected_levels
    ]
    missing = [
        str(value)
        for run in runs
        for value in (run.actor, run.source_config, run.source_history)
        if not value.is_file()
    ]
    if missing:
        raise FileNotFoundError("\n".join(missing))
    rows = [evaluate_actor(run, output_root) for run in runs]
    if "mco_astar" in selected_methods:
        rows.extend(
            run_mco(
                level,
                output_root,
                args.python,
                reuse_existing=args.reuse_existing,
            )
            for level in LEVELS
            if level in selected_levels
        )
    else:
        rows.extend(
            _blank_mco_row(level)
            for level in LEVELS
            if level in selected_levels
        )
    write_summary(rows, output_root)
    print(output_root / "summary.json")
    print(output_root / "summary.csv")


if __name__ == "__main__":
    main()
