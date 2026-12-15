#!/usr/bin/env python3
"""Build the final six-algorithm E5 result summary."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "journal_results" / "e5-final-six-algorithm-results-v1"
LEVELS = ("low", "medium", "high")
METHODS = (
    "drm_ho",
    "distance_tsp_ca_td3",
    "mco_astar_eeap_pso",
    "eega_td3",
    "capud_g2a_tsp_ppo",
    "sa_d3qn",
)
DISPLAY = {
    "drm_ho": "DRM-HO",
    "distance_tsp_ca_td3": "Distance-TSP + CA-TD3",
    "mco_astar_eeap_pso": "MCO-A* + EEAP-PSO",
    "eega_td3": "EEGA + TD3",
    "capud_g2a_tsp_ppo": "CAPUD-inspired PPO",
    "sa_d3qn": "SA-D3QN",
}
SOURCES = {
    ("drm_ho", "low"): (
        "win1_drm_low",
        "23486ee eval result + 36130ee eval-best actor",
    ),
    ("drm_ho", "medium"): (
        "win1_drm_medium",
        "23486ee eval result + 36130ee eval-best actor",
    ),
    ("drm_ho", "high"): (
        "mac_drm_high_q2_1000ep",
        "local feat/final-mac Q=2 1000ep eval-best",
    ),
    ("distance_tsp_ca_td3", "low"): ("win2_distance_low", "2695bce44d582a9919982f0fafcf1f4bbbbe44ec"),
    ("distance_tsp_ca_td3", "medium"): ("win2_distance_medium", "2695bce44d582a9919982f0fafcf1f4bbbbe44ec"),
    ("distance_tsp_ca_td3", "high"): ("win2_distance_high", "2695bce44d582a9919982f0fafcf1f4bbbbe44ec"),
    ("mco_astar_eeap_pso", "low"): (
        "mac_mco_complete_low",
        "local strict-to-complete fallback",
    ),
    ("mco_astar_eeap_pso", "medium"): (
        "mac_mco_complete_medium",
        "local strict-to-complete fallback",
    ),
    ("mco_astar_eeap_pso", "high"): (
        "mac_mco_complete_high",
        "local strict-to-complete fallback",
    ),
    ("eega_td3", "low"): ("mac_eega_low", "local feat/final-mac"),
    ("eega_td3", "medium"): ("mac_eega_medium", "local feat/final-mac"),
    ("eega_td3", "high"): ("mac_eega_high", "local feat/final-mac"),
    ("capud_g2a_tsp_ppo", "low"): ("win1_capud_low", "23486ee061898e19d0dbda7bbff71789cceefeba"),
    ("capud_g2a_tsp_ppo", "medium"): ("win1_capud_medium", "23486ee061898e19d0dbda7bbff71789cceefeba"),
    ("capud_g2a_tsp_ppo", "high"): ("win1_capud_high", "23486ee061898e19d0dbda7bbff71789cceefeba"),
    ("sa_d3qn", "low"): ("win2_sa_low", "2695bce44d582a9919982f0fafcf1f4bbbbe44ec"),
    ("sa_d3qn", "medium"): ("win2_sa_medium", "2695bce44d582a9919982f0fafcf1f4bbbbe44ec"),
    ("sa_d3qn", "high"): ("win2_sa_high", "2695bce44d582a9919982f0fafcf1f4bbbbe44ec"),
}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _eval_best(payload: dict) -> dict:
    return payload.get("eval_best") or payload.get("best") or payload


def _source_metrics(method: str, level: str, source_dir: Path) -> tuple[dict, dict, dict]:
    config = _read_json(source_dir / "run_config.json")
    if method == "mco_astar_eeap_pso":
        metrics = _read_json(source_dir / "metrics.json")
        return metrics, config, {}
    history = _read_json(source_dir / "eval_history.json")
    return _eval_best(history), config, history


def _trajectory_path(method: str, level: str) -> Path | None:
    directory = OUTPUT / "trajectories" / method
    for name in (f"{level}.npz", f"{level}/trajectory.npz"):
        path = directory / name
        if path.is_file():
            return path
    return None


def _build_record(method: str, level: str) -> dict:
    source_name, source_revision = SOURCES[(method, level)]
    source_dir = OUTPUT / "source_metadata" / source_name
    metrics, config, history = _source_metrics(method, level, source_dir)
    entries = history.get("history", [])
    last_evaluated = int(entries[-1].get("episode", 0)) if entries else None
    task_time = float(metrics.get("task_time_s", 0.0))
    transmission_delay = float(metrics.get("transmission_delay_s", 0.0))
    mission_complete = bool(metrics.get("mission_complete", False))
    trajectory = _trajectory_path(method, level)
    notes = []
    if method == "drm_ho" and level == "high":
        notes.append(
            "DRM-HO High is the completed 1000ep Q=2 run, replaced into "
            "the formal experiment as explicitly requested. The mission is "
            "complete and uploads 1000 MB, but the Q=2 QoS constraint is "
            "not satisfied."
        )
    if method == "drm_ho" and level in {"low", "medium"}:
        notes.append(
            "Eval-best actor was supplemented in win1 commit 36130ee; "
            "replayed metrics match the committed eval history."
        )
    if method == "distance_tsp_ca_td3":
        notes.append("Training was stopped before 1000 episodes.")
    if method == "eega_td3" and level != "high":
        notes.append("Training was stopped before 1000 episodes.")
    if method == "mco_astar_eeap_pso":
        notes.append(
            "Strict MCO-A* reached the search budget; the complete-trajectory "
            "fallback preserved all 8 inspection points and re-evaluated QoS, "
            "which remains infeasible."
        )
    return {
        "method_id": method,
        "method": DISPLAY[method],
        "level": level,
        "source_name": source_name,
        "source_revision": source_revision,
        "protocol_version": config.get("protocol_version")
        or config.get("protocol", {}).get("version"),
        "configured_episodes": int(config.get("episodes", 0) or 0),
        "last_evaluated_episode": last_evaluated,
        "eval_best_episode": metrics.get("episode"),
        "mission_complete": mission_complete,
        "qos_feasible": bool(metrics.get("qos_feasible", False)),
        "visited_inspection_points": int(
            metrics.get("visited_inspection_points", 0)
        ),
        "expected_inspection_points": int(
            metrics.get("expected_inspection_points", 8)
        ),
        "uploaded_mb": float(metrics.get("uploaded_mb", 0.0)),
        "expected_upload_mb": float(metrics.get("expected_upload_mb", 0.0)),
        "task_time_s": task_time,
        "transmission_delay_s": transmission_delay,
        "T_plus_tau_s": task_time + transmission_delay,
        "T_plus_tau_scope": (
            "complete_mission" if mission_complete else "partial_mission"
        ),
        "cmax_s": float(
            metrics.get(
                "outage_time_s",
                metrics.get("max_continuous_outage_s", 0.0),
            )
        ),
        "qos_budget_s": float(
            metrics.get(
                "outage_limit_s",
                metrics.get("qos_limit_s", 5.0),
            )
        ),
        "boundary_violations": int(
            metrics.get(
                "boundary_violations",
                metrics.get("boundary_clips", 0),
            )
        ),
        "termination_reason": metrics.get("termination_reason")
        or metrics.get("failure_reason")
        or "",
        "inspection_order": metrics.get("inspection_order")
        or config.get("order", []),
        "trajectory_path": str(trajectory.resolve()) if trajectory else None,
        "trajectory_available": trajectory is not None,
        "notes": " ".join(notes),
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = [
        _build_record(method, level)
        for method in METHODS
        for level in LEVELS
    ]
    payload = {
        "schema_version": 1,
        "selection_rule": (
            "DRM-HO High uses the 1000ep Q=2 eval_best from the completed QoS "
            "scan, as explicitly requested; "
            "MCO-A* uses strict search first and a disclosed spatial fallback "
            "only when strict search cannot produce a complete trajectory; "
            "all other cells retain their latest submitted result."
        ),
        "records": records,
    }
    (OUTPUT / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    fieldnames = [
        "method",
        "level",
        "source_revision",
        "protocol_version",
        "configured_episodes",
        "last_evaluated_episode",
        "eval_best_episode",
        "mission_complete",
        "qos_feasible",
        "visited_inspection_points",
        "expected_inspection_points",
        "uploaded_mb",
        "expected_upload_mb",
        "task_time_s",
        "transmission_delay_s",
        "T_plus_tau_s",
        "T_plus_tau_scope",
        "cmax_s",
        "qos_budget_s",
        "boundary_violations",
        "termination_reason",
        "inspection_order",
        "trajectory_available",
        "notes",
    ]
    with (OUTPUT / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            row = {key: record[key] for key in fieldnames}
            row["inspection_order"] = " -> ".join(
                str(value) for value in record["inspection_order"]
            )
            writer.writerow(row)
    print(OUTPUT / "summary.json")
    print(OUTPUT / "summary.csv")


if __name__ == "__main__":
    main()
