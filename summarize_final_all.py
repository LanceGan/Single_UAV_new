"""Build a unified, provenance-preserving final E5 JSON/CSV summary."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

import final_launch_profiles as launch_profiles
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
DEFAULT_ROOTS = (
    ROOT / "journal_results" / "e5-official-v11-drm-guided-no-lookahead",
)
LEVELS = {"low", "medium", "high"}
GROUPS = {"E1", "E2", "E3", "E4A", "E4B", "E5"}
E5_PIPELINE_IDS = {
    "drm_ho",
    "distance_tsp_ca_td3",
    "mco_astar_eeap_pso",
    "eega_td3",
    "capud_g2a_tsp_ppo",
    "sa_d3qn",
}
CSV_COLUMNS = (
    "group",
    "method",
    "level",
    "algorithm",
    "status",
    "success",
    "mission_complete",
    "qos_feasible",
    "termination_reason",
    "inspection_order",
    "payload_total_mb",
    "outage_max_s",
    "objective_w1",
    "objective_w2",
    "task_time_s",
    "transmission_delay_s",
    "objective_s",
    "max_contiguous_outage_s",
    "cumulative_outage_integral_s",
    "mean_g2a_outage_probability",
    "high_outage_time_fraction",
    "outage_region_distance_m",
    "upload_active_time_s",
    "mean_upload_rate_mb_s",
    "median_upload_rate_mb_s",
    "p10_upload_rate_mb_s",
    "p90_upload_rate_mb_s",
    "high_rate_upload_time_fraction",
    "mean_upload_a2g_snr_db",
    "mean_upload_g2a_outage_probability",
    "visited_inspection_points",
    "expected_inspection_points",
    "uploaded_mb",
    "expected_upload_mb",
    "eval_best_episode",
    "training_episodes",
    "evaluation_episodes",
    "seed",
    "device",
    "variant",
    "map_neighborhood_steps",
    "actor_assisted",
    "pure_actor_result",
    "deterministic",
    "actor_path",
    "actor_sha256",
    "map_hashes",
    "source_path",
    "status_reason",
)


def _read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _map_hashes() -> dict[str, str]:
    directory = Path(PROTOCOL.map_directory)
    return {
        name: _sha256_file(directory / name)
        for name in ("RadioMap_G2A.npz", "RadioMap_A2G.npz")
    }


def _float_close(value, expected) -> bool:
    try:
        return math.isclose(
            float(value),
            float(expected),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    except (TypeError, ValueError):
        return False


def _protocol_matches(config: dict) -> bool:
    stored = config.get("protocol")
    if not isinstance(stored, dict):
        return False
    expected = json.loads(json.dumps(PROTOCOL.as_dict()))
    actual = json.loads(json.dumps(stored))
    expected.pop("map_directory", None)
    actual.pop("map_directory", None)
    return actual == expected


def _is_final_config(config: dict) -> tuple[bool, str]:
    if config.get("protocol_mode") != "final":
        return False, "protocol_mode is not final"
    if config.get("protocol_version") != PROTOCOL.version:
        return False, "protocol_version is stale"
    if not _protocol_matches(config):
        return False, "nested protocol differs from frozen protocol"
    if not _float_close(config.get("dist_max"), PROTOCOL.world_speed_max):
        return False, "dist_max differs from frozen protocol"
    if not _float_close(config.get("delta_t_s"), PROTOCOL.delta_t_s):
        return False, "delta_t_s differs from frozen protocol"
    if int(config.get("total_steps", -1)) != PROTOCOL.horizon_steps:
        return False, "total_steps differs from frozen protocol"
    if config.get("qos_enforcement") != "continue":
        return False, "qos_enforcement is not continue"
    if config.get("qos_constraint") != "max_contiguous_outage":
        return False, "QoS constraint is not max_contiguous_outage"
    outage_probability_threshold = config.get(
        "outage_probability_threshold"
    )
    if outage_probability_threshold is None:
        outage_probability_threshold = (config.get("protocol") or {}).get(
            "outage_probability_threshold"
        )
    if not _float_close(
        outage_probability_threshold,
        PROTOCOL.outage_probability_threshold,
    ):
        return False, "outage probability threshold is stale"
    if config.get("map_hashes") != _map_hashes():
        return False, "radio-map hashes differ from frozen maps"
    bandwidth = config.get("bandwidth_mhz")
    if bandwidth is None:
        bandwidth = (config.get("protocol") or {}).get("bandwidth_mhz")
    if not _float_close(bandwidth, PROTOCOL.bandwidth_mhz):
        return False, "bandwidth differs from frozen protocol"
    return True, ""


def _actor_path(config: dict, run_dir: Path) -> Path | None:
    algorithm = str(config.get("algorithm", ""))
    if algorithm == "mco_deterministic":
        return None
    if config.get("actor_assisted") and config.get("actor_checkpoint"):
        return Path(config["actor_checkpoint"])
    candidates = {
        "d3qn": run_dir / "models" / "d3qn_eval_best.pt",
        "td3": run_dir / "models" / "td3_td3_actoreval_best.pth",
        "td3_bc": run_dir / "models" / "td3_bc_td3_actoreval_best.pth",
        "ddpg": run_dir / "models" / "ddpg_ddpg_actoreval_best.pth",
        "ddpg_bc": run_dir / "models" / "ddpg_bc_ddpg_actoreval_best.pth",
        "ppo": run_dir / "models" / "ppo_ppo_actoreval_best.pth",
        "sac": run_dir / "models" / "sac_sac_actoreval_best.pth",
    }
    return candidates.get(algorithm)


def _infer_group_and_method(run_dir: Path, config: dict) -> tuple[str, str]:
    parts = run_dir.parts
    group = config.get("group")
    group_index = None
    lower_parts = [part.lower() for part in parts]
    if "e5-official-v11-drm-guided-no-lookahead" in lower_parts:
        group = "E5"
        group_index = lower_parts.index(
            "e5-official-v11-drm-guided-no-lookahead"
        )
    elif "e5-official-v2" in lower_parts:
        group = "E5"
        group_index = lower_parts.index("e5-official-v2")
    elif "v6-e5" in lower_parts:
        group = "E5"
        group_index = lower_parts.index("v6-e5")
    elif group in GROUPS:
        group_index = next((i for i, part in enumerate(parts) if part == group), None)
    else:
        for index, part in enumerate(parts):
            if part in GROUPS:
                group = part
                group_index = index
                break
    if group not in GROUPS or group_index is None:
        return str(group or "UNKNOWN"), str(config.get("algorithm", "unknown"))

    tail = list(parts[group_index + 1 :])
    if group == "E2":
        method = config.get("method") or (tail[0] if tail else "unknown")
    elif group == "E5":
        method = next(
            (part for part in tail if part in E5_PIPELINE_IDS),
            tail[0] if tail else config.get("algorithm", "unknown"),
        )
    elif group in ("E3", "E4A", "E4B"):
        method = tail[0] if tail else config.get("algorithm", "unknown")
    else:
        non_levels = [part for part in tail if part not in LEVELS]
        method = (
            non_levels[0]
            if non_levels
            else config.get("algorithm", "unknown")
        )
    return str(group), str(method)


def _training_episodes(config: dict) -> int:
    if "training_episodes" in config:
        return int(config["training_episodes"])
    if config.get("algorithm") == "mco_deterministic":
        return 0
    if int(config.get("replay_episodes", 0) or 0) > 0:
        return 0
    return int(config.get("episodes", 0) or 0)


def inspect_run(run_dir: Path) -> dict:
    run_dir = Path(run_dir).resolve()
    config_path = run_dir / "run_config.json"
    eval_path = run_dir / "eval_history.json"
    training_path = run_dir / "training_history.npz"
    metrics_path = run_dir / "metrics.json"
    config = {}
    status_reason = ""
    valid = False
    if config_path.is_file():
        try:
            config = _read_json(config_path)
            valid, status_reason = _is_final_config(config)
        except (OSError, ValueError, json.JSONDecodeError):
            valid = False
            status_reason = "run_config.json is unreadable"
    else:
        status_reason = "run_config.json is missing"

    group, method = _infer_group_and_method(run_dir, config)
    algorithm = config.get("algorithm")
    if (
        valid
        and group == "E5"
        and algorithm != "mco_deterministic"
    ):
        try:
            profile = launch_profiles.get_profile_for_run_config(config)
        except ValueError:
            valid = False
            status_reason = "E5 run does not match a frozen launch profile"
        else:
            status_reason = (
                f"E5 run matches launch profile {profile.name!r}"
            )
    best = {}
    history = []
    if eval_path.is_file():
        try:
            payload = _read_json(eval_path)
            best = payload.get("eval_best") or payload.get("best") or {}
            history = list(payload.get("history") or [])
        except (OSError, ValueError, json.JSONDecodeError):
            valid = False
            status_reason = "eval_history.json is unreadable"

    requires_training_history = algorithm not in (None, "mco_deterministic")
    history_present = training_path.is_file()
    metrics_present = metrics_path.is_file()
    artifacts_missing = (
        not eval_path.is_file()
        or not best
        or (requires_training_history and not history_present)
        or (algorithm == "mco_deterministic" and not metrics_present)
    )

    if not valid:
        status = "invalid_config"
    elif artifacts_missing:
        status = "missing_artifacts"
        status_reason = status_reason or "required result artifacts are missing"
    else:
        mission_complete = bool(
            best.get("mission_complete", best.get("success", False))
        )
        qos_feasible = bool(best.get("qos_feasible", best.get("success", False)))
        if qos_feasible and bool(best.get("success", True)):
            status = "valid_qos_feasible"
        elif mission_complete:
            status = "complete_qos_infeasible"
        else:
            status = "incomplete"
        status_reason = str(best.get("termination_reason") or status)

    actor = _actor_path(config, run_dir) if config else None
    actor_present = bool(actor and actor.is_file())
    if (
        status == "valid_qos_feasible"
        and requires_training_history
        and not actor_present
    ):
        status = "missing_actor"
        status_reason = "eval_best actor file is missing"

    task_time = best.get("task_time_s")
    transmission_delay = best.get("transmission_delay_s")
    mission_complete = bool(
        best.get("mission_complete", best.get("success", False))
    )
    objective = best.get("objective_s")
    if (
        objective is None
        and mission_complete
        and task_time is not None
        and transmission_delay is not None
    ):
        objective = float(task_time) + float(transmission_delay)
    order = config.get("order", config.get("inspection_order", []))
    payloads = config.get("payloads_mb", [])
    if not payloads:
        level = config.get("data_level")
        if level in LEVELS:
            payloads = PROTOCOL.payloads(level).tolist()

    return {
        "run_id": str(run_dir.relative_to(ROOT)) if run_dir.is_relative_to(ROOT) else str(run_dir),
        "group": group,
        "method": method,
        "level": config.get("data_level") or config.get("level"),
        "algorithm": algorithm,
        "status": status,
        "status_reason": status_reason,
        "success": bool(best.get("success", False)),
        "mission_complete": mission_complete,
        "qos_feasible": bool(best.get("qos_feasible", False)),
        "termination_reason": best.get("termination_reason"),
        "inspection_order": list(order),
        "payloads_mb": list(payloads),
        "payload_total_mb": float(np.sum(payloads)) if payloads else None,
        "outage_max_s": config.get("outage_max_s"),
        "objective_w1": config.get("objective_w1"),
        "objective_w2": config.get("objective_w2"),
        "task_time_s": task_time,
        "transmission_delay_s": transmission_delay,
        "objective_s": objective,
        "max_contiguous_outage_s": best.get(
            "max_continuous_outage_s",
            best.get("max_contiguous_outage_s", best.get("outage_time_s")),
        ),
        "cumulative_outage_integral_s": best.get(
            "cumulative_probability_integral_s",
            best.get("total_outage_time_s"),
        ),
        "mean_g2a_outage_probability": best.get(
            "mean_g2a_outage_probability"
        ),
        "high_outage_time_fraction": best.get(
            "high_outage_time_fraction"
        ),
        "outage_region_distance_m": best.get(
            "outage_region_distance_m"
        ),
        "upload_active_time_s": best.get("upload_active_time_s"),
        "mean_upload_rate_mb_s": best.get("mean_upload_rate_mb_s"),
        "median_upload_rate_mb_s": best.get(
            "median_upload_rate_mb_s"
        ),
        "p10_upload_rate_mb_s": best.get("p10_upload_rate_mb_s"),
        "p90_upload_rate_mb_s": best.get("p90_upload_rate_mb_s"),
        "high_rate_upload_time_fraction": best.get(
            "high_rate_upload_time_fraction"
        ),
        "mean_upload_a2g_snr_db": best.get(
            "mean_upload_a2g_snr_db"
        ),
        "mean_upload_g2a_outage_probability": best.get(
            "mean_upload_g2a_outage_probability"
        ),
        "visited_inspection_points": best.get("visited_inspection_points"),
        "expected_inspection_points": best.get(
            "expected_inspection_points", len(order) if order else None
        ),
        "uploaded_mb": best.get("uploaded_mb"),
        "expected_upload_mb": best.get(
            "expected_upload_mb",
            float(np.sum(payloads)) if payloads else None,
        ),
        "eval_best_episode": best.get("episode"),
        "training_episodes": _training_episodes(config) if config else None,
        "evaluation_episodes": len(history),
        "seed": config.get("seed"),
        "device": config.get("device"),
        "variant": config.get("variant"),
        "map_neighborhood_steps": config.get("map_neighborhood_steps", 1),
        "actor_assisted": bool(config.get("actor_assisted", False)),
        "pure_actor_result": config.get("pure_actor_result"),
        "deterministic": algorithm == "mco_deterministic",
        "actor_path": str(actor.resolve()) if actor_present else None,
        "actor_sha256": _sha256_file(actor) if actor_present else None,
        "map_hashes": config.get("map_hashes"),
        "protocol_version": config.get("protocol_version"),
        "config_sha256": _sha256_file(config_path) if config_path.is_file() else None,
        "source_path": str(run_dir),
        "run_config_path": str(config_path),
        "eval_history_path": str(eval_path),
        "training_history_path": str(training_path) if history_present else None,
        "metrics_path": str(metrics_path) if metrics_present else None,
    }


def discover_run_dirs(roots, *, exclude_tokens=("aborted", "smoke", "audit", "diagnostic")):
    found = set()
    for root in roots:
        root = Path(root).resolve()
        if not root.exists():
            continue
        candidates = [root] if root.name == "run_config.json" else []
        if root.is_file():
            if root.name == "run_config.json":
                candidates = [root]
        else:
            candidates = list(root.rglob("run_config.json"))
        for config_path in candidates:
            relative_parts = [part.lower() for part in config_path.parts]
            if any(
                token in part
                for token in exclude_tokens
                for part in relative_parts
            ):
                continue
            found.add(config_path.parent.resolve())
    return sorted(found)


def build_summary(roots=DEFAULT_ROOTS) -> dict:
    run_dirs = discover_run_dirs(roots)
    records = [inspect_run(run_dir) for run_dir in run_dirs]
    records.sort(
        key=lambda row: (
            str(row["group"]),
            str(row["method"]),
            str(row["level"]),
            row["source_path"],
        )
    )
    counts: dict[str, int] = {}
    for record in records:
        counts[record["status"]] = counts.get(record["status"], 0) + 1
    return {
        "schema": "final-all-summary-v1",
        "generated_at_unix": time.time(),
        "protocol_version": PROTOCOL.version,
        "launch_profile_version": launch_profiles.PROFILE_VERSION,
        "protocol": PROTOCOL.as_dict(),
        "map_hashes": _map_hashes(),
        "roots": [str(Path(root).resolve()) for root in roots],
        "record_count": len(records),
        "status_counts": counts,
        "records": records,
    }


def write_summary(summary: dict, output_root: Path) -> tuple[Path, Path]:
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    json_path = output_root / "summary.json"
    csv_path = output_root / "summary.csv"
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for record in summary["records"]:
            row = {key: record.get(key) for key in CSV_COLUMNS}
            row["inspection_order"] = "-".join(
                str(node) for node in (row["inspection_order"] or [])
            )
            writer.writerow(row)
    return json_path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        action="append",
        help="Result root or run_config.json; repeat as needed",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=(
            ROOT
            / "journal_results"
            / "e5-official-v11-drm-guided-no-lookahead"
            / "summary"
        ),
    )
    args = parser.parse_args()
    roots = tuple(args.root) if args.root else DEFAULT_ROOTS
    summary = build_summary(roots)
    json_path, csv_path = write_summary(summary, args.output_root)
    print(
        json.dumps(
            {
                "records": summary["record_count"],
                "status_counts": summary["status_counts"],
                "summary_json": str(json_path),
                "summary_csv": str(csv_path),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
