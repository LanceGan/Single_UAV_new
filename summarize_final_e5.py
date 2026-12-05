"""Build a provenance-preserving JSON/CSV summary of final E5 results."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

import final_launch_profiles as launch_profiles
from run_final_e5 import (
    PIPELINES,
    ROOT,
    _protocol_map_hashes,
    pipeline_profile,
    run_dir,
)
from simulation_protocol import PROTOCOL


DEFAULT_OUTPUT_ROOT = (
    ROOT / "journal_results" / "e5-official-v11-drm-guided-no-lookahead"
)


def _commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


def _read_result(
    pipeline,
    level: str,
    output_root: Path,
) -> dict:
    directory = run_dir(output_root, pipeline, level)
    config_path = directory / "run_config.json"
    if not config_path.is_file():
        return {
            "pipeline_id": pipeline.pipeline_id,
            "display_name": pipeline.display_name,
            "level": level,
            "status": "missing",
            "source_path": str(directory),
        }
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if (
        config.get("protocol_version") != PROTOCOL.version
        or config.get("map_hashes") != _protocol_map_hashes()
    ):
        return {
            "pipeline_id": pipeline.pipeline_id,
            "display_name": pipeline.display_name,
            "level": level,
            "status": "invalid_protocol",
            "source_path": str(directory),
        }
    if pipeline.trainer != "deterministic_mco":
        profile = pipeline_profile(pipeline)
        if not launch_profiles.run_config_matches_profile(config, profile):
            return {
                "pipeline_id": pipeline.pipeline_id,
                "display_name": pipeline.display_name,
                "level": level,
                "status": "invalid_launch_profile",
                "source_path": str(directory),
            }
    if pipeline.trainer == "deterministic_mco":
        metrics_path = directory / "metrics.json"
        if not metrics_path.is_file():
            return {
                "pipeline_id": pipeline.pipeline_id,
                "display_name": pipeline.display_name,
                "level": level,
                "status": "missing",
                "source_path": str(directory),
            }
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        best = metrics
        history = []
        order = metrics["inspection_order"]
    else:
        eval_path = directory / "eval_history.json"
        history_path = directory / "training_history.npz"
        if not (eval_path.is_file() and config_path.is_file() and history_path.is_file()):
            return {
                "pipeline_id": pipeline.pipeline_id,
                "display_name": pipeline.display_name,
                "level": level,
                "status": "missing",
                "source_path": str(directory),
            }
        payload = json.loads(eval_path.read_text(encoding="utf-8"))
        best = payload.get("eval_best") or payload.get("best")
        history = payload.get("history", [])
        if not isinstance(best, dict) or not best:
            return {
                "pipeline_id": pipeline.pipeline_id,
                "display_name": pipeline.display_name,
                "level": level,
                "status": "missing_eval_best",
                "source_path": str(directory),
            }
        order = config["order"]
    mission_complete = bool(best.get("mission_complete", best.get("success")))
    qos_feasible = bool(best.get("qos_feasible", best.get("success")))
    if qos_feasible:
        status = "valid_qos_feasible"
    elif mission_complete:
        status = "complete_qos_infeasible"
    else:
        status = str(best.get("termination_reason", "incomplete"))
    task_time = best.get("task_time_s")
    transmission_delay = best.get("transmission_delay_s")
    objective = (
        task_time + transmission_delay
        if mission_complete and task_time is not None and transmission_delay is not None
        else None
    )
    return {
        "pipeline_id": pipeline.pipeline_id,
        "display_name": pipeline.display_name,
        "order_method": pipeline.order_method,
        "executor": pipeline.executor,
        "level": level,
        "status": status,
        "feasible": qos_feasible,
        "mission_complete": mission_complete,
        "termination_reason": best.get("termination_reason"),
        "inspection_order": order,
        "payloads_mb": best.get("payloads_mb", config.get("payloads_mb")),
        "payload_total_mb": sum(
            best.get("payloads_mb", config.get("payloads_mb", [])) or []
        ),
        "task_time_s": task_time,
        "transmission_delay_s": transmission_delay,
        "objective_s": objective,
        "max_continuous_outage_s": best.get(
            "max_continuous_outage_s", best.get("outage_time_s")
        ),
        "cumulative_outage_integral_s": best.get(
            "cumulative_probability_integral_s", best.get("total_outage_time_s")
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
        "uploaded_mb": best.get("uploaded_mb"),
        "expected_upload_mb": best.get("expected_upload_mb"),
        "visited_inspection_points": best.get("visited_inspection_points"),
        "training_episodes": config.get(
            "training_episodes",
            0 if pipeline.trainer == "deterministic_mco" else config.get("episodes"),
        ),
        "evaluation_episodes": len(history),
        "eval_best_episode": best.get("episode"),
        "protocol_version": config.get("protocol_version"),
        "variant": config.get("variant", "baseline"),
        "map_neighborhood_steps": config.get("map_neighborhood_steps", 1),
        "map_hashes": config.get("map_hashes", best.get("map_hashes")),
        "source_path": str(directory),
        "result_file": str(
            directory / ("metrics.json" if pipeline.trainer == "deterministic_mco"
                         else "eval_history.json")
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output_root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )
    parser.add_argument(
        "--pipeline",
        action="append",
        choices=tuple(pipeline.pipeline_id for pipeline in PIPELINES),
        help="summarize only selected pipelines; repeat to select several",
    )
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    requested = set(args.pipeline or ())
    selected = tuple(
        pipeline
        for pipeline in PIPELINES
        if not requested or pipeline.pipeline_id in requested
    )
    records = [
        _read_result(pipeline, level, output_root)
        for pipeline in selected
        for level in ("low", "medium", "high")
    ]
    counts = {}
    for record in records:
        counts[record["status"]] = counts.get(record["status"], 0) + 1
    summary = {
        "protocol_version": PROTOCOL.version,
        "launch_profile_version": launch_profiles.PROFILE_VERSION,
        "source_commit": _commit(),
        "output_root": str(output_root),
        "expected_records": len(selected) * 3,
        "present_records": sum(record["status"] != "missing" for record in records),
        "status_counts": counts,
        "records": records,
        "notes": [
            "Incomplete, timeout, and QoS-infeasible runs retain their raw status.",
            "No diagnostic time is substituted for a completed objective.",
            "All present records are tied to a source directory and map SHA-256.",
        ],
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    columns = [
        "pipeline_id",
        "display_name",
        "level",
        "status",
        "feasible",
        "mission_complete",
        "inspection_order",
        "payload_total_mb",
        "task_time_s",
        "transmission_delay_s",
        "objective_s",
        "max_continuous_outage_s",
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
        "uploaded_mb",
        "training_episodes",
        "eval_best_episode",
        "variant",
        "map_neighborhood_steps",
        "protocol_version",
        "source_path",
    ]
    with (output_root / "summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for record in records:
            row = {key: record.get(key) for key in columns}
            row["inspection_order"] = "-".join(
                str(node) for node in (row["inspection_order"] or [])
            )
            writer.writerow(row)
    print(
        json.dumps(
            {
                "present_records": summary["present_records"],
                "status_counts": counts,
                "summary_json": str(output_root / "summary.json"),
                "summary_csv": str(output_root / "summary.csv"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
