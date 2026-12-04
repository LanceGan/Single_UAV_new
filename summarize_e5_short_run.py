"""Merge and audit the six-DRL, three-load short-run gate summaries."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = ROOT / "journal_results" / "e5-official-v6-map-aware"
DEFAULT_SOURCES = (
    DEFAULT_OUTPUT_ROOT / "full-mission-gates-v1" / "gate_summary.json",
    DEFAULT_OUTPUT_ROOT / "capud-g2a-tsp-gates-v1" / "gate_summary.json",
    DEFAULT_OUTPUT_ROOT / "remaining-five-mid-high-gates-v1" / "gate_summary.json",
)
LEVELS = ("low", "medium", "high")
PIPELINES = (
    "drm_ho",
    "communication_tsp_ca_td3",
    "distance_tsp_ca_td3",
    "eega_td3",
    "capud_g2a_tsp_ppo",
    "sa_d3qn",
)
EXPECTED_JOBS = tuple(
    f"{pipeline_id}/{level}"
    for pipeline_id in PIPELINES
    for level in LEVELS
)
INVALID_GATE_PREFIXES = ("failed_", "invalid_")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_results(paths: tuple[Path, ...]) -> tuple[dict[str, dict], list[dict]]:
    results: dict[str, dict] = {}
    provenance = []
    expected = set(EXPECTED_JOBS)
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        accepted = 0
        for result in payload.get("results", []):
            job_id = str(result.get("job_id", ""))
            if job_id not in expected:
                continue
            results[job_id] = {
                **result,
                "source_summary": str(path),
            }
            accepted += 1
        provenance.append(
            {
                "path": str(path),
                "sha256": _sha256(path),
                "protocol_version": payload.get("protocol_version"),
                "launch_profile_version": payload.get("launch_profile_version"),
                "records_used": accepted,
            }
        )
    return results, provenance


def _expected_upload_mb(level: str) -> float:
    return float(sum(PROTOCOL.payloads(level)))


def _audit_record(job_id: str, result: dict | None) -> dict:
    pipeline_id, level = job_id.split("/", 1)
    expected_upload = _expected_upload_mb(level)
    if result is None:
        return {
            "job_id": job_id,
            "pipeline_id": pipeline_id,
            "level": level,
            "audit_status": "missing",
            "episodes_complete": False,
            "output_valid": False,
            "navigation_complete": False,
            "checkpoint_present": False,
            "expected_upload_mb": expected_upload,
        }

    gate_status = str(result.get("gate_status", "missing"))
    episodes_complete = (
        result.get("returncode") == 0
        and result.get("last_evaluated_episode") == 100
    )
    output_valid = not gate_status.startswith(INVALID_GATE_PREFIXES)
    uploaded = float(result.get("eval_best_uploaded_mb") or 0.0)
    navigation_complete = (
        bool(result.get("eval_best_mission_complete"))
        and int(result.get("eval_best_visited") or 0) == 8
        and uploaded + 1e-6 >= expected_upload
    )
    checkpoint_present = bool(result.get("eval_best_checkpoint_present"))
    task_time = result.get("eval_best_task_time_s")
    transmission_delay = result.get("eval_best_transmission_delay_s")
    objective = (
        float(task_time) + float(transmission_delay)
        if task_time is not None and transmission_delay is not None
        else None
    )
    return {
        **result,
        "pipeline_id": pipeline_id,
        "level": level,
        "audit_status": (
            "ready"
            if (
                episodes_complete
                and output_valid
                and navigation_complete
                and checkpoint_present
            )
            else "not_ready"
        ),
        "episodes_complete": episodes_complete,
        "output_valid": output_valid,
        "navigation_complete": navigation_complete,
        "checkpoint_present": checkpoint_present,
        "expected_upload_mb": expected_upload,
        "eval_best_objective_s": objective,
    }


def build_summary(paths: tuple[Path, ...]) -> dict:
    loaded, provenance = _load_results(paths)
    records = [
        _audit_record(job_id, loaded.get(job_id))
        for job_id in EXPECTED_JOBS
    ]
    per_pipeline = {}
    for pipeline_id in PIPELINES:
        rows = [
            record
            for record in records
            if record["pipeline_id"] == pipeline_id
        ]
        per_pipeline[pipeline_id] = {
            "records": len(rows),
            "all_runs_complete": all(
                record["episodes_complete"] for record in rows
            ),
            "all_outputs_valid": all(
                record["output_valid"] for record in rows
            ),
            "full_mission_demonstrated": any(
                record["navigation_complete"] for record in rows
            ),
            "checkpoint_present_for_all_levels": all(
                record["checkpoint_present"] for record in rows
            ),
            "qos_feasible_levels": [
                record["level"]
                for record in rows
                if record.get("eval_best_qos_feasible")
            ],
        }
    criteria = {
        "all_18_runs_complete": all(
            record["episodes_complete"] for record in records
        ),
        "all_outputs_valid": all(
            record["output_valid"] for record in records
        ),
        "all_checkpoints_present": all(
            record["checkpoint_present"] for record in records
        ),
        "every_pipeline_completed_full_mission_at_least_once": all(
            item["full_mission_demonstrated"]
            for item in per_pipeline.values()
        ),
        "no_pipeline_requires_all_level_success": True,
        "qos_failures_are_retained": True,
    }
    return {
        "schema": "e5-six-drl-short-run-audit-v1",
        "protocol_version": PROTOCOL.version,
        "expected_jobs": len(EXPECTED_JOBS),
        "present_jobs": sum(
            record["audit_status"] != "missing" for record in records
        ),
        "criteria": criteria,
        "formal_training_ready": all(criteria.values()),
        "provenance": provenance,
        "pipeline_audit": per_pipeline,
        "records": records,
        "notes": [
            "Only the six learning pipelines are audited here.",
            "QoS-infeasible outcomes are retained and do not block formal training.",
            "A navigation regression in the final checkpoint does not invalidate an earlier complete eval_best.",
            "Formal results must use a fresh output root and must not reuse short-run checkpoints.",
        ],
    }


def _write_csv(path: Path, records: list[dict]) -> None:
    columns = (
        "job_id",
        "pipeline_id",
        "level",
        "audit_status",
        "gate_status",
        "episodes_complete",
        "output_valid",
        "navigation_complete",
        "checkpoint_present",
        "eval_best_episode",
        "eval_best_visited",
        "eval_best_uploaded_mb",
        "expected_upload_mb",
        "eval_best_qos_feasible",
        "eval_best_task_time_s",
        "eval_best_transmission_delay_s",
        "eval_best_objective_s",
        "eval_best_max_contiguous_outage_s",
        "eval_best_mean_g2a_outage_probability",
        "eval_best_high_outage_time_fraction",
        "eval_best_outage_region_distance_m",
        "eval_best_mean_upload_rate_mb_s",
        "eval_best_high_rate_upload_time_fraction",
        "eval_best_mean_upload_a2g_snr_db",
        "source_summary",
        "output",
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for record in records:
            writer.writerow({column: record.get(column) for column in columns})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        action="append",
        type=Path,
        help="gate_summary.json to merge; repeat to select several",
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )
    args = parser.parse_args()
    paths = tuple(args.source or DEFAULT_SOURCES)
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing gate summaries: {missing}")
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    summary = build_summary(tuple(path.resolve() for path in paths))
    json_path = output_root / "short-run-gate-summary.json"
    csv_path = output_root / "short-run-gate-summary.csv"
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _write_csv(csv_path, summary["records"])
    print(
        json.dumps(
            {
                "formal_training_ready": summary["formal_training_ready"],
                "present_jobs": summary["present_jobs"],
                "expected_jobs": summary["expected_jobs"],
                "summary_json": str(json_path),
                "summary_csv": str(csv_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
