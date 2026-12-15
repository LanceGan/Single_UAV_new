#!/usr/bin/env python3
"""Install and deterministically replay the recovered SA-D3QN High actor."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_d3qn import evaluate_checkpoint, load_d3qn_run_context


ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT / "journal_results" / "e5-final-v13-all-results-v1"
RUN_DIR = BUNDLE / "sa_d3qn" / "high"
ACTOR = RUN_DIR / "actor_eval_best.pt"
SUMMARY = BUNDLE / "summary.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_close(name: str, actual: float, expected: float) -> None:
    if abs(float(actual) - float(expected)) > 1e-6:
        raise RuntimeError(
            f"{name} mismatch: replay={actual!r}, history={expected!r}"
        )


def main() -> None:
    checkpoint = torch.load(
        ACTOR,
        map_location="cpu",
        weights_only=False,
    )
    metadata = checkpoint.get("metadata", {})
    if metadata.get("episode") != 25:
        raise RuntimeError(f"expected episode 25 actor, got {metadata!r}")
    if metadata.get("data_level") != "high":
        raise RuntimeError(f"unexpected data level: {metadata!r}")

    history_payload = _load(RUN_DIR / "eval_history.json")
    expected = (
        history_payload.get("eval_best")
        or history_payload.get("best")
        or {}
    )
    if expected.get("episode") != 25:
        raise RuntimeError(f"unexpected eval-best episode: {expected!r}")

    context = load_d3qn_run_context(RUN_DIR)
    report, trace = evaluate_checkpoint(context, ACTOR)
    for key in (
        "task_time_s",
        "transmission_delay_s",
        "uploaded_mb",
        "outage_time_s",
    ):
        _assert_close(key, report[key], expected[key])
    for key in ("mission_complete", "qos_feasible"):
        if bool(report[key]) != bool(expected[key]):
            raise RuntimeError(f"{key} mismatch")
    if int(report["visited_inspection_points"]) != int(
        expected["visited_inspection_points"]
    ):
        raise RuntimeError("visited inspection point mismatch")

    actor_sha256 = _sha256(ACTOR)
    report.update(
        {
            "method_id": "sa_d3qn",
            "method": "SA-D3QN",
            "level": "high",
            "eval_best_episode": 25,
            "actor_source": (
                "origin/feat/win1@898861b:"
                "sync_bundles/win1_e5_v13_a2g_upload/"
                "sa_d3qn_high_d3qn_episode_25.pt"
            ),
            "actor_sha256": actor_sha256,
            "actor_metadata": metadata,
            "run_config_source": str(
                (RUN_DIR / "run_config.json").resolve()
            ),
            "eval_history_source": str(
                (RUN_DIR / "eval_history.json").resolve()
            ),
            "deterministic_eval_best_replay": True,
            "trajectory_available": True,
            "source_eval_best_metrics": {
                key: expected.get(key)
                for key in (
                    "task_time_s",
                    "transmission_delay_s",
                    "uploaded_mb",
                    "outage_time_s",
                    "visited_inspection_points",
                )
            },
        }
    )
    (RUN_DIR / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    np.savez_compressed(RUN_DIR / "trajectory.npz", **trace)

    summary = _load(SUMMARY)
    selected = None
    for record in summary["records"]:
        if (
            record.get("method_id") == "sa_d3qn"
            and record.get("level") == "high"
        ):
            selected = record
            break
    if selected is None:
        raise RuntimeError("SA-D3QN High record missing from summary")
    selected.update(
        {
            "eval_best_episode": 25,
            "mission_complete": bool(report["mission_complete"]),
            "qos_feasible": bool(report["qos_feasible"]),
            "visited_inspection_points": int(
                report["visited_inspection_points"]
            ),
            "uploaded_mb": float(report["uploaded_mb"]),
            "task_time_s": float(report["task_time_s"]),
            "transmission_delay_s": float(
                report["transmission_delay_s"]
            ),
            "cmax_s": float(report["outage_time_s"]),
            "boundary_violations": int(
                report.get("boundary_violations", 0)
            ),
            "actor_sha256": actor_sha256,
            "trajectory_available": True,
        }
    )
    SUMMARY.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    repair_report = {
        "actor": str(ACTOR.resolve()),
        "actor_sha256": actor_sha256,
        "actor_metadata": metadata,
        "eval_best_episode": 25,
        "deterministic_replay": {
            key: report.get(key)
            for key in (
                "mission_complete",
                "qos_feasible",
                "visited_inspection_points",
                "uploaded_mb",
                "task_time_s",
                "transmission_delay_s",
                "outage_time_s",
            )
        },
    }
    (RUN_DIR / "repair_report.json").write_text(
        json.dumps(repair_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(repair_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
