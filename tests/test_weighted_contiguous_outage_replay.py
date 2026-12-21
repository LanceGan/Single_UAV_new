import json
from pathlib import Path

import numpy as np
import pytest

import run_weighted_contiguous_outage_replay as replay


def test_final_asset_inventory_covers_all_retained_scenarios(tmp_path):
    trace_jobs = replay._existing_trace_jobs()
    replay_jobs = replay._actor_jobs(tmp_path)

    assert len(trace_jobs) == 57
    assert len(replay_jobs) == 54
    assert {
        section: sum(job.section == section for job in replay_jobs)
        for section in ("e5", "e1", "e2", "e3_a2g", "qos_scan")
    } == {
        "e5": 15,
        "e1": 9,
        "e2": 12,
        "e3_a2g": 3,
        "qos_scan": 15,
    }
    assert all(
        Path(job.output_dir).is_relative_to(tmp_path.resolve())
        for job in replay_jobs
    )


def test_existing_trace_recompute_keeps_path_and_updates_weighted_ledger(
    tmp_path,
):
    source = tmp_path / "source"
    source.mkdir()
    trajectory_path = source / "trajectory.npz"
    metrics_path = source / "metrics.json"
    np.savez(
        trajectory_path,
        time_s=np.arange(5, dtype=float) * 0.1,
        g2a_outage_probability=np.asarray([0.0, 0.8, 0.6, 0.4, 0.9]),
    )
    metrics_path.write_text(
        json.dumps(
            {
                "task_time_s": 0.4,
                "transmission_delay_s": 0.2,
                "mission_complete": True,
                "outage_time_s": 0.4,
                "outage_limit_s": 0.15,
                "qos_feasible": False,
                "success": False,
                "termination_reason": "qos_violation",
            }
        ),
        encoding="utf-8",
    )
    job = replay.TraceJob(
        section="unit",
        method_id="method",
        method="Method",
        level="low",
        metrics_path=str(metrics_path),
        trajectory_path=str(trajectory_path),
    )

    row = replay._recompute_one(job, tmp_path / "output")

    assert row["weighted_max_contiguous_outage_s"] == pytest.approx(0.14)
    assert row["weighted_qos_feasible"] is True
    assert row["weighted_success"] is True
    assert row["weighted_termination_reason"] == "success"
    target = Path(row["trace_path"])
    with np.load(target, allow_pickle=False) as payload:
        np.testing.assert_allclose(
            payload["current_contiguous_outage_s"],
            [0.0, 0.08, 0.14, 0.0, 0.09],
        )
        np.testing.assert_allclose(
            payload["max_contiguous_outage_s"],
            [0.0, 0.08, 0.14, 0.14, 0.14],
        )
