from pathlib import Path

import run_drm_a2g_ablation as ablation


def _orders():
    return {
        level: {"order": [1, 8, 6, 5, 2, 7, 3, 4]}
        for level in ("low", "medium", "high")
    }


def test_build_jobs_launches_three_blind_runs_with_frozen_orders(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(ablation, "_load_orders", _orders)
    jobs = ablation.build_jobs(
        output_root=tmp_path,
        python="python3",
        episodes=100,
        device="cpu",
    )

    assert [job.level for job in jobs] == ["low", "medium", "high"]
    for job in jobs:
        command = list(job.command)
        assert "--a2g_blind" in command
        assert command[command.index("--order") + 1] == "1,8,6,5,2,7,3,4"
        assert command[command.index("--a2g_potential_weight") + 1] == "0"
        assert command[command.index("--upload_delay_weight") + 1] == "0"
        assert command[command.index("--upload_rate_weight") + 1] == "0"
        assert command[command.index("--map_neighborhood_steps") + 1] == "1"
        assert job.run_dir == (
            Path(tmp_path)
            / "drm_ho_a2g_blind"
            / "baseline"
            / job.level
            / "td3_bc"
        )


def test_build_jobs_launches_matched_aware_control(monkeypatch, tmp_path):
    monkeypatch.setattr(ablation, "_load_orders", _orders)
    jobs = ablation.build_jobs(
        output_root=tmp_path,
        python="python3",
        episodes=100,
        device="cpu",
        a2g_blind=False,
    )

    for job in jobs:
        command = list(job.command)
        assert "--a2g_blind" not in command
        assert command[command.index("--a2g_potential_weight") + 1] == "20"
        assert command[command.index("--upload_delay_weight") + 1] == "10"
        assert command[command.index("--upload_rate_weight") + 1] == "10"
        assert job.run_dir == (
            Path(tmp_path)
            / "drm_ho_a2g_aware"
            / "baseline"
            / job.level
            / "td3_bc"
        )
