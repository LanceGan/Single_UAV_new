from dataclasses import replace

import final_launch_profiles as profiles
import run_drm_progress_gate as progress_gate


def _orders():
    return {
        level: {
            "order": [1, 8, 6, 5, 2, 7, 3, 4],
            "meta": {},
        }
        for level in progress_gate.LEVELS
    }


def test_progress_gate_changes_only_progress_weight():
    jobs = progress_gate.build_jobs(
        python="python3",
        episodes=100,
        progress_weight=8.0,
        orders=_orders(),
    )

    assert [job.level for job in jobs] == list(progress_gate.LEVELS)
    for job in jobs:
        command = list(job.command)
        assert command[command.index("--episodes") + 1] == "100"
        assert command[command.index("--eval_interval") + 1] == "5"
        assert float(command[command.index("--progress_weight") + 1]) == 8.0
        assert float(command[command.index("--outage_risk_weight") + 1]) == 40.0
        assert (
            float(command[command.index("--contiguous_outage_weight") + 1])
            == 200.0
        )
        assert (
            float(command[command.index("--a2g_potential_weight") + 1])
            == 20.0
        )
        assert float(command[command.index("--upload_rate_weight") + 1]) == 10.0
        assert "--a2g_blind" not in command
        assert "baseline" in job.output.parts
        assert "td3_bc" in job.output.parts


def test_progress_override_is_explicit_and_reproducible():
    profile = replace(
        profiles.DRM_HO_PROFILE,
        progress_weight=8.0,
    )

    assert profile.progress_weight == 8.0
    assert profile.outage_risk_weight == 40.0
    assert profile.contiguous_outage_weight == 200.0
    assert profile.a2g_potential_weight == 20.0
    assert profile.upload_delay_weight == 10.0
    assert profile.upload_rate_weight == 10.0
    assert profile.navigation_speed_floor_mps == 10.0
