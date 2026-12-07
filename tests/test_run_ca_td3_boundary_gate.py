import run_ca_td3_boundary_gate as gate


def _orders():
    return {
        pipeline_id: {
            level: {
                "order": [1, 8, 6, 5, 2, 7, 3, 4],
                "meta": {},
            }
            for level in gate.LEVELS
        }
        for pipeline_id in gate.CA_PIPELINES
    }


def test_boundary_gate_builds_six_ca_td3_jobs():
    jobs = gate.build_jobs(
        python="python3",
        episodes=100,
        guard_margin_m=0.0,
        orders=_orders(),
    )

    assert len(jobs) == 6
    assert {
        (job.pipeline_id, job.level) for job in jobs
    } == {
        (pipeline_id, level)
        for pipeline_id in gate.CA_PIPELINES
        for level in gate.LEVELS
    }
    for job in jobs:
        command = list(job.command)
        assert command[command.index("--episodes") + 1] == "100"
        assert command[command.index("--eval_interval") + 1] == "5"
        assert "--boundary_heading_projection" in command
        assert (
            float(command[command.index("--boundary_guard_margin_m") + 1])
            == 0.0
        )
        assert ("--a2g_blind" in command) == (
            job.pipeline_id == "distance_tsp_ca_td3"
        )
        assert "baseline" in job.output.parts
        assert "td3_bc" in job.output.parts
