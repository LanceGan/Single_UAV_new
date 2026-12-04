from pathlib import Path

import run_lookahead_ab_gate as gate


def _orders():
    return {
        "low": [2, 7, 3, 4, 5, 6, 1, 8],
        "medium": [1, 8, 6, 5, 2, 7, 3, 4],
        "high": [1, 8, 6, 5, 2, 7, 3, 4],
    }


def test_build_jobs_changes_only_lookahead_contract(tmp_path):
    jobs = gate.build_jobs(
        output_root=tmp_path,
        levels=("low", "medium", "high"),
        arms=("A", "AB"),
        orders=_orders(),
    )

    assert len(jobs) == 6
    for job in jobs:
        command = list(job.command)
        assert job.order == tuple(_orders()[job.level])
        assert command[command.index("--episodes") + 1] == "100"
        assert command[command.index("--eval_interval") + 1] == "5"
        assert command[command.index("--variant") + 1] == job.variant
        assert (
            command[command.index("--map_neighborhood_steps") + 1]
            == str(job.map_neighborhood_steps)
        )
        assert command[command.index("--teacher") + 1] == "none"
        assert float(command[command.index("--guide_prob") + 1]) == 0.0
        assert (
            command[command.index("--target_bearing_pretrain_updates") + 1]
            == "0"
        )
        assert float(
            command[command.index("--target_bearing_anchor_weight") + 1]
        ) == 0.0
        assert (
            command[command.index("--contiguous_outage_weight") + 1]
            == "0.0"
        )
        assert (
            command[command.index("--a2g_potential_weight") + 1]
            == "0.0"
        )

    a_jobs = [job for job in jobs if job.arm == "A"]
    ab_jobs = [job for job in jobs if job.arm == "AB"]
    assert {job.variant for job in a_jobs} == {"A"}
    assert {job.state_dim for job in a_jobs} == {8}
    assert {job.map_neighborhood_steps for job in a_jobs} == {1}
    assert {job.variant for job in ab_jobs} == {"AB"}
    assert {job.state_dim for job in ab_jobs} == {14}
    assert {job.map_neighborhood_steps for job in ab_jobs} == {5}


def test_build_jobs_uses_arm_specific_variant_directories(tmp_path):
    jobs = gate.build_jobs(
        output_root=tmp_path,
        levels=("low",),
        orders=_orders(),
    )
    paths = {job.arm: Path(job.output) for job in jobs}

    assert paths["A"].parents[1].name == "A"
    assert paths["AB"].parents[1].name == "AB"
    assert paths["A"].name == paths["AB"].name == "td3_bc"


def test_build_jobs_records_contiguous_outage_weight(tmp_path):
    jobs = gate.build_jobs(
        output_root=tmp_path,
        levels=("medium",),
        arms=("A",),
        orders=_orders(),
        contiguous_outage_weight=100.0,
    )

    assert len(jobs) == 1
    command = list(jobs[0].command)
    assert (
        command[command.index("--contiguous_outage_weight") + 1]
        == "100.0"
    )
    assert jobs[0].contiguous_outage_weight == 100.0


def test_build_jobs_records_a2g_potential_weight(tmp_path):
    jobs = gate.build_jobs(
        output_root=tmp_path,
        levels=("medium",),
        arms=("A",),
        orders=_orders(),
        contiguous_outage_weight=100.0,
        a2g_potential_weight=10.0,
    )

    command = list(jobs[0].command)
    assert command[command.index("--a2g_potential_weight") + 1] == "10.0"
    assert jobs[0].a2g_potential_weight == 10.0


def test_build_jobs_allows_extended_episode_gate(tmp_path):
    jobs = gate.build_jobs(
        output_root=tmp_path,
        levels=("high",),
        arms=("AB",),
        orders=_orders(),
        episodes=300,
    )

    assert len(jobs) == 1
    assert jobs[0].episodes == 300
    command = list(jobs[0].command)
    assert command[command.index("--episodes") + 1] == "300"
