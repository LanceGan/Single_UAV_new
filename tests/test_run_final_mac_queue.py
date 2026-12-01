from collections import Counter

import run_final_mac_queue as queue
from simulation_protocol import PROTOCOL


def test_mac_queue_has_exactly_fifteen_training_jobs():
    jobs = queue.build_jobs("python3")
    assert len(jobs) == 15
    assert Counter(job.group for job in jobs) == {"E5": 9, "E4B": 6}
    assert Counter(job.level for job in jobs) == {
        "low": 5,
        "medium": 5,
        "high": 5,
    }
    for job in jobs:
        command = list(job.command)
        assert command[command.index("--total_steps") + 1] == str(
            PROTOCOL.horizon_steps
        )
        assert command[command.index("--episodes") + 1] == str(
            PROTOCOL.training_episodes
        )


def test_mac_queue_contains_only_planned_original_baselines():
    ids = {job.job_id for job in queue.build_jobs("python3")}
    assert any("communication_tsp" in job_id for job_id in ids)
    assert any("eega" in job_id for job_id in ids)
    assert any("weighted_tsp" in job_id for job_id in ids)
    assert not any("wu_" in job_id.lower() for job_id in ids)
    assert not any("capud" in job_id.lower() for job_id in ids)


def test_weight_scan_uses_exact_weights_and_same_priga_order():
    jobs = {
        job.job_id: job
        for job in queue.build_jobs("python3")
        if job.group == "E4B"
    }
    for level in ("low", "medium", "high"):
        heavy_time = jobs[f"E4B/w80-20/{level}"]
        heavy_delay = jobs[f"E4B/w20-80/{level}"]
        assert heavy_time.order == heavy_delay.order
        assert heavy_time.command[heavy_time.command.index("--objective_w1") + 1] == "0.8"
        assert heavy_time.command[heavy_time.command.index("--objective_w2") + 1] == "0.2"
        assert heavy_delay.command[heavy_delay.command.index("--objective_w1") + 1] == "0.2"
        assert heavy_delay.command[heavy_delay.command.index("--objective_w2") + 1] == "0.8"
