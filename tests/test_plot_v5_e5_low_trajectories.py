from pathlib import Path

import pytest

from plot_v5_e5_low_trajectories import evaluate_all
import plot_v5_e5_low_trajectories as figure_module


ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    any(
        not spec["run"].is_dir()
        for spec in figure_module.METHOD_SPECS.values()
        if "run" in spec
    )
    or any(
        not spec["actor"].is_file()
        for spec in figure_module.METHOD_SPECS.values()
        if "actor" in spec
    ),
    reason="legacy V5 E5 actor/run snapshot is unavailable",
)


def test_all_e5_low_actor_replays_match_recorded_metrics():
    results = evaluate_all()
    assert set(results) == {
        "DRM-HO",
        "MCO-A* adaptation",
        "EEGA+TD3",
        "Distance-TSP+TD3",
        "Yang-style+TD3",
        "DRL-SA",
        "SA-D3QN",
    }
    assert results["DRM-HO"]["report"]["task_time_s"] == 169.0
    assert results["MCO-A* adaptation"]["report"]["task_time_s"] == 287.5
    assert results["DRL-SA"]["report"]["task_time_s"] == 219.5
    assert results["SA-D3QN"]["report"]["task_time_s"] == 200.0
