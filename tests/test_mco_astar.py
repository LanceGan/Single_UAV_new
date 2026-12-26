import numpy as np
import pytest

from astar_planner import SpatialGraph
from mco_astar import MCOAStarPlanner, _resample_polyline_from_position


def _graph_and_points():
    graph = SpatialGraph.build(length=4.0, width=2.0, spacing=1.0)
    return graph, graph.grid_node_at((0.0, 0.0)), graph.grid_node_at((4.0, 0.0))


def test_mco_astar_uses_shortest_path_when_outage_streak_fits():
    graph, start, goal = _graph_and_points()
    outage = np.zeros(len(graph.positions), dtype=bool)
    outage[:5] = True
    planner = MCOAStarPlanner(graph=graph, outage_by_node=outage, qos_slots=4)

    result = planner.plan(start_node=start, goal_node=goal)

    assert result.success
    assert result.cost_slots == 4
    assert max(result.outage_streak_slots_path) == 4


def test_mco_astar_detours_when_shortest_path_violates_outage_budget():
    graph, start, goal = _graph_and_points()
    outage = np.zeros(len(graph.positions), dtype=bool)
    outage[:5] = True
    planner = MCOAStarPlanner(graph=graph, outage_by_node=outage, qos_slots=3)

    result = planner.plan(start_node=start, goal_node=goal)

    assert result.success
    assert result.cost_slots == 6
    assert max(result.outage_streak_slots_path) <= 3
    assert result.node_path != tuple(range(5))


def test_mco_astar_rejects_a_goal_inside_the_upload_guard_ring():
    graph, start, goal = _graph_and_points()
    planner = MCOAStarPlanner(
        graph=graph,
        outage_by_node=np.zeros(len(graph.positions), dtype=bool),
        qos_slots=12,
    )

    result = planner.plan(
        start_node=start,
        goal_node=goal,
        blocked_nodes=(goal,),
    )

    assert not result.success
    assert result.status == "blocked_goal"


def test_mco_astar_paper_average_uses_probability_and_distance_cost():
    graph, start, goal = _graph_and_points()
    planner = MCOAStarPlanner(
        graph=graph,
        outage_by_node=np.zeros(len(graph.positions), dtype=bool),
        qos_slots=50,
        paper_average=True,
        outage_probability_by_node=np.full(
            len(graph.positions), 0.8, dtype=float
        ),
        outage_threshold=0.5,
        outage_bucket_s=0.5,
        speed_m_s=1.0,
        world_unit_m=1.0,
    )

    result = planner.plan(start_node=start, goal_node=goal)

    assert result.success
    assert result.cost_distance_m == pytest.approx(4.0)
    assert result.outage_duration_s_path[-1] == pytest.approx(3.2)


def test_mco_astar_paper_average_resets_below_edge_threshold():
    graph = SpatialGraph.build(length=3.0, width=1.0, spacing=1.0)
    start = graph.grid_node_at((0.0, 0.0))
    goal = graph.grid_node_at((3.0, 0.0))
    probabilities = np.full(len(graph.positions), 0.1, dtype=float)
    probabilities[graph.grid_node_at((0.0, 0.0))] = 0.8
    probabilities[graph.grid_node_at((1.0, 0.0))] = 0.8
    planner = MCOAStarPlanner(
        graph=graph,
        outage_by_node=np.zeros(len(graph.positions), dtype=bool),
        qos_slots=50,
        paper_average=True,
        outage_probability_by_node=probabilities,
        outage_threshold=0.5,
        outage_bucket_s=0.5,
        speed_m_s=1.0,
        world_unit_m=1.0,
    )

    result = planner.plan(start_node=start, goal_node=goal)

    assert result.success
    assert result.outage_duration_s_path[1] == pytest.approx(0.8)
    assert result.outage_duration_s_path[-1] == pytest.approx(0.0)


def test_mco_astar_rejects_intermediate_outage_over_budget():
    graph, start, goal = _graph_and_points()

    def transition_samples(source, destination):
        source_point = graph.positions[source]
        destination_point = graph.positions[destination]
        midpoint = (source_point + destination_point) / 2.0
        return (midpoint, destination_point)

    planner = MCOAStarPlanner(
        graph=graph,
        outage_by_node=np.zeros(len(graph.positions), dtype=bool),
        qos_slots=1,
        transition_step=graph.spacing / 2.0,
    )
    # Attach the sampler to the immutable graph for this focused test.
    object.__setattr__(graph, "transition_samples", transition_samples)
    object.__setattr__(
        graph,
        "is_outage_at",
        lambda point: 0.5 <= point[0] <= 1.0 and np.isclose(point[1], 0.0),
    )

    result = planner.plan(start_node=start, goal_node=goal)

    assert result.success
    assert result.node_path != tuple(range(5))


def test_mco_polyline_sampler_uses_arc_length_across_grid_corners():
    side = 0.1  # 10 m in World units
    samples = _resample_polyline_from_position(
        (0.0, 0.0),
        ((0.0, 0.0), (side, 0.0), (side, side)),
        spacing=0.02,
    )
    assert np.linalg.norm(samples[1] - samples[0]) == pytest.approx(0.02)
    assert np.linalg.norm(samples[5] - samples[4]) == pytest.approx(0.02)
    assert np.linalg.norm(samples[6] - samples[5]) == pytest.approx(0.02)
    assert np.linalg.norm(samples[-1] - np.asarray([side, side])) < 1e-12
