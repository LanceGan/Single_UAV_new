"""MCO-A* trajectory baseline adapted to the World simulation.

The implemented search follows the load-bearing MCO-A* formulation: the state
contains both position and the current contiguous G2A outage streak, and states
exceeding the outage budget are pruned. The original grid is adapted to the
active World eight-neighbour lattice.

The source method does not model uplink offloading. In the frozen final
protocol, the guide plans only each consecutive point-to-point segment and
does not insert upload-aware waits; the shared World replay determines whether
each inspection arrival satisfies the segment upload constraint.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import itertools
import math
import time
from typing import Sequence

import numpy as np

from astar_planner import SpatialGraph


@dataclass(frozen=True)
class MCOPathResult:
    status: str
    node_path: tuple[int, ...]
    outage_streak_slots_path: tuple[int, ...]
    cost_slots: float
    expansions: int
    generated_states: int
    runtime_s: float
    optimality_proven: bool
    message: str
    cost_distance_m: float = 0.0
    outage_duration_s_path: tuple[float, ...] = ()

    @property
    def success(self) -> bool:
        return self.status == "success"


class MCOAStarPlanner:
    """Shortest path subject to a hard cap on contiguous outage slots."""

    def __init__(
        self,
        *,
        graph: SpatialGraph,
        outage_by_node: Sequence[bool],
        qos_slots: int,
        max_expansions: int = 500_000,
        max_runtime_s: float = 120.0,
        transition_step: float | None = None,
        paper_average: bool = False,
        outage_probability_by_node: Sequence[float] | None = None,
        outage_threshold: float = 0.5,
        outage_bucket_s: float = 0.5,
        speed_m_s: float = 20.0,
        world_unit_m: float = 100.0,
    ):
        self.graph = graph
        self.outage_by_node = np.asarray(outage_by_node, dtype=bool)
        self.qos_slots = int(qos_slots)
        self.max_expansions = int(max_expansions)
        self.max_runtime_s = float(max_runtime_s)
        self.transition_step = (
            float(transition_step)
            if transition_step is not None
            else float(getattr(graph, "spacing", 1.0))
        )
        self.paper_average = bool(paper_average)
        self.outage_probability_by_node = (
            None
            if outage_probability_by_node is None
            else np.asarray(outage_probability_by_node, dtype=float)
        )
        self.outage_threshold = float(outage_threshold)
        self.outage_bucket_s = float(outage_bucket_s)
        self.speed_m_s = float(speed_m_s)
        self.world_unit_m = float(world_unit_m)
        if len(self.outage_by_node) != len(graph.positions):
            raise ValueError("outage_by_node must align with graph positions")
        if self.qos_slots < 0:
            raise ValueError("qos_slots must be non-negative")
        if self.transition_step <= 0.0:
            raise ValueError("transition_step must be positive")
        if self.outage_bucket_s <= 0.0:
            raise ValueError("outage_bucket_s must be positive")
        if self.speed_m_s <= 0.0:
            raise ValueError("speed_m_s must be positive")
        if self.paper_average and self.outage_probability_by_node is None:
            raise ValueError(
                "paper_average mode requires outage_probability_by_node"
            )
        if self.outage_probability_by_node is not None and len(
            self.outage_probability_by_node
        ) != len(graph.positions):
            raise ValueError(
                "outage_probability_by_node must align with graph positions"
            )

    def _transition_samples(self, node: int, destination: int):
        sample_fn = getattr(self.graph, "transition_samples", None)
        if sample_fn is None:
            return (self.graph.positions[int(destination)],)
        return sample_fn(node, destination)

    def _heuristic(self, node: int, goal_node: int) -> int:
        distance = float(np.linalg.norm(
            self.graph.positions[goal_node] - self.graph.positions[node]
        ))
        if self.paper_average:
            return int(math.ceil(distance * self.world_unit_m - 1e-12))
        return int(
            math.ceil(
                max(0.0, distance) / self.transition_step - 1e-12
            )
        )

    def _bucket(self, outage_s: float) -> int:
        return int(
            math.floor(
                max(0.0, float(outage_s)) / self.outage_bucket_s + 1e-12
            )
        )

    def plan(
        self,
        *,
        start_node: int,
        goal_node: int,
        blocked_nodes: Sequence[int] = (),
        initial_outage_streak_slots: int = 0,
    ) -> MCOPathResult:
        started = time.monotonic()
        blocked = set(int(node) for node in blocked_nodes)
        if not 0 <= start_node < len(self.graph.positions):
            raise IndexError("start_node is outside graph")
        if not 0 <= goal_node < len(self.graph.positions):
            raise IndexError("goal_node is outside graph")
        if goal_node in blocked:
            return MCOPathResult(
                "blocked_goal", (), (), 0, 0, 0, 0.0, False,
                "goal node is blocked by the target protection disk",
            )

        initial_streak = max(0, int(initial_outage_streak_slots))
        if initial_streak > self.qos_slots:
            return MCOPathResult(
                "infeasible_start", (), (), 0, 0, 0, 0.0, False,
                "initial contiguous outage already exceeds the budget",
            )

        initial_outage_s = (
            float(initial_streak) * 0.1
            if self.paper_average
            else float(initial_streak)
        )
        initial_state = (
            (int(start_node), self._bucket(initial_outage_s))
            if self.paper_average
            else (int(start_node), initial_streak)
        )
        frontier: list[tuple[float, float, int, int, int]] = []
        tie_breaker = itertools.count()
        heapq.heappush(
            frontier,
            (
                self._heuristic(start_node, goal_node),
                0,
                next(tie_breaker),
                start_node,
                initial_state[1],
            ),
        )
        best_cost = {initial_state: 0}
        parents: dict[tuple[int, int], tuple[int, int] | None] = {initial_state: None}
        outage_at = {initial_state: initial_outage_s}
        expansions = 0
        generated = 1

        while frontier:
            if expansions >= self.max_expansions:
                return MCOPathResult(
                    "expansion_limit", (), (), 0, expansions, generated,
                    time.monotonic() - started, False,
                    "maximum expansions reached before the goal",
                )
            if time.monotonic() - started > self.max_runtime_s:
                return MCOPathResult(
                    "time_limit", (), (), 0, expansions, generated,
                    time.monotonic() - started, False,
                    "wall-clock limit reached before the goal",
                )

            _, cost, _, node, streak = heapq.heappop(frontier)
            state = (node, streak)
            if cost != best_cost.get(state):
                continue
            if node == goal_node:
                states = []
                cursor: tuple[int, int] | None = state
                while cursor is not None:
                    states.append(cursor)
                    cursor = parents[cursor]
                states.reverse()
                return MCOPathResult(
                    "success",
                    tuple(item[0] for item in states),
                    tuple(
                        (
                            int(round(outage_at[state] / 0.1))
                            if self.paper_average
                            else int(outage_at[state])
                        )
                        for state in states
                    ),
                    cost,
                    expansions,
                    generated,
                    time.monotonic() - started,
                    True,
                    "shortest feasible trajectory on the search lattice",
                    cost_distance_m=(
                        float(cost) if self.paper_average else 0.0
                    ),
                    outage_duration_s_path=tuple(
                        float(outage_at[state]) for state in states
                    ),
                )

            expansions += 1
            for destination in self.graph.neighbors[node]:
                if destination in blocked and destination != start_node:
                    continue
                transition_samples = self._transition_samples(
                    node,
                    destination,
                )
                if self.paper_average:
                    distance_m = (
                        float(np.linalg.norm(
                            self.graph.positions[destination]
                            - self.graph.positions[node]
                        ))
                        * self.world_unit_m
                    )
                    probability = 0.5 * (
                        float(self.outage_probability_by_node[node])
                        + float(self.outage_probability_by_node[destination])
                    )
                    next_outage = (
                        float(outage_at[state])
                        + probability * distance_m / self.speed_m_s
                        if probability >= self.outage_threshold
                        else 0.0
                    )
                    if next_outage > self.qos_slots * 0.1 + 1e-9:
                        continue
                    next_state = (
                        int(destination),
                        self._bucket(next_outage),
                    )
                    next_cost = cost + distance_m
                else:
                    outage_fn = getattr(self.graph, "is_outage_at", None)
                    next_streak = streak
                    feasible = True
                    for sample in transition_samples:
                        is_outage = (
                            bool(outage_fn(sample))
                            if outage_fn is not None
                            else bool(self.outage_by_node[destination])
                        )
                        next_streak = next_streak + 1 if is_outage else 0
                        if next_streak > self.qos_slots:
                            feasible = False
                            break
                    if not feasible:
                        continue
                    next_state = (int(destination), next_streak)
                    next_cost = cost + len(transition_samples)
                    next_outage = float(next_streak)
                if next_cost >= best_cost.get(next_state, 1 << 60):
                    continue
                best_cost[next_state] = next_cost
                parents[next_state] = state
                outage_at[next_state] = next_outage
                generated += 1
                heapq.heappush(
                    frontier,
                    (
                        next_cost + self._heuristic(destination, goal_node),
                        next_cost,
                        next(tie_breaker),
                        destination,
                        next_state[1],
                    ),
                )

        return MCOPathResult(
            "exhausted", (), (), 0, expansions, generated,
            time.monotonic() - started, False,
            "all feasible states were exhausted",
        )


def _resample_polyline_from_position(
    position: Sequence[float],
    route: Sequence[Sequence[float]],
    spacing: float,
) -> list[np.ndarray]:
    """Sample a route by arc length while preserving corners.

    The source MCO-A* evaluator flies a continuous timed polyline at a fixed
    cruise speed. Sampling each lattice vertex as a mandatory 0.1 s endpoint
    instead forces short residual steps (for example 1.421 m/s at the end of a
    14.142 m diagonal edge). Sampling along the continuous polyline avoids
    that discretization artifact.
    """
    spacing = float(spacing)
    if spacing <= 0.0:
        raise ValueError("sample spacing must be positive")
    start = np.asarray(position, dtype=float).reshape(2)
    vertices: list[np.ndarray] = [start]
    for point in route:
        candidate = np.asarray(point, dtype=float).reshape(2)
        if np.linalg.norm(candidate - vertices[-1]) > 1e-12:
            vertices.append(candidate)
    if len(vertices) == 1:
        return vertices

    lengths = [
        float(np.linalg.norm(stop - begin))
        for begin, stop in zip(vertices[:-1], vertices[1:])
    ]
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    total = float(cumulative[-1])

    def point_at(distance: float) -> np.ndarray:
        index = int(np.searchsorted(cumulative, distance, side="right") - 1)
        index = min(max(index, 0), len(lengths) - 1)
        fraction = (
            (distance - float(cumulative[index])) / lengths[index]
            if lengths[index] > 0.0
            else 0.0
        )
        return vertices[index] + fraction * (
            vertices[index + 1] - vertices[index]
        )

    samples = [vertices[0]]
    distance = spacing
    while distance < total - 1e-12:
        sample = point_at(distance)
        if np.linalg.norm(sample - samples[-1]) > 1e-12:
            samples.append(sample)
        distance += spacing
    if np.linalg.norm(vertices[-1] - samples[-1]) > 1e-12:
        samples.append(vertices[-1])
    return samples


class MCOAStarGuide:
    """Deterministic fixed-order guide using adapted MCO-A* trajectories."""

    def __init__(
        self,
        *,
        world,
        graph: SpatialGraph,
        arrival_radius: float | None = None,
        guard_margin: float | None = None,
        max_expansions_per_search: int = 500_000,
        max_runtime_s_per_search: float = 120.0,
        qos_slots_override: int | None = None,
        profile: str = "hard-qos",
        freeze_path: bool = False,
    ):
        self.world = world
        self.graph = graph
        final = getattr(world, "protocol_mode", "legacy") == "final"
        self.final_protocol = final
        self.arrival_radius = float(
            world.distance if arrival_radius is None else arrival_radius
        )
        self.guard_margin = float(
            (0.0 if final else 0.15) if guard_margin is None else guard_margin
        )
        self.outage_probability_by_node = np.asarray([
            (
                world.radio_maps.g2a_probability(point * 100.0)
                if final
                else world.radio_maps.g2a_outage_probability(point / 10.0)
            )
            for point in graph.positions
        ], dtype=float)
        self.outage_by_node = (
            self.outage_probability_by_node
            >= getattr(world, "outage_probability_threshold", 0.5)
        )
        qos_slots = (
            int(round(world.outage_max_s / world.delta_T))
            if qos_slots_override is None
            else int(qos_slots_override)
        )
        self.planner = MCOAStarPlanner(
            graph=graph,
            outage_by_node=self.outage_by_node,
            qos_slots=qos_slots,
            max_expansions=max_expansions_per_search,
            max_runtime_s=max_runtime_s_per_search,
            transition_step=getattr(graph, "transition_spacing", None),
            paper_average=final,
            outage_probability_by_node=self.outage_probability_by_node,
            outage_threshold=float(
                getattr(world, "outage_probability_threshold", 0.5)
            ),
            outage_bucket_s=0.5,
            speed_m_s=float(
                getattr(
                    getattr(world, "final_protocol", None),
                    "speed_max_mps",
                    20.0,
                )
            ),
            world_unit_m=100.0,
        )
        self.profile = str(profile)
        self.freeze_path = bool(freeze_path)
        self.route: list[np.ndarray] = []
        self.follow_points: list[np.ndarray] = []
        self.index = 0
        self.key = None
        self.search_count = 0
        self.search_expansions = 0
        self.search_generated_states = 0
        self.search_runtime_s = 0.0
        self.search_failures: list[dict[str, object]] = []
        self.plan_history: list[dict[str, object]] = []

    def _record_search(self, result: MCOPathResult, *, purpose: str) -> None:
        self.search_count += 1
        self.search_expansions += result.expansions
        self.search_generated_states += result.generated_states
        self.search_runtime_s += result.runtime_s
        if not result.success:
            self.search_failures.append({
                "purpose": purpose,
                "status": result.status,
                "message": result.message,
            })

    def planner_audit(self) -> dict[str, object]:
        return {
            "algorithm": (
                "MCO-A* paper-average model on 10 m eight-neighbour lattice"
                if self.final_protocol
                else "MCO-A* adapted to 25 m / 0.5 s lattice"
            ),
            "search_lattice_m": 10.0 if self.final_protocol else 25.0,
            "execution_substep_m": (
                float(getattr(self.graph, "transition_spacing", 0.0)) * 100.0
                if self.final_protocol
                else 25.0
            ),
            "execution_follower": (
                "constant-cruise arc-length polyline"
                if self.final_protocol
                else "legacy-grid-action"
            ),
            "cruise_speed_mps": (
                self.planner.speed_m_s if self.final_protocol else None
            ),
            "neighbourhood": (
                "eight-neighbour" if self.final_protocol else "four-neighbour"
            ),
            "route_reaction_to_pending_upload": (
                None if self.freeze_path else "legacy_upload_hub"
            ),
            "risk_integration": "paper_average" if self.final_protocol else "binary_substeps",
            "outage_bucket_s": 0.5 if self.final_protocol else None,
            "cost": "physical_distance_m" if self.final_protocol else "substep_count",
            "profile": self.profile,
            "planning_a2g": False,
            "path_frozen": self.freeze_path,
            "qos_constraint": "max_contiguous_outage",
            "qos_slots": self.planner.qos_slots,
            "searches": self.search_count,
            "expansions": self.search_expansions,
            "generated_states": self.search_generated_states,
            "runtime_s": self.search_runtime_s,
            "failures": list(self.search_failures),
            "plans": list(self.plan_history),
            "optimality_scope": "shortest feasible trajectory per planned segment on the adapted lattice",
        }

    def _nearest_node(self, point: Sequence[float]) -> int:
        distances = np.linalg.norm(self.graph.positions - np.asarray(point, dtype=float), axis=1)
        return int(np.argmin(distances))

    def _current_outage_slots(self) -> int:
        return int(round(
            float(self.world.current_contiguous_outage_s) / self.world.delta_T
        ))

    def _target_blocked_nodes(self, target_node: int) -> set[int]:
        target = self.graph.positions[target_node]
        radius = self.arrival_radius + self.guard_margin
        inside = np.linalg.norm(self.graph.positions - target, axis=1) <= radius + 1e-12
        blocked = set(int(node) for node in np.flatnonzero(inside))
        blocked.discard(int(target_node))
        return blocked

    def _plan_upload_hub(
        self,
        *,
        source_node: int,
        target_node: int,
        blocked: set[int],
    ) -> MCOPathResult:
        target = self.graph.positions[target_node]
        source = self.graph.positions[source_node]
        blocked_mask = np.zeros(len(self.graph.positions), dtype=bool)
        blocked_mask[list(blocked)] = True
        candidates = np.flatnonzero(~blocked_mask & ~self.outage_by_node)
        if len(candidates) == 0:
            raise RuntimeError("MCO-A* guide found no safe upload hub")

        detour = (
            np.linalg.norm(self.graph.positions[candidates] - source, axis=1)
            + np.linalg.norm(self.graph.positions[candidates] - target, axis=1)
        )
        order = candidates[np.argsort(detour, kind="stable")]
        failures = []
        for hub in order:
            result = self.planner.plan(
                start_node=source_node,
                goal_node=int(hub),
                blocked_nodes=tuple(blocked),
                initial_outage_streak_slots=self._current_outage_slots(),
            )
            self._record_search(result, purpose="upload_hub")
            if result.success:
                return result
            failures.append(result.status)
        unique = sorted(set(failures))
        raise RuntimeError(
            "MCO-A* guide could not reach any safe upload hub; "
            f"planner statuses={unique}"
        )

    def _plan(self, position: np.ndarray) -> None:
        source_node = self._nearest_node(position)
        target_node = self._nearest_node(self.world.target_loc)
        if self.freeze_path:
            result = self.planner.plan(
                start_node=source_node,
                goal_node=target_node,
                initial_outage_streak_slots=self._current_outage_slots(),
            )
            purpose = "frozen_target"
            self._record_search(result, purpose=purpose)
        elif self.world.transmit:
            result = self.planner.plan(
                start_node=source_node,
                goal_node=target_node,
                initial_outage_streak_slots=self._current_outage_slots(),
            )
            purpose = "target"
            self._record_search(result, purpose=purpose)
        else:
            blocked = self._target_blocked_nodes(target_node)
            result = self._plan_upload_hub(
                source_node=source_node,
                target_node=target_node,
                blocked=blocked,
            )
            purpose = "upload_hub"
        if not result.success:
            raise RuntimeError(f"MCO-A* route planning failed: {result.message}")
        self.route = [self.graph.positions[node].copy() for node in result.node_path]
        self.follow_points = (
            _resample_polyline_from_position(
                position,
                self.route,
                self.world.dist_max,
            )
            if self.final_protocol
            else []
        )
        self.index = 0
        self.key = (
            self.world.Traverse_order,
            None
            if self.freeze_path
            else bool(self.world.transmit),
        )
        self.plan_history.append({
            "traverse_order": int(self.world.Traverse_order),
            "purpose": purpose,
            "transmit": bool(self.world.transmit),
            "start_node": source_node,
            "target_node": target_node,
            "goal_node": int(result.node_path[-1]),
            "path_nodes": len(result.node_path),
            "path_steps": len(result.node_path) - 1,
            "path_distance_m": float(result.cost_distance_m),
            "outage_streak_end_slots": result.outage_streak_slots_path[-1],
            "outage_duration_end_s": (
                result.outage_duration_s_path[-1]
                if result.outage_duration_s_path
                else 0.0
            ),
            "status": result.status,
        })

    def action(self) -> np.ndarray:
        world = self.world
        position = np.array([world.UAVs[0].x, world.UAVs[0].y], dtype=float)
        off_route = not self.final_protocol and (
            self.index < len(self.route)
            and np.linalg.norm(self.route[self.index] - position) > 1e-8
        )
        expected_key = (
            world.Traverse_order,
            None
            if self.freeze_path
            else bool(world.transmit),
        )
        if self.key != expected_key or off_route:
            self._plan(position)

        if self.final_protocol:
            while (
                self.index < len(self.follow_points)
                and np.linalg.norm(self.follow_points[self.index] - position)
                <= 1e-8
            ):
                self.index += 1
            if self.index >= len(self.follow_points):
                return np.zeros(2)
            target = self.follow_points[self.index]
            delta = target - position
            distance = float(np.linalg.norm(delta))
            if distance <= 1e-12:
                self.index += 1
                return np.zeros(2)
            move_distance = min(distance, world.dist_max)
            if distance <= world.dist_max + 1e-12:
                self.index += 1
            speed = move_distance * 100.0 / world.delta_T
            return np.asarray(
                [speed, math.atan2(delta[1], delta[0])], dtype=float
            )

        while (
            self.index < len(self.route)
            and np.linalg.norm(self.route[self.index] - position) <= 1e-8
        ):
            self.index += 1
        if self.index >= len(self.route):
            return np.zeros(2)

        target = self.route[self.index]
        delta = target - position
        distance = float(np.linalg.norm(delta))
        if distance > world.dist_max + 1e-8:
            raise RuntimeError(
                f"MCO-A* route edge is {distance:.6f}, above World limit {world.dist_max:.6f}"
            )
        self.index += 1
        if distance <= 1e-12:
            return np.zeros(2)
        return np.array([math.atan2(delta[1], delta[0]), distance], dtype=float)
