"""Wu et al. dual-radio-map and A* adaptation for the final P3 protocol.

The published equations contain two internally inconsistent symbols:

* Eq. (19) calls its quantity the empirical *minimum* RSRP but prints
  ``arg max``.  This implementation follows the safety meaning and uses the
  minimum fading realization.
* Eq. (41) selects the strongest RSRP cell but also writes ``arg max`` for the
  outage probability.  This implementation selects the cell with the largest
  worst-case RSRP and reports that same cell's COP.

The source paper uses a 10 m analysis grid.  This P3 adapter uses the frozen
5 m maps and validates every denser 2 m execution sample; it therefore remains
compatible with the final World while preserving Wu's hard per-node
COP/RSRP traversal rule.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import heapq
import itertools
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from journal.final_radio_maps import FinalRadioMaps
from journal.radio_map_v6 import fading_bank
from simulation_protocol import PROTOCOL


WU_P3_ADAPTED_RSRP_THRESHOLD_DBM = -100.0


@dataclass(frozen=True)
class WuMapSettings:
    samples: int = 10000
    fading_seed: int = 20261201
    p_threshold_dbm: float = -84.0
    cop_threshold: float = 0.7
    sinr_threshold_db: float = 0.0
    association: str = "max_rsrp"


@dataclass(frozen=True)
class WuMapQuery:
    rsrp_dbm: float
    cop: float
    p3_cop: float
    sector: int
    passable: bool
    x_m: float
    y_m: float


class WuRadioMaps:
    """Wu-compatible COP and worst-case RSRP maps on the P3 grid."""

    def __init__(
        self,
        maps: FinalRadioMaps,
        settings: WuMapSettings = WuMapSettings(),
    ) -> None:
        self.final_maps = maps
        self.settings = settings
        bundle = maps.bundle
        mean_power = np.asarray(
            bundle.g2a["sector_mean_received_power_w"], dtype=float
        )
        los = np.asarray(bundle.g2a["sector_los"], dtype=bool)
        outage_evaluation = np.asarray(
            bundle.g2a["sector_outage_evaluation"], dtype=float
        )
        if mean_power.shape != los.shape or mean_power.shape != outage_evaluation.shape:
            raise ValueError("G2A sector arrays have inconsistent shapes")

        ray, rician = fading_bank(
            int(settings.samples),
            mean_power.shape[-1],
            PROTOCOL.rician_k_db,
            np.random.SeedSequence([int(settings.fading_seed), 0]),
        )
        minimum_los = np.min(rician, axis=0)
        minimum_nlos = np.min(ray, axis=0)
        minimum_fading = np.where(
            los,
            minimum_los[None, None, :],
            minimum_nlos[None, None, :],
        )
        self.sector_min_rsrp_w = mean_power * minimum_fading
        self.sector_rsrp_dbm = 10.0 * np.log10(
            np.maximum(self.sector_min_rsrp_w, 1e-300) * 1000.0
        )
        self.sector_cop = outage_evaluation

        if settings.association not in ("max_rsrp", "dual_quality"):
            raise ValueError(
                "association must be 'max_rsrp' or 'dual_quality'"
            )
        max_rsrp_sector = np.argmax(self.sector_rsrp_dbm, axis=2)
        if settings.association == "max_rsrp":
            # Literal P3 adaptation of the paper text: associate to the
            # strongest worst-case RSRP and use that cell's paired COP.
            self.selected_sector = max_rsrp_sector
        else:
            # P3-adapted dual-quality rule: retain every RSRP-feasible cell,
            # then choose the smallest paired COP.  Ties use stronger RSRP.
            valid = self.sector_rsrp_dbm >= float(settings.p_threshold_dbm)
            any_valid = np.any(valid, axis=2)
            cop_candidate = np.where(valid, self.sector_cop, np.inf)
            minimum_cop = np.min(cop_candidate, axis=2)
            tied = valid & np.isclose(
                self.sector_cop, minimum_cop[..., None], atol=1e-12
            )
            tied_sector = np.argmax(
                np.where(tied, self.sector_rsrp_dbm, -np.inf), axis=2
            )
            self.selected_sector = np.where(
                any_valid, tied_sector, max_rsrp_sector
            )
        selected = self.selected_sector[..., None]
        self.rsrp_dbm = np.take_along_axis(
            self.sector_rsrp_dbm, selected, axis=2
        )[..., 0]
        self.cop = np.take_along_axis(
            self.sector_cop, selected, axis=2
        )[..., 0]
        self.p3_cop = np.asarray(
            bundle.g2a["outage_probability"], dtype=float
        )
        self.passable = (
            (self.rsrp_dbm >= float(settings.p_threshold_dbm))
            & (self.cop <= float(settings.cop_threshold))
        )
        self.rsrp_passable = (
            self.rsrp_dbm >= float(settings.p_threshold_dbm)
        )

    @classmethod
    def from_directory(
        cls,
        map_directory: str | Path = PROTOCOL.map_directory,
        settings: WuMapSettings = WuMapSettings(),
    ) -> "WuRadioMaps":
        return cls(FinalRadioMaps(map_directory), settings)

    @property
    def shape(self) -> tuple[int, int]:
        return self.cop.shape

    @property
    def x_m(self) -> np.ndarray:
        return self.final_maps.x_m

    @property
    def y_m(self) -> np.ndarray:
        return self.final_maps.y_m

    def _nearest(self, xy_m: Sequence[float]) -> tuple[int, int]:
        point = np.asarray(xy_m, dtype=float).reshape(-1)[:2]
        x = float(np.clip(point[0], self.x_m[0], self.x_m[-1]))
        y = float(np.clip(point[1], self.y_m[0], self.y_m[-1]))
        ix = int(np.rint((x - self.x_m[0]) / PROTOCOL.map_resolution_m))
        iy = int(np.rint((y - self.y_m[0]) / PROTOCOL.map_resolution_m))
        return iy, ix

    def query(self, xy_m: Sequence[float]) -> WuMapQuery:
        iy, ix = self._nearest(xy_m)
        return WuMapQuery(
            rsrp_dbm=float(self.rsrp_dbm[iy, ix]),
            cop=float(self.cop[iy, ix]),
            p3_cop=float(self.p3_cop[iy, ix]),
            sector=int(self.selected_sector[iy, ix]),
            passable=bool(self.passable[iy, ix]),
            x_m=float(self.x_m[ix]),
            y_m=float(self.y_m[iy]),
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            rsrp_dbm=self.rsrp_dbm,
            cop=self.cop,
            p3_cop=self.p3_cop,
            passable=self.passable,
            selected_sector=self.selected_sector,
            sector_rsrp_dbm=self.sector_rsrp_dbm,
            sector_cop=self.sector_cop,
            x_m=self.x_m,
            y_m=self.y_m,
            settings_json=np.asarray(json.dumps(asdict(self.settings), sort_keys=True)),
        )
        return path

    def summary(self) -> dict[str, object]:
        return {
            "settings": asdict(self.settings),
            "grid_shape": list(self.shape),
            "grid_m": PROTOCOL.map_resolution_m,
            "rsrp_dbm_range": [float(self.rsrp_dbm.min()), float(self.rsrp_dbm.max())],
            "cop_range": [float(self.cop.min()), float(self.cop.max())],
            "p3_cop_range": [float(self.p3_cop.min()), float(self.p3_cop.max())],
            "passable_fraction": float(self.passable.mean()),
            "rsrp_passable_fraction": float(self.rsrp_passable.mean()),
            "association": (
                "argmax worst-case RSRP; paired with that sector's COP"
                if self.settings.association == "max_rsrp"
                else "minimum paired COP among RSRP-feasible sectors"
            ),
            "association_mode": self.settings.association,
            "p3_budget_cop": "frozen P3 min-outage COP map",
            "eq19_correction": "minimum RSRP over fading samples",
            "eq41_correction": (
                "max RSRP then associated COP"
                if self.settings.association == "max_rsrp"
                else "RSRP-feasible set, then minimum COP"
            ),
        }


@dataclass(frozen=True)
class WuPath:
    source_node: int
    target_node: int
    status: str
    node_indices: tuple[int, ...]
    points_m: np.ndarray
    length_m: float
    mean_rate_mb_s: float
    max_cop: float
    peak_continuous_outage_s: float
    min_rsrp_dbm: float
    expansions: int
    cop_samples: np.ndarray
    rsrp_samples_dbm: np.ndarray
    rate_samples_mb_s: np.ndarray

    @property
    def success(self) -> bool:
        return self.status == "success"


class WuAStarPlanner:
    """Eight-neighbour A* with Wu's hard COP/RSRP node constraints."""

    NEIGHBORS = (
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    )

    def __init__(
        self,
        maps: WuRadioMaps,
        *,
        max_expansions: int = 1_000_000,
        constraint_mode: str = "hard",
    ) -> None:
        if constraint_mode not in ("hard", "p3_budget", "p3_budget_exact"):
            raise ValueError(
                "constraint_mode must be 'hard', 'p3_budget', or 'p3_budget_exact'"
            )
        self.maps = maps
        self.max_expansions = int(max_expansions)
        self.constraint_mode = constraint_mode
        self._a2g_rate = maps.final_maps.a2g_nominal_rate_mb_s
        self._cop_grid = np.asarray(
            maps.cop if constraint_mode == "hard" else maps.p3_cop,
            dtype=float,
        )
        self._rsrp_grid = np.asarray(maps.rsrp_dbm, dtype=float)
        self._risk_graph_cache: dict[float, object] = {}
        self._dijkstra_cache: dict[tuple[float, int], tuple[np.ndarray, np.ndarray]] = {}
        ny, nx = maps.shape
        y, x = np.indices((ny, nx))
        self._xy_by_flat = np.column_stack(
            (
                maps.x_m[x.ravel()],
                maps.y_m[y.ravel()],
            )
        )
        self._edge_risk: dict[tuple[int, int], np.ndarray] = {}
        self._edge_rsrp_ok: dict[tuple[int, int], np.ndarray] = {}
        self._edge_hard_ok: dict[tuple[int, int], np.ndarray] = {}
        if self.constraint_mode in ("hard", "p3_budget"):
            self._prepare_edge_maps()

    def _bilinear_field(
        self,
        field: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
    ) -> np.ndarray:
        ux = (x - self.maps.x_m[0]) / PROTOCOL.map_resolution_m
        uy = (y - self.maps.y_m[0]) / PROTOCOL.map_resolution_m
        ix = np.clip(np.floor(ux).astype(int), 0, len(self.maps.x_m) - 2)
        iy = np.clip(np.floor(uy).astype(int), 0, len(self.maps.y_m) - 2)
        tx = np.clip(ux - ix, 0.0, 1.0)
        ty = np.clip(uy - iy, 0.0, 1.0)
        lower = field[iy, ix] * (1.0 - tx) + field[iy, ix + 1] * tx
        upper = field[iy + 1, ix] * (1.0 - tx) + field[iy + 1, ix + 1] * tx
        return lower * (1.0 - ty) + upper * ty

    def _prepare_edge_maps(self) -> None:
        """Cache 2 m execution risk on every 5/7 m A* edge.

        The original per-search implementation sampled the radio map inside
        every neighbor expansion.  Repeating that for all 90 node pairs made
        the all-pairs path library impractically slow.  These arrays preserve
        the same 2 m samples and turn each later expansion into O(1) indexing.
        """
        ny, nx = self.maps.shape
        yy, xx = np.indices((ny, nx))
        spacing = PROTOCOL.speed_max_mps * PROTOCOL.delta_t_s
        p_threshold = float(
            getattr(self.maps.settings, "p_threshold_dbm", -math.inf)
        )
        cop_threshold = float(
            getattr(
                self.maps.settings,
                "cop_threshold",
                PROTOCOL.outage_probability_threshold,
            )
        )
        risk_field = (
            self.maps.cop
            if self.constraint_mode == "hard"
            else self.maps.p3_cop
        )
        for dy, dx in self.NEIGHBORS:
            jy, jx = yy + dy, xx + dx
            valid = (jy >= 0) & (jy < ny) & (jx >= 0) & (jx < nx)
            start_x = self.maps.x_m[xx]
            start_y = self.maps.y_m[yy]
            end_x = self.maps.x_m[np.clip(jx, 0, nx - 1)]
            end_y = self.maps.y_m[np.clip(jy, 0, ny - 1)]
            distance = np.hypot(end_x - start_x, end_y - start_y)
            count = np.maximum(1, np.ceil(distance / spacing).astype(int))
            risk = np.zeros((ny, nx), dtype=np.float32)
            min_rsrp = np.full((ny, nx), np.inf, dtype=np.float32)
            all_hard = valid.copy()
            for step in range(1, 5):
                fraction = np.minimum(step / count, 1.0)
                active = valid & (count >= step)
                x = start_x + fraction * (end_x - start_x)
                y = start_y + fraction * (end_y - start_y)
                cop = self._bilinear_field(risk_field, x, y)
                rsrp = self._bilinear_field(self.maps.rsrp_dbm, x, y)
                risk += np.where(
                    active,
                    cop
                    * (cop >= PROTOCOL.outage_probability_threshold)
                    * PROTOCOL.delta_t_s,
                    0.0,
                ).astype(np.float32)
                min_rsrp = np.where(active, np.minimum(min_rsrp, rsrp), min_rsrp)
                all_hard &= (
                    ~active
                    | (
                        (rsrp >= p_threshold)
                        & (cop <= cop_threshold)
                    )
                )
            self._edge_risk[(dy, dx)] = risk
            self._edge_rsrp_ok[(dy, dx)] = (
                min_rsrp >= p_threshold
            )
            self._edge_hard_ok[(dy, dx)] = all_hard

    def _flat(self, iy: int, ix: int) -> int:
        return int(iy * self.maps.shape[1] + ix)

    def _risk_probability(self, point: Sequence[float]) -> float:
        query = self.maps.query(point)
        return query.cop if self.constraint_mode == "hard" else query.p3_cop

    def _index(self, flat: int) -> tuple[int, int]:
        return divmod(int(flat), self.maps.shape[1])

    def _nearest_passable(self, point_m: Sequence[float]) -> int | None:
        iy, ix = self.maps._nearest(point_m)
        mask = (
            self.maps.passable
            if self.constraint_mode == "hard"
            else self.maps.rsrp_passable
        )
        if mask[iy, ix]:
            return self._flat(iy, ix)
        ny, nx = self.maps.shape
        for radius in range(1, 5):
            y0, y1 = max(0, iy - radius), min(ny, iy + radius + 1)
            x0, x1 = max(0, ix - radius), min(nx, ix + radius + 1)
            candidates = np.argwhere(mask[y0:y1, x0:x1])
            if len(candidates):
                candidates[:, 0] += y0
                candidates[:, 1] += x0
                target = np.asarray(point_m, dtype=float).reshape(-1)[:2]
                distance = np.linalg.norm(
                    np.column_stack(
                        (
                            self.maps.x_m[candidates[:, 1]],
                            self.maps.y_m[candidates[:, 0]],
                        )
                    )
                    - target,
                    axis=1,
                )
                best = candidates[int(np.argmin(distance))]
                return self._flat(int(best[0]), int(best[1]))
        return None

    def plan(
        self,
        source_xy_m: Sequence[float],
        target_xy_m: Sequence[float],
    ) -> WuPath:
        direct = self._try_direct_path(source_xy_m, target_xy_m)
        if direct is not None:
            return direct
        if self.constraint_mode == "p3_budget":
            return self._plan_risk_penalty(source_xy_m, target_xy_m)
        if self.constraint_mode == "p3_budget_exact":
            return self._plan_budget_exact(source_xy_m, target_xy_m)
        source = self._nearest_passable(source_xy_m)
        target = self._nearest_passable(target_xy_m)
        if source is None or target is None:
            return self._failure(source, target, "endpoint_not_passable", ())
        ny, nx = self.maps.shape
        goal_y, goal_x = self._index(target)
        target_xy = self._xy_by_flat[target]

        def heuristic(flat: int) -> float:
            return float(np.linalg.norm(self._xy_by_flat[flat] - target_xy))

        tie_breaker = itertools.count()
        initial_h = heuristic(source)
        frontier: list[tuple[float, float, int, float, int]] = [
            (initial_h, -initial_h, next(tie_breaker), 0.0, source)
        ]
        best_cost = {source: 0.0}
        parents: dict[int, int | None] = {source: None}
        expansions = 0
        found = False
        while frontier:
            _, _, _, cost, node = heapq.heappop(frontier)
            if cost != best_cost.get(node):
                continue
            if node == target:
                found = True
                break
            if expansions >= self.max_expansions:
                return self._failure(source, target, "expansion_limit", tuple(parents))
            expansions += 1
            iy, ix = self._index(node)
            for dy, dx in self.NEIGHBORS:
                jy, jx = iy + dy, ix + dx
                if not (0 <= jy < ny and 0 <= jx < nx):
                    continue
                if not self.maps.passable[jy, jx]:
                    continue
                nxt = self._flat(jy, jx)
                step = float(
                    math.hypot(
                        (jx - ix) * PROTOCOL.map_resolution_m,
                        (jy - iy) * PROTOCOL.map_resolution_m,
                    )
                )
                next_cost = cost + step
                if next_cost >= best_cost.get(nxt, math.inf) - 1e-12:
                    continue
                best_cost[nxt] = next_cost
                parents[nxt] = node
                next_h = heuristic(nxt)
                heapq.heappush(
                    frontier,
                    (
                        next_cost + next_h,
                        -next_h,
                        next(tie_breaker),
                        next_cost,
                        nxt,
                    ),
                )
        if not found:
            return self._failure(source, target, "no_path", tuple(parents))

        indices = []
        cursor: int | None = target
        while cursor is not None:
            indices.append(cursor)
            cursor = parents[cursor]
        indices.reverse()
        node_indices = tuple(indices)
        dense = self._dense_path(node_indices, source_xy_m, target_xy_m)
        if not all(self.maps.query(point).passable for point in dense):
            return self._failure(
                source,
                target,
                "communication_constraint_on_dense_path",
                node_indices,
            )
        probabilities = np.asarray(
            [self._risk_probability(point) for point in dense], dtype=float
        )
        current = peak = 0.0
        for probability in probabilities:
            if probability >= PROTOCOL.outage_probability_threshold:
                current += float(probability) * PROTOCOL.delta_t_s
                peak = max(peak, current)
            else:
                current = 0.0
        rates = np.asarray([self._a2g_rate(point) for point in dense], dtype=float)
        rsrp = np.asarray(
            [self.maps.query(point).rsrp_dbm for point in dense], dtype=float
        )
        length = float(np.sum(np.linalg.norm(np.diff(dense, axis=0), axis=1)))
        return WuPath(
            source_node=int(source),
            target_node=int(target),
            status="success",
            node_indices=node_indices,
            points_m=dense,
            length_m=length,
            mean_rate_mb_s=float(np.mean(rates)),
            max_cop=float(np.max(probabilities)),
            peak_continuous_outage_s=float(peak),
            min_rsrp_dbm=float(np.min(rsrp)),
            expansions=expansions,
            cop_samples=probabilities,
            rsrp_samples_dbm=rsrp,
            rate_samples_mb_s=rates,
        )

    def _try_direct_path(
        self,
        source_xy_m: Sequence[float],
        target_xy_m: Sequence[float],
    ) -> WuPath | None:
        """Use the straight line when it already satisfies the active rule."""
        source = self._nearest_passable(source_xy_m)
        target = self._nearest_passable(target_xy_m)
        if source is None or target is None:
            return None
        start = np.asarray(source_xy_m, dtype=float).reshape(2)
        end = np.asarray(target_xy_m, dtype=float).reshape(2)
        spacing = PROTOCOL.speed_max_mps * PROTOCOL.delta_t_s
        count = max(1, int(math.ceil(np.linalg.norm(end - start) / spacing)))
        dense = np.linspace(start, end, count + 1)
        queries = [self.maps.query(point) for point in dense]
        probabilities = np.asarray(
            [
                query.cop if self.constraint_mode == "hard" else query.p3_cop
                for query in queries
            ],
            dtype=float,
        )
        rsrp = np.asarray([query.rsrp_dbm for query in queries], dtype=float)
        if np.any(rsrp < self.maps.settings.p_threshold_dbm):
            return None
        if self.constraint_mode == "hard" and not all(query.passable for query in queries):
            return None
        current = peak = 0.0
        for probability in probabilities:
            if probability >= PROTOCOL.outage_probability_threshold:
                current += float(probability) * PROTOCOL.delta_t_s
                peak = max(peak, current)
            else:
                current = 0.0
        if peak > PROTOCOL.outage_budget_s + 1e-9:
            return None
        rates = np.asarray([self._a2g_rate(point) for point in dense], dtype=float)
        length = float(np.sum(np.linalg.norm(np.diff(dense, axis=0), axis=1)))
        return WuPath(
            source_node=int(source),
            target_node=int(target),
            status="success",
            node_indices=(int(source), int(target)),
            points_m=dense,
            length_m=length,
            mean_rate_mb_s=float(np.mean(rates)),
            max_cop=float(np.max(probabilities)),
            peak_continuous_outage_s=float(peak),
            min_rsrp_dbm=float(np.min(rsrp)),
            expansions=0,
            cop_samples=probabilities,
            rsrp_samples_dbm=rsrp,
            rate_samples_mb_s=rates,
        )

    def _edge_risk(
        self,
        source_flat: int,
        target_flat: int,
        initial_current_s: float,
    ) -> tuple[float, float]:
        start = self._xy_by_flat[source_flat]
        end = self._xy_by_flat[target_flat]
        spacing = PROTOCOL.speed_max_mps * PROTOCOL.delta_t_s
        count = max(1, int(math.ceil(np.linalg.norm(end - start) / spacing)))
        points = np.linspace(start, end, count + 1)[1:]
        iy = np.rint(points[:, 1] / PROTOCOL.map_resolution_m).astype(int)
        ix = np.rint(points[:, 0] / PROTOCOL.map_resolution_m).astype(int)
        iy = np.clip(iy, 0, self.maps.shape[0] - 1)
        ix = np.clip(ix, 0, self.maps.shape[1] - 1)
        probabilities = self._cop_grid[iy, ix]
        current = float(initial_current_s)
        peak = current
        for probability in probabilities:
            if probability >= PROTOCOL.outage_probability_threshold:
                current += float(probability) * PROTOCOL.delta_t_s
                peak = max(peak, current)
            else:
                current = 0.0
        return float(current), float(peak)

    def _plan_budget_exact(
        self,
        source_xy_m: Sequence[float],
        target_xy_m: Sequence[float],
    ) -> WuPath:
        """A* with the P3 continuous-outage budget in the search state."""
        source = self._nearest_passable(source_xy_m)
        target = self._nearest_passable(target_xy_m)
        if source is None or target is None:
            return self._failure(source, target, "endpoint_not_passable", ())
        ny, nx = self.maps.shape
        target_xy = self._xy_by_flat[target]

        def heuristic(flat: int) -> float:
            return float(np.linalg.norm(self._xy_by_flat[flat] - target_xy))

        # The state contains both the active continuous-outage interval and
        # the historical maximum.  Both are required because the World resets
        # the active interval on recovery but never resets the budget peak.
        initial = (source, 0, 0)
        tie_breaker = itertools.count()
        initial_h = heuristic(source)
        frontier: list[
            tuple[float, float, int, float, tuple[int, int, int]]
        ] = [
            (
                initial_h,
                -initial_h,
                next(tie_breaker),
                0.0,
                initial,
            )
        ]
        best_cost = {initial: 0.0}
        parents: dict[
            tuple[int, int, int],
            tuple[int, int, int] | None,
        ] = {initial: None}
        expansions = 0
        found_state: tuple[int, int, int] | None = None
        budget_units = int(round(PROTOCOL.outage_budget_s * 100.0))
        while frontier:
            _, _, _, cost, state = heapq.heappop(frontier)
            if cost != best_cost.get(state):
                continue
            node, current_units, peak_units = state
            if node == target:
                found_state = state
                break
            if expansions >= self.max_expansions:
                return self._failure(source, target, "expansion_limit", tuple())
            expansions += 1
            iy, ix = self._index(node)
            for dy, dx in self.NEIGHBORS:
                jy, jx = iy + dy, ix + dx
                if not (0 <= jy < ny and 0 <= jx < nx):
                    continue
                if not self.maps.rsrp_passable[jy, jx]:
                    continue
                nxt = self._flat(jy, jx)
                next_current_s, next_peak_s = self._edge_risk(
                    node, nxt, current_units / 100.0
                )
                next_current_units = int(
                    math.ceil(next_current_s * 100.0 - 1e-12)
                )
                next_peak_units = max(
                    peak_units,
                    int(math.ceil(next_peak_s * 100.0 - 1e-12)),
                )
                if next_peak_units > budget_units:
                    continue
                next_state = (
                    nxt,
                    next_current_units,
                    next_peak_units,
                )
                step = float(
                    math.hypot(
                        (jx - ix) * PROTOCOL.map_resolution_m,
                        (jy - iy) * PROTOCOL.map_resolution_m,
                    )
                )
                next_cost = cost + step
                if next_cost >= best_cost.get(next_state, math.inf) - 1e-12:
                    continue
                best_cost[next_state] = next_cost
                parents[next_state] = state
                next_h = heuristic(nxt)
                heapq.heappush(
                    frontier,
                    (
                        next_cost + next_h,
                        -next_h,
                        next(tie_breaker),
                        next_cost,
                        next_state,
                    ),
                )
        if found_state is None:
            return self._failure(source, target, "no_path", ())
        node_indices = []
        cursor: tuple[int, int, int] | None = found_state
        while cursor is not None:
            node_indices.append(cursor[0])
            cursor = parents[cursor]
        node_indices.reverse()
        dense = self._dense_path(node_indices, source_xy_m, target_xy_m)
        probabilities = np.asarray(
            [self._risk_probability(point) for point in dense], dtype=float
        )
        rsrp = np.asarray(
            [self.maps.query(point).rsrp_dbm for point in dense], dtype=float
        )
        if np.any(rsrp < self.maps.settings.p_threshold_dbm):
            return self._failure(
                source,
                target,
                "rsrp_constraint_on_dense_path",
                tuple(node_indices),
            )
        current = peak = 0.0
        for probability in probabilities:
            if probability >= PROTOCOL.outage_probability_threshold:
                current += float(probability) * PROTOCOL.delta_t_s
                peak = max(peak, current)
            else:
                current = 0.0
        if peak > PROTOCOL.outage_budget_s + 1e-9:
            return self._failure(
                source,
                target,
                "continuous_outage_budget_on_dense_path",
                tuple(node_indices),
            )
        rates = np.asarray([self._a2g_rate(point) for point in dense], dtype=float)
        length = float(np.sum(np.linalg.norm(np.diff(dense, axis=0), axis=1)))
        return WuPath(
            source_node=int(source),
            target_node=int(target),
            status="success",
            node_indices=tuple(node_indices),
            points_m=dense,
            length_m=length,
            mean_rate_mb_s=float(np.mean(rates)),
            max_cop=float(np.max(probabilities)),
            peak_continuous_outage_s=float(peak),
            min_rsrp_dbm=float(np.min(rsrp)),
            expansions=expansions,
            cop_samples=probabilities,
            rsrp_samples_dbm=rsrp,
            rate_samples_mb_s=rates,
        )

    def _risk_penalty_plan(
        self,
        source: int,
        target: int,
        source_xy_m: Sequence[float],
        target_xy_m: Sequence[float],
        risk_weight: float,
    ) -> tuple[tuple[int, ...], int] | None:
        cache_key = (float(risk_weight), int(source))
        if cache_key not in self._dijkstra_cache:
            graph = self._risk_graph(float(risk_weight))
            self._dijkstra_cache[cache_key] = dijkstra(
                graph,
                directed=True,
                indices=int(source),
                return_predecessors=True,
            )
        distance, predecessors = self._dijkstra_cache[cache_key]
        if not np.isfinite(distance[int(target)]):
            return None
        expansions = int(np.count_nonzero(np.isfinite(distance)))
        nodes = []
        cursor: int | None = target
        while cursor is not None:
            nodes.append(cursor)
            previous = int(predecessors[cursor])
            cursor = None if previous < 0 else previous
        nodes.reverse()
        return tuple(nodes), expansions

    def _risk_graph(self, risk_weight: float):
        key = float(risk_weight)
        if key in self._risk_graph_cache:
            return self._risk_graph_cache[key]
        ny, nx = self.maps.shape
        ids = np.arange(ny * nx, dtype=np.int64).reshape(ny, nx)
        sources = []
        targets = []
        weights = []
        spacing = PROTOCOL.map_resolution_m
        samples_per_slot = PROTOCOL.speed_max_mps * PROTOCOL.delta_t_s
        for dy, dx in self.NEIGHBORS:
            y0, y1 = max(0, -dy), min(ny, ny - dy)
            x0, x1 = max(0, -dx), min(nx, nx - dx)
            src = ids[y0:y1, x0:x1].ravel()
            dst = ids[y0 + dy:y1 + dy, x0 + dx:x1 + dx].ravel()
            valid = (
                self.maps.rsrp_passable[y0:y1, x0:x1].ravel()
                & self.maps.rsrp_passable[
                    y0 + dy:y1 + dy, x0 + dx:x1 + dx
                ].ravel()
            )
            src, dst = src[valid], dst[valid]
            distance = spacing * math.hypot(dx, dy)
            slot_count = max(1, int(math.ceil(distance / samples_per_slot)))
            p_src = self._cop_grid[
                np.unravel_index(src, (ny, nx))
            ]
            p_dst = self._cop_grid[
                np.unravel_index(dst, (ny, nx))
            ]
            probability = 0.5 * (p_src + p_dst)
            risk = np.where(
                probability >= PROTOCOL.outage_probability_threshold,
                probability * PROTOCOL.delta_t_s * slot_count,
                0.0,
            )
            sources.append(src)
            targets.append(dst)
            weights.append(distance + key * risk)
        graph = coo_matrix(
            (
                np.concatenate(weights),
                (np.concatenate(sources), np.concatenate(targets)),
            ),
            shape=(ny * nx, ny * nx),
        ).tocsr()
        self._risk_graph_cache[key] = graph
        return graph

    def _plan_risk_penalty(
        self,
        source_xy_m: Sequence[float],
        target_xy_m: Sequence[float],
    ) -> WuPath:
        """Fast P3-adapted A*: risk-penalized search plus exact validation.

        The original hard COP gate fragments the P3 map.  This adapter keeps
        Wu's A* graph search but replaces that gate with the P3 continuous
        outage budget.  A sequence of increasing risk penalties is used; the
        selected path is accepted only after the exact P3 integral--including
        interruption resets and historical peak--is recomputed on every
        execution sample.
        """
        source = self._nearest_passable(source_xy_m)
        target = self._nearest_passable(target_xy_m)
        if source is None or target is None:
            return self._failure(source, target, "endpoint_not_passable", ())
        last_failure = "no_path"
        for risk_weight in (0.0, 10.0, 50.0, 100.0, 500.0, 1000.0, 5000.0):
            planned = self._risk_penalty_plan(
                source, target, source_xy_m, target_xy_m, risk_weight
            )
            if planned is None:
                last_failure = "no_path"
                continue
            node_indices, expansions = planned
            dense = self._dense_path(node_indices, source_xy_m, target_xy_m)
            probabilities = np.asarray(
                [self._risk_probability(point) for point in dense], dtype=float
            )
            rsrp = np.asarray(
                [self.maps.query(point).rsrp_dbm for point in dense], dtype=float
            )
            if np.any(rsrp < self.maps.settings.p_threshold_dbm):
                last_failure = "rsrp_constraint_on_dense_path"
                continue
            current = peak = 0.0
            for probability in probabilities:
                if probability >= PROTOCOL.outage_probability_threshold:
                    current += float(probability) * PROTOCOL.delta_t_s
                    peak = max(peak, current)
                else:
                    current = 0.0
            if peak > PROTOCOL.outage_budget_s + 1e-9:
                last_failure = "continuous_outage_budget_on_dense_path"
                continue
            rates = np.asarray(
                [self._a2g_rate(point) for point in dense], dtype=float
            )
            length = float(np.sum(np.linalg.norm(np.diff(dense, axis=0), axis=1)))
            return WuPath(
                source_node=int(source),
                target_node=int(target),
                status="success",
                node_indices=node_indices,
                points_m=dense,
                length_m=length,
                mean_rate_mb_s=float(np.mean(rates)),
                max_cop=float(np.max(probabilities)),
                peak_continuous_outage_s=float(peak),
                min_rsrp_dbm=float(np.min(rsrp)),
                expansions=expansions,
                cop_samples=probabilities,
                rsrp_samples_dbm=rsrp,
                rate_samples_mb_s=rates,
            )
        return self._failure(source, target, last_failure, ())

    def _failure(
        self,
        source: int | None,
        target: int | None,
        status: str,
        nodes: Iterable[int],
    ) -> WuPath:
        return WuPath(
            source_node=-1 if source is None else int(source),
            target_node=-1 if target is None else int(target),
            status=status,
            node_indices=tuple(int(node) for node in nodes),
            points_m=np.empty((0, 2), dtype=float),
            length_m=math.inf,
            mean_rate_mb_s=0.0,
            max_cop=math.inf,
            peak_continuous_outage_s=math.inf,
            min_rsrp_dbm=-math.inf,
            expansions=0,
            cop_samples=np.empty(0, dtype=float),
            rsrp_samples_dbm=np.empty(0, dtype=float),
            rate_samples_mb_s=np.empty(0, dtype=float),
        )

    def _dense_path(
        self,
        node_indices: Sequence[int],
        source_xy_m: Sequence[float],
        target_xy_m: Sequence[float],
    ) -> np.ndarray:
        waypoints = [np.asarray(source_xy_m, dtype=float).reshape(2)]
        waypoints.extend(self._xy_by_flat[node] for node in node_indices[1:])
        waypoints[-1] = np.asarray(target_xy_m, dtype=float).reshape(2)
        spacing = PROTOCOL.speed_max_mps * PROTOCOL.delta_t_s
        dense = [waypoints[0]]
        for start, end in zip(waypoints, waypoints[1:]):
            distance = float(np.linalg.norm(end - start))
            count = max(1, int(math.ceil(distance / spacing)))
            for fraction in np.linspace(0.0, 1.0, count + 1)[1:]:
                dense.append(start + fraction * (end - start))
        return np.asarray(dense, dtype=float)


class WuPathLibrary:
    """All-pairs A* path library over start, eight inspections, and end."""

    def __init__(
        self,
        maps: WuRadioMaps,
        nodes_m: Sequence[Sequence[float]],
        *,
        planner: WuAStarPlanner | None = None,
    ) -> None:
        self.maps = maps
        self.nodes_m = np.asarray(nodes_m, dtype=float)
        if self.nodes_m.ndim != 2 or self.nodes_m.shape[1] != 2:
            raise ValueError("nodes_m must be an Nx2 array")
        self.planner = planner or WuAStarPlanner(maps)
        self.paths: dict[tuple[int, int], WuPath] = {}

    @classmethod
    def final_protocol(
        cls,
        maps: WuRadioMaps,
        *,
        planner: WuAStarPlanner | None = None,
    ) -> "WuPathLibrary":
        nodes = np.vstack(
            (
                PROTOCOL.start_xy_m,
                PROTOCOL.inspection_xy_m,
                PROTOCOL.end_xy_m,
            )
        )
        return cls(maps, nodes, planner=planner)

    def build(self) -> "WuPathLibrary":
        count = len(self.nodes_m)
        for source, target in itertools.combinations(range(count), 2):
            path = self.planner.plan(
                self.nodes_m[source], self.nodes_m[target]
            )
            self.paths[(source, target)] = path
            self.paths[(target, source)] = WuPath(
                source_node=int(target),
                target_node=int(source),
                status=path.status,
                node_indices=tuple(reversed(path.node_indices)),
                points_m=path.points_m[::-1].copy(),
                length_m=path.length_m,
                mean_rate_mb_s=path.mean_rate_mb_s,
                max_cop=path.max_cop,
                peak_continuous_outage_s=path.peak_continuous_outage_s,
                min_rsrp_dbm=path.min_rsrp_dbm,
                expansions=path.expansions,
                cop_samples=path.cop_samples[::-1].copy(),
                rsrp_samples_dbm=path.rsrp_samples_dbm[::-1].copy(),
                rate_samples_mb_s=path.rate_samples_mb_s[::-1].copy(),
            )
        return self

    def path(self, source: int, target: int) -> WuPath:
        key = (int(source), int(target))
        if key not in self.paths:
            self.paths[key] = self.planner.plan(
                self.nodes_m[key[0]], self.nodes_m[key[1]]
            )
        return self.paths[key]

    def route_paths(self, order: Sequence[int]) -> list[WuPath]:
        route = (0, *[int(node) + 1 for node in order], len(self.nodes_m) - 1)
        return [
            self.path(source, target)
            for source, target in zip(route, route[1:])
        ]

    def summary(self) -> dict[str, object]:
        failed = [
            {"source": source, "target": target, "status": path.status}
            for (source, target), path in self.paths.items()
            if not path.success
        ]
        return {
            "nodes_m": self.nodes_m.tolist(),
            "path_count": len(self.paths),
            "failed_count": len(failed),
            "failures": failed,
            "map": self.maps.summary(),
        }


__all__ = [
    "WU_P3_ADAPTED_RSRP_THRESHOLD_DBM",
    "WuAStarPlanner",
    "WuMapQuery",
    "WuMapSettings",
    "WuPath",
    "WuPathLibrary",
    "WuRadioMaps",
]
