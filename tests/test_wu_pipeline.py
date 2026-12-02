from types import SimpleNamespace

import numpy as np

from simulation_protocol import PROTOCOL
from wu_dual_radio import WuAStarPlanner


class _FakeFinal:
    def a2g_nominal_rate_mb_s(self, point):
        return 10.0


class _FakeMaps:
    def __init__(self, passable):
        self.shape = passable.shape
        self.x_m = np.arange(self.shape[1], dtype=float) * 5.0
        self.y_m = np.arange(self.shape[0], dtype=float) * 5.0
        self.passable = passable
        self.cop = np.where(passable, 0.0, 1.0)
        self.rsrp_dbm = np.where(passable, -60.0, -100.0)
        self.selected_sector = np.zeros_like(passable, dtype=int)
        self.rsrp_passable = np.ones_like(passable, dtype=bool)
        self.settings = SimpleNamespace(
            p_threshold_dbm=-100.0,
            cop_threshold=1.0,
        )
        self.p3_cop = self.cop
        self.final_maps = _FakeFinal()

    def _nearest(self, xy):
        point = np.asarray(xy, dtype=float)
        return (
            int(np.rint(point[1] / 5.0)),
            int(np.rint(point[0] / 5.0)),
        )

    def query(self, xy):
        iy, ix = self._nearest(xy)
        return SimpleNamespace(
            passable=bool(self.passable[iy, ix]),
            cop=float(self.cop[iy, ix]),
            p3_cop=float(self.p3_cop[iy, ix]),
            rsrp_dbm=float(self.rsrp_dbm[iy, ix]),
            sector=int(self.selected_sector[iy, ix]),
        )


def test_astar_returns_dense_world_compatible_path():
    passable = np.ones((9, 9), dtype=bool)
    maps = _FakeMaps(passable)
    path = WuAStarPlanner(maps).plan([0.0, 0.0], [40.0, 40.0])
    assert path.success
    assert path.length_m > 0.0
    assert len(path.points_m) >= 2
    steps = np.linalg.norm(np.diff(path.points_m, axis=0), axis=1)
    assert np.all(steps <= PROTOCOL.speed_max_mps * PROTOCOL.delta_t_s + 1e-9)


def test_astar_respects_hard_node_constraints():
    passable = np.ones((9, 9), dtype=bool)
    passable[:, 4] = False
    maps = _FakeMaps(passable)
    path = WuAStarPlanner(maps).plan([0.0, 20.0], [40.0, 20.0])
    assert not path.success
    assert path.status in {
        "no_path",
        "communication_constraint_on_dense_path",
        "endpoint_not_passable",
    }


def test_p3_budget_mode_can_cross_briefly_imperfect_nodes():
    passable = np.ones((9, 9), dtype=bool)
    passable[:, 4] = False
    maps = _FakeMaps(passable)
    path = WuAStarPlanner(maps, constraint_mode="p3_budget").plan(
        [0.0, 20.0], [40.0, 20.0]
    )
    assert path.success
    assert path.peak_continuous_outage_s <= PROTOCOL.outage_budget_s + 1e-9
