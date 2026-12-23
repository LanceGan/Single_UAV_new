"""Convenience facade over the validated V6 radio-map bundle."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from journal.radio_map_reader import RadioMapBundle


class FinalRadioMaps:
    """World-facing API for the frozen 5 m dual radio maps."""

    def __init__(self, map_directory: str | Path) -> None:
        map_directory = Path(map_directory)
        self.bundle = RadioMapBundle.load(
            map_directory / "RadioMap_G2A.npz",
            map_directory / "RadioMap_A2G.npz",
        )
        self.map_directory = map_directory
        self.shape = self.bundle.g2a["outage_probability"].shape
        self.x_m = self.bundle.x_m
        self.y_m = self.bundle.y_m
        self.g2a_outage_probability_grid = self.bundle.g2a["outage_probability"]
        self.g2a_coverage_probability_grid = self.bundle.g2a["coverage_probability"]
        self.selected_g2a_sector = self.bundle.g2a["selected_sector"]
        self.a2g_mean_snr_linear_grid = self.bundle.a2g["mean_snr_linear"]
        self.a2g_mean_snr_db_grid = self.bundle.a2g["mean_snr_db"]
        self.a2g_sector_mean_snr_linear = self.bundle.a2g["sector_mean_snr_linear"]
        self.a2g_sector_los = self.bundle.a2g["sector_los"]
        self.selected_a2g_sector = self.bundle.a2g["selected_sector"]

    @property
    def boundary_clip_count(self) -> int:
        return self.bundle.boundary_clipped_queries

    def g2a_probability(self, xy_m) -> float:
        return float(self.bundle.g2a_outage_probability(xy_m))

    def g2a_selected_sector_at(self, xy_m) -> int:
        point = np.asarray(xy_m, dtype=float).reshape(-1)[:2]
        x, y, _ = self.bundle._point(point)
        iy, ix = self.bundle._nearest(x, y)
        return int(self.bundle.g2a["selected_sector"][iy, ix])

    @property
    def g2a_bs_count(self) -> int:
        return int(
            np.asarray(self.bundle.g2a["bs_xyz_m"], dtype=float).shape[0]
        )

    @property
    def g2a_sectors_per_bs(self) -> int:
        sectors = int(
            np.asarray(
                self.bundle.g2a["sector_outage_evaluation"]
            ).shape[-1]
        )
        if sectors % self.g2a_bs_count:
            raise ValueError(
                "G2A sector count is not divisible by BS count"
            )
        return sectors // self.g2a_bs_count

    def g2a_boresight_sector_for_bs(
        self,
        xy_m,
        bs_index: int,
    ) -> int:
        """Map a selected BS site to its geometric serving sector."""
        sites = np.asarray(
            self.bundle.g2a["bs_xyz_m"],
            dtype=float,
        )
        boresights = np.asarray(
            self.bundle.g2a["sector_boresight_deg"],
            dtype=float,
        ).reshape(-1)
        bs_index = int(bs_index)
        if not 0 <= bs_index < self.g2a_bs_count:
            raise IndexError(
                f"BS index {bs_index} is outside the map"
            )
        if boresights.size != self.g2a_sectors_per_bs:
            raise ValueError(
                "G2A sector boresight table disagrees with map sectors"
            )
        point = np.asarray(xy_m, dtype=float).reshape(-1)[:2]
        delta = point - sites[bs_index, :2]
        if float(np.hypot(delta[0], delta[1])) <= 1e-9:
            sector_offset = int(np.argmin(np.abs(boresights)))
        else:
            bearing = math.degrees(
                math.atan2(float(delta[1]), float(delta[0]))
            )
            relative = (
                boresights - bearing + 180.0
            ) % 360.0 - 180.0
            sector_offset = int(np.argmin(np.abs(relative)))
        return bs_index * self.g2a_sectors_per_bs + sector_offset

    def g2a_sector_probability(self, xy_m, sector_index: int) -> float:
        point = np.asarray(xy_m, dtype=float).reshape(-1)[:2]
        x, y, _ = self.bundle._point(point)
        field = self.bundle.g2a["sector_outage_evaluation"]
        sector_index = int(sector_index)
        if not 0 <= sector_index < field.shape[-1]:
            raise IndexError(f"G2A sector index {sector_index} is outside the map")
        return float(
            np.clip(
                self.bundle._bilinear(field[..., sector_index], x, y),
                0.0,
                1.0,
            )
        )

    def g2a_sector_mean_sinr_linear(self, xy_m, sector_index: int) -> float:
        point = np.asarray(xy_m, dtype=float).reshape(-1)[:2]
        x, y, _ = self.bundle._point(point)
        field = self.bundle.g2a["sector_sinr_lower_bound_linear"]
        sector_index = int(sector_index)
        if not 0 <= sector_index < field.shape[-1]:
            raise IndexError(f"G2A sector index {sector_index} is outside the map")
        return max(
            float(self.bundle._bilinear(field[..., sector_index], x, y)),
            0.0,
        )

    def g2a_sector_mean_power_w(self, xy_m, sector_index: int) -> float:
        point = np.asarray(xy_m, dtype=float).reshape(-1)[:2]
        x, y, _ = self.bundle._point(point)
        field = self.bundle.g2a["sector_mean_received_power_w"]
        sector_index = int(sector_index)
        if not 0 <= sector_index < field.shape[-1]:
            raise IndexError(f"G2A sector index {sector_index} is outside the map")
        return max(
            float(self.bundle._bilinear(field[..., sector_index], x, y)),
            0.0,
        )

    def g2a_sector_los_at(self, xy_m, sector_index: int) -> bool:
        point = np.asarray(xy_m, dtype=float).reshape(-1)[:2]
        x, y, _ = self.bundle._point(point)
        iy, ix = self.bundle._nearest(x, y)
        field = self.bundle.g2a["sector_los"]
        sector_index = int(sector_index)
        if not 0 <= sector_index < field.shape[-1]:
            raise IndexError(f"G2A sector index {sector_index} is outside the map")
        return bool(field[iy, ix, sector_index])

    def g2a_expected_sinr_linear(self, xy_m) -> float:
        point = np.asarray(xy_m, dtype=float).reshape(-1)[:2]
        x, y, _ = self.bundle._point(point)
        return max(
            float(
                self.bundle._bilinear(
                    self.bundle.g2a["expected_sinr_lower_bound_linear"], x, y
                )
            ),
            0.0,
        )

    def g2a_sinr_db(self, xy_m) -> float:
        return float(
            10.0 * math.log10(max(self.g2a_expected_sinr_linear(xy_m), 1e-15))
        )

    def a2g_mean_snr_linear(self, xy_m) -> float:
        return float(self.bundle.a2g_mean_snr_linear(xy_m))

    def a2g_mean_snr_db(self, xy_m) -> float:
        return float(self.bundle.a2g_mean_snr_db(xy_m))

    def a2g_nominal_rate_mb_s(self, xy_m) -> float:
        return float(self.bundle.a2g_nominal_rate_mb_s(xy_m))

    def _points(self, xy_m) -> tuple[np.ndarray, np.ndarray]:
        points = np.asarray(xy_m, dtype=float)
        if points.ndim == 1:
            points = points.reshape(1, -1)
        if points.ndim != 2 or points.shape[1] < 2:
            raise ValueError("batch map query must have shape [N, 2]")
        points = points[:, :2]
        if not np.isfinite(points).all():
            raise ValueError("batch map query coordinates must be finite")
        x = np.clip(points[:, 0], self.x_m[0], self.x_m[-1])
        y = np.clip(points[:, 1], self.y_m[0], self.y_m[-1])
        return x, y

    def _bilinear_batch(
        self,
        field: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
    ) -> np.ndarray:
        xi = np.floor((x - self.x_m[0]) / self.bundle.grid_m).astype(int)
        yi = np.floor((y - self.y_m[0]) / self.bundle.grid_m).astype(int)
        x0 = np.clip(xi, 0, len(self.x_m) - 2)
        y0 = np.clip(yi, 0, len(self.y_m) - 2)
        x1 = x0 + 1
        y1 = y0 + 1
        tx = np.clip(
            (x - self.x_m[0]) / self.bundle.grid_m - x0,
            0.0,
            1.0,
        )
        ty = np.clip(
            (y - self.y_m[0]) / self.bundle.grid_m - y0,
            0.0,
            1.0,
        )
        extra_axes = (1,) * (field.ndim - 2)
        tx_view = tx.reshape(tx.shape + extra_axes)
        ty_view = ty.reshape(ty.shape + extra_axes)
        lower = (
            field[y0, x0] * (1.0 - tx_view)
            + field[y0, x1] * tx_view
        )
        upper = (
            field[y1, x0] * (1.0 - tx_view)
            + field[y1, x1] * tx_view
        )
        return lower * (1.0 - ty_view) + upper * ty_view

    def g2a_probability_batch(self, xy_m) -> np.ndarray:
        x, y = self._points(xy_m)
        return np.clip(
            self._bilinear_batch(
                self.bundle.g2a["outage_probability"],
                x,
                y,
            ),
            0.0,
            1.0,
        )

    def a2g_sector_mean_snr_batch(self, xy_m) -> np.ndarray:
        x, y = self._points(xy_m)
        return np.maximum(
            self._bilinear_batch(
                self.bundle.a2g["sector_mean_snr_linear"],
                x,
                y,
            ),
            0.0,
        )

    def a2g_nominal_rate_mb_s_batch(self, xy_m) -> np.ndarray:
        sector_snr = self.a2g_sector_mean_snr_batch(xy_m)
        best_snr = np.max(sector_snr, axis=1)
        return (
            float(self.bundle.config.bandwidth_ul_hz)
            * np.log2(1.0 + best_snr)
            / 8.0e6
        )

    def a2g_sector_vector(self, xy_m) -> np.ndarray:
        return self.bundle.query_a2g(xy_m).sector_mean_snr_linear

    def a2g_sector_los_at(self, xy_m) -> np.ndarray:
        return self.bundle.query_a2g(xy_m).sector_los

    def instantaneous_a2g_upload(
        self,
        xy_m,
        remaining_mb: float,
        delta_t_s: float,
        rng: np.random.Generator,
    ) -> dict[str, float | int]:
        sample = self.bundle.sample_a2g_instantaneous(xy_m, rng)
        uploaded = min(
            max(float(remaining_mb), 0.0),
            sample.instantaneous_rate_mb_s * float(delta_t_s),
        )
        return {
            "selected_sector": int(sample.selected_sector),
            "instantaneous_snr_linear": float(sample.instantaneous_snr_linear),
            "instantaneous_snr_db": float(sample.instantaneous_snr_db),
            "rate_mb_s": float(sample.instantaneous_rate_mb_s),
            "uploaded_mb": float(uploaded),
        }
