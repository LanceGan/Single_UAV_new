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
