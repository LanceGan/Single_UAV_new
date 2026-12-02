"""Strict reader and interpolation layer for the dual radio maps.

Both maps use metre coordinates and ``[y, x, sector]`` array axes. Continuous
probability and linear-SNR fields are bilinearly interpolated; categorical
fields such as the selected sector and LoS state use the nearest grid cell.
Queries outside the map are clipped at the boundary and explicitly counted.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from journal.radio_map_v6 import Config, DEFAULT_CONFIG_PATH


@dataclass(frozen=True)
class G2AQuery:
    outage_probability: float
    coverage_probability: float
    selected_sector: int
    x_m: float
    y_m: float
    boundary_clipped: bool


@dataclass(frozen=True)
class A2GQuery:
    mean_snr_linear: float
    mean_snr_db: float
    selected_sector: int
    sector_mean_snr_linear: np.ndarray
    sector_los: np.ndarray
    nominal_rate_mb_s: float
    x_m: float
    y_m: float
    boundary_clipped: bool


@dataclass(frozen=True)
class A2GInstantaneousSample:
    instantaneous_sector_snr_linear: np.ndarray
    selected_sector: int
    instantaneous_snr_linear: float
    instantaneous_snr_db: float
    instantaneous_rate_mb_s: float


def _json_metadata(value: Any, name: str) -> dict[str, Any]:
    try:
        metadata = json.loads(str(value))
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"{name} metadata_json is not valid JSON") from exc
    if not isinstance(metadata, dict):
        raise ValueError(f"{name} metadata_json must contain an object")
    return metadata


def _config_sha256(config: Mapping[str, Any]) -> str:
    payload = json.dumps(dict(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _require_finite(name: str, value: np.ndarray) -> None:
    if not np.isfinite(value).all():
        raise ValueError(f"{name} contains non-finite values")


class RadioMapBundle:
    """Validated, memory-resident G2A/A2G map pair."""

    G2A_REQUIRED = (
        "outage_probability",
        "coverage_probability",
        "selected_sector",
        "sector_outage_pilot",
        "sector_outage_evaluation",
        "ideal_instantaneous_best_outage",
        "expected_sinr_lower_bound_linear",
        "sector_sinr_lower_bound_linear",
        "sector_mean_received_power_w",
        "sector_los",
        "x_m",
        "y_m",
        "metadata_json",
    )
    A2G_REQUIRED = (
        "mean_snr_linear",
        "mean_snr_db",
        "selected_sector",
        "sector_mean_snr_linear",
        "sector_los",
        "x_m",
        "y_m",
        "metadata_json",
    )

    def __init__(
        self,
        *,
        g2a: Mapping[str, np.ndarray],
        a2g: Mapping[str, np.ndarray],
        g2a_metadata: dict[str, Any],
        a2g_metadata: dict[str, Any],
        config: Config,
    ) -> None:
        self.g2a = dict(g2a)
        self.a2g = dict(a2g)
        self.g2a_metadata = g2a_metadata
        self.a2g_metadata = a2g_metadata
        self.config = config
        self.x_m = self.g2a["x_m"].astype(float, copy=True)
        self.y_m = self.g2a["y_m"].astype(float, copy=True)
        self.grid_m = float(config.grid_m)
        self.boundary_policy = "clip_to_boundary_and_record"
        self.boundary_clipped_queries = 0
        self.last_clipped_query: dict[str, list[float]] | None = None
        self.sector_events = 0

    @classmethod
    def load(
        cls,
        g2a_path: str | Path,
        a2g_path: str | Path,
        *,
        expected_config_path: str | Path | None = DEFAULT_CONFIG_PATH,
        strict_config: bool = True,
    ) -> "RadioMapBundle":
        g2a_path, a2g_path = Path(g2a_path), Path(a2g_path)
        with np.load(g2a_path, allow_pickle=False) as archive:
            _check_keys(archive, cls.G2A_REQUIRED, "G2A")
            g2a = {key: archive[key] for key in archive.files}
        with np.load(a2g_path, allow_pickle=False) as archive:
            _check_keys(archive, cls.A2G_REQUIRED, "A2G")
            a2g = {key: archive[key] for key in archive.files}

        g2a_metadata = _json_metadata(g2a["metadata_json"], "G2A")
        a2g_metadata = _json_metadata(a2g["metadata_json"], "A2G")
        if g2a_metadata.get("kind") != "G2A":
            raise ValueError("G2A file metadata kind is not 'G2A'")
        if a2g_metadata.get("kind") != "A2G":
            raise ValueError("A2G file metadata kind is not 'A2G'")

        raw_config = g2a_metadata.get("config")
        if not isinstance(raw_config, dict):
            raise ValueError("G2A metadata is missing the config object")
        if raw_config != a2g_metadata.get("config"):
            raise ValueError("G2A and A2G configurations differ")
        config = Config(**raw_config)
        try:
            config.validate()
        except ValueError as exc:
            raise ValueError(f"invalid radio-map configuration: {exc}") from exc

        for name, metadata in (("G2A", g2a_metadata), ("A2G", a2g_metadata)):
            digest = metadata.get("config_sha256")
            if digest is not None and digest != _config_sha256(raw_config):
                raise ValueError(f"{name} config_sha256 does not match its config")
        if g2a_metadata.get("geometry_sha256") != a2g_metadata.get("geometry_sha256"):
            raise ValueError("G2A and A2G geometry hashes differ")

        if expected_config_path is not None:
            expected_path = Path(expected_config_path)
            expected = json.loads(expected_path.read_text(encoding="utf-8"))
            if strict_config and raw_config != expected:
                raise ValueError(
                    f"radio-map config differs from frozen config {expected_path}"
                )

        cls._validate_pair(g2a, a2g, config)
        return cls(
            g2a=g2a,
            a2g=a2g,
            g2a_metadata=g2a_metadata,
            a2g_metadata=a2g_metadata,
            config=config,
        )

    @staticmethod
    def _validate_pair(
        g2a: Mapping[str, np.ndarray],
        a2g: Mapping[str, np.ndarray],
        config: Config,
    ) -> None:
        x, y = g2a["x_m"], g2a["y_m"]
        if x.ndim != 1 or y.ndim != 1 or x.size < 2 or x.size != y.size:
            raise ValueError("x_m and y_m must be equal-length 1-D axes")
        if not np.array_equal(x, a2g["x_m"]) or not np.array_equal(y, a2g["y_m"]):
            raise ValueError("G2A and A2G coordinate axes differ")
        _require_finite("x_m", x)
        _require_finite("y_m", y)
        if not np.allclose(np.diff(x), config.grid_m) or not np.allclose(
            np.diff(y), config.grid_m
        ):
            raise ValueError("coordinate axes do not match config.grid_m")
        if not math.isclose(float(x[0]), 0.0) or not math.isclose(
            float(y[0]), 0.0
        ):
            raise ValueError("coordinate axes must start at zero")
        if not math.isclose(float(x[-1]), config.area_m) or not math.isclose(
            float(y[-1]), config.area_m
        ):
            raise ValueError("coordinate axes do not span config.area_m")

        shape = (len(y), len(x))
        for key in ("outage_probability", "coverage_probability"):
            field = g2a[key]
            if field.shape != shape:
                raise ValueError(f"G2A {key} has shape {field.shape}, expected {shape}")
            _require_finite(f"G2A {key}", field)
        p = g2a["outage_probability"]
        if np.any((p < 0.0) | (p > 1.0)):
            raise ValueError("G2A outage_probability is outside [0, 1]")
        if not np.allclose(g2a["coverage_probability"], 1.0 - p):
            raise ValueError("G2A coverage_probability is not 1 - outage_probability")
        sector_shape = (*shape, 12)
        for key in (
            "sector_outage_pilot",
            "sector_outage_evaluation",
            "sector_sinr_lower_bound_linear",
            "sector_mean_received_power_w",
        ):
            field = g2a[key]
            if field.shape != sector_shape:
                raise ValueError(f"G2A {key} has shape {field.shape}, expected {sector_shape}")
            _require_finite(f"G2A {key}", field)
        for key in ("sector_outage_pilot", "sector_outage_evaluation"):
            field = g2a[key]
            if np.any((field < 0.0) | (field > 1.0)):
                raise ValueError(f"G2A {key} is outside [0, 1]")
        if np.any(g2a["sector_sinr_lower_bound_linear"] < 0.0):
            raise ValueError("G2A sector SINR lower bounds must be non-negative")
        if np.any(g2a["sector_mean_received_power_w"] < 0.0):
            raise ValueError("G2A received powers must be non-negative")
        for key in ("ideal_instantaneous_best_outage", "expected_sinr_lower_bound_linear"):
            field = g2a[key]
            if field.shape != shape:
                raise ValueError(f"G2A {key} has shape {field.shape}, expected {shape}")
            _require_finite(f"G2A {key}", field)
        if np.any((g2a["ideal_instantaneous_best_outage"] < 0.0) | (g2a["ideal_instantaneous_best_outage"] > 1.0)):
            raise ValueError("G2A ideal instantaneous outage is outside [0, 1]")
        g2a_los = g2a["sector_los"]
        if g2a_los.shape != sector_shape or g2a_los.dtype != np.bool_:
            raise ValueError("G2A sector_los must be boolean [y, x, sector]")

        for key in ("mean_snr_linear", "mean_snr_db"):
            field = a2g[key]
            if field.shape != shape:
                raise ValueError(f"A2G {key} has shape {field.shape}, expected {shape}")
            _require_finite(f"A2G {key}", field)
        sectors = a2g["sector_mean_snr_linear"]
        if sectors.ndim != 3 or sectors.shape[:2] != shape:
            raise ValueError("A2G sector_mean_snr_linear must have shape [y, x, sector]")
        if sectors.shape[2] != 12:
            raise ValueError("A2G map must contain exactly 12 sectors")
        if np.any(sectors < 0.0) or np.any(a2g["mean_snr_linear"] < 0.0):
            raise ValueError("A2G linear SNR fields must be non-negative")
        _require_finite("A2G sector_mean_snr_linear", sectors)
        if not np.allclose(
            a2g["mean_snr_linear"],
            np.max(sectors, axis=2),
        ):
            raise ValueError("A2G mean_snr_linear is not the best-sector mean")
        los = a2g["sector_los"]
        if los.shape != sectors.shape or los.dtype != np.bool_:
            raise ValueError("A2G sector_los must be boolean [y, x, sector]")

        for name, selected, n_sectors in (
            ("G2A", g2a["selected_sector"], None),
            ("A2G", a2g["selected_sector"], 12),
        ):
            if selected.shape != shape:
                raise ValueError(f"{name} selected_sector must have shape [y, x]")
            if selected.dtype.kind not in "iu":
                raise ValueError(f"{name} selected_sector must be an integer array")
            if np.any(selected < 0) or np.any(
                selected > ((n_sectors - 1) if n_sectors is not None else 11)
            ):
                raise ValueError(f"{name} selected_sector is out of range")
        if not np.array_equal(
            a2g["selected_sector"],
            np.argmax(a2g["sector_mean_snr_linear"], axis=2),
        ):
            raise ValueError("A2G selected_sector does not select the best mean SNR sector")
        expected_mean_db = np.where(
            a2g["mean_snr_linear"] > 0.0,
            10.0 * np.log10(a2g["mean_snr_linear"]),
            -np.inf,
        )
        if not np.allclose(a2g["mean_snr_db"], expected_mean_db):
            raise ValueError("A2G mean_snr_db is inconsistent with mean_snr_linear")
        y_idx, x_idx = np.indices(shape)
        if not np.allclose(
            p,
            g2a["sector_outage_evaluation"][y_idx, x_idx, g2a["selected_sector"]],
        ):
            raise ValueError("G2A outage_probability does not match the selected sector evaluation")

    def _point(self, xy: np.ndarray) -> tuple[float, float, bool]:
        point = np.asarray(xy, dtype=float)
        if point.shape == (3,):
            point = point[:2]
        if point.shape != (2,):
            raise ValueError("map query must be [x_m, y_m] or [x_m, y_m, z_m]")
        if not np.isfinite(point).all():
            raise ValueError("map query coordinates must be finite")
        requested_x = float(point[0])
        requested_y = float(point[1])
        clipped = (
            requested_x < float(self.x_m[0])
            or requested_x > float(self.x_m[-1])
            or requested_y < float(self.y_m[0])
            or requested_y > float(self.y_m[-1])
        )
        x = float(np.clip(requested_x, self.x_m[0], self.x_m[-1]))
        y = float(np.clip(requested_y, self.y_m[0], self.y_m[-1]))
        if clipped:
            self.boundary_clipped_queries += 1
            self.last_clipped_query = {
                "requested_m": [requested_x, requested_y],
                "applied_m": [x, y],
            }
        return x, y, clipped

    def _indices(self, x: float, y: float) -> tuple[int, int, int, int, float, float]:
        ux = (x - self.x_m[0]) / self.grid_m
        uy = (y - self.y_m[0]) / self.grid_m
        x0 = min(int(math.floor(ux)), len(self.x_m) - 2)
        y0 = min(int(math.floor(uy)), len(self.y_m) - 2)
        tx = float(np.clip(ux - x0, 0.0, 1.0))
        ty = float(np.clip(uy - y0, 0.0, 1.0))
        return y0, y0 + 1, x0, x0 + 1, tx, ty

    def _nearest(self, x: float, y: float) -> tuple[int, int]:
        ix = int(np.clip(np.rint((x - self.x_m[0]) / self.grid_m), 0, len(self.x_m) - 1))
        iy = int(np.clip(np.rint((y - self.y_m[0]) / self.grid_m), 0, len(self.y_m) - 1))
        return iy, ix

    def _bilinear(self, field: np.ndarray, x: float, y: float) -> np.ndarray:
        y0, y1, x0, x1, tx, ty = self._indices(x, y)
        lower = field[y0, x0] * (1.0 - tx) + field[y0, x1] * tx
        upper = field[y1, x0] * (1.0 - tx) + field[y1, x1] * tx
        return np.asarray(lower * (1.0 - ty) + upper * ty)

    def query_g2a(self, xy: np.ndarray) -> G2AQuery:
        x, y, clipped = self._point(xy)
        outage = float(np.clip(self._bilinear(self.g2a["outage_probability"], x, y), 0, 1))
        iy, ix = self._nearest(x, y)
        sector = int(self.g2a["selected_sector"][iy, ix])
        return G2AQuery(outage, 1.0 - outage, sector, x, y, clipped)

    def g2a_outage_probability(self, xy: np.ndarray) -> float:
        return self.query_g2a(xy).outage_probability

    def g2a_selected_sector(self, xy: np.ndarray) -> int:
        return self.query_g2a(xy).selected_sector

    def query_a2g(self, xy: np.ndarray) -> A2GQuery:
        x, y, clipped = self._point(xy)
        sector_snr = np.asarray(
            self._bilinear(self.a2g["sector_mean_snr_linear"], x, y), dtype=float
        )
        mean_snr = max(float(self._bilinear(self.a2g["mean_snr_linear"], x, y)), 0.0)
        mean_db = float(10.0 * np.log10(mean_snr)) if mean_snr > 0.0 else -math.inf
        iy, ix = self._nearest(x, y)
        selected = int(self.a2g["selected_sector"][iy, ix])
        los = np.array(self.a2g["sector_los"][iy, ix], dtype=bool, copy=True)
        rate = self._rate_mb_s(mean_snr)
        return A2GQuery(
            mean_snr,
            mean_db,
            selected,
            sector_snr,
            los,
            rate,
            x,
            y,
            clipped,
        )

    def a2g_mean_snr_db(self, xy: np.ndarray) -> float:
        return self.query_a2g(xy).mean_snr_db

    def a2g_mean_snr_linear(self, xy: np.ndarray) -> float:
        return self.query_a2g(xy).mean_snr_linear

    def a2g_nominal_rate_mb_s(self, xy: np.ndarray) -> float:
        return self.query_a2g(xy).nominal_rate_mb_s

    def a2g_selected_sector(self, xy: np.ndarray) -> int:
        return self.query_a2g(xy).selected_sector

    def sample_a2g_instantaneous(
        self,
        xy: np.ndarray,
        rng: np.random.Generator,
        *,
        association: str = "instantaneous_best",
    ) -> A2GInstantaneousSample:
        """Sample one slot-independent fading realization from map mean SNR.

        The returned sector mean SNRs are bilinearly interpolated. LoS is a
        categorical nearest-cell property. Association is instantaneous best
        by default, matching the frozen execution protocol.
        """

        query = self.query_a2g(xy)
        z = (
            rng.standard_normal(query.sector_mean_snr_linear.shape)
            + 1j * rng.standard_normal(query.sector_mean_snr_linear.shape)
        ) / math.sqrt(2.0)
        k = 10.0 ** (self.config.rician_k_db / 10.0)
        powered = np.where(
            query.sector_los,
            np.abs(math.sqrt(k / (k + 1.0)) + z / math.sqrt(k + 1.0)) ** 2,
            np.abs(z) ** 2,
        )
        instantaneous = query.sector_mean_snr_linear * powered
        if association == "instantaneous_best":
            sector = int(np.argmax(instantaneous))
        elif association == "map_selected":
            sector = query.selected_sector
        else:
            raise ValueError(
                "association must be 'instantaneous_best' or 'map_selected'"
            )
        snr = float(instantaneous[sector])
        self.sector_events += 1
        return A2GInstantaneousSample(
            instantaneous,
            sector,
            snr,
            float(10.0 * np.log10(snr)) if snr > 0.0 else -math.inf,
            self._rate_mb_s(snr),
        )

    def _rate_mb_s(self, snr_linear: float) -> float:
        return float(
            self.config.bandwidth_ul_hz
            * math.log2(1.0 + max(snr_linear, 0.0))
            / 8.0e6
        )

    def summary(self) -> dict[str, Any]:
        p = self.g2a["outage_probability"]
        s = self.a2g["mean_snr_db"]
        return {
            "version": self.g2a_metadata.get("version"),
            "grid_shape": list(p.shape),
            "grid_m": self.grid_m,
            "area_m": [float(self.x_m[0]), float(self.x_m[-1])],
            "geometry_sha256_source": self.g2a_metadata.get("geometry_sha256"),
            "outage_probability_range": [float(p.min()), float(p.max())],
            "outage_probability_median": float(np.median(p)),
            "a2g_mean_snr_db_range": [float(s.min()), float(s.max())],
            "a2g_mean_snr_db_median": float(np.median(s)),
            "sector_los_fraction": float(self.a2g["sector_los"].mean()),
            "boundary_policy": self.boundary_policy,
            "boundary_clipped_queries": self.boundary_clipped_queries,
            "last_clipped_query": self.last_clipped_query,
        }


def _check_keys(archive: np.lib.npyio.NpzFile, required: tuple[str, ...], kind: str) -> None:
    missing = [key for key in required if key not in archive.files]
    if missing:
        raise ValueError(f"{kind} map is missing required fields: {missing}")
