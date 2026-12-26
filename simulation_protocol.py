"""Frozen paper-parameter protocol for the final simulation rerun.

The historical implementation remains available on the archived branch.  Every
new training, evaluation, planning, and smoke-test entrypoint must load this
module explicitly so an old default can never silently enter a final result.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_MAP_DIR = ROOT / "results" / "radio_maps_v6_b2_dense"
PROTOCOL_VERSION = "paper-final-v12-b2-medium700-1000ep"


@dataclass(frozen=True)
class SimulationProtocol:
    version: str
    area_m: float
    map_size: int
    map_resolution_m: float
    uav_altitude_m: float
    gbs_height_m: float
    start_xy_m: tuple[float, float]
    end_xy_m: tuple[float, float]
    inspection_xy_m: tuple[tuple[float, float], ...]
    payload_low_mb: tuple[float, ...]
    payload_medium_mb: tuple[float, ...]
    payload_high_mb: tuple[float, ...]
    gbs_xyz_m: tuple[tuple[float, float, float], ...]
    delta_t_s: float
    horizon_steps: int
    mission_horizon_s: float
    speed_max_mps: float
    acceptance_radius_m: float
    arrival_mode: str
    outage_probability_threshold: float
    outage_budget_s: float
    bandwidth_mhz: float
    carrier_frequency_ghz: float
    g2a_sinr_threshold_db: float
    g2a_noise_dbm: float
    a2g_noise_dbm: float
    gbs_power_dbm: float
    uav_power_dbm: float
    downtilt_deg: float
    rician_k_db: float
    map_pilot_samples: int
    map_evaluation_samples: int
    building_seed: int
    training_seed: int
    training_episodes: int
    gamma: float
    priga_population: int
    priga_generations: int
    priga_parent_ratio: float
    priga_mutation_probability: float
    map_directory: str

    @property
    def world_length(self) -> float:
        return self.area_m / 100.0

    @property
    def world_speed_max(self) -> float:
        return self.speed_max_mps * self.delta_t_s / 100.0

    @property
    def start_world(self) -> list[float]:
        return [value / 100.0 for value in self.start_xy_m]

    @property
    def end_world(self) -> list[float]:
        return [value / 100.0 for value in self.end_xy_m]

    @property
    def gbs_world(self) -> np.ndarray:
        return np.asarray(self.gbs_xyz_m, dtype=float) / 100.0

    def payloads(self, level: str) -> np.ndarray:
        try:
            values = getattr(self, f"payload_{level.lower()}_mb")
        except AttributeError as error:
            raise ValueError(f"unknown load level: {level!r}") from error
        return np.asarray(values, dtype=float)

    def action_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return physical policy bounds ``[speed, heading]``."""
        return (
            np.asarray([0.0, -np.pi], dtype=np.float32),
            np.asarray([self.speed_max_mps, np.pi], dtype=np.float32),
        )

    def as_dict(self) -> dict[str, object]:
        return asdict(self)

    def validate(self) -> None:
        n = len(self.inspection_xy_m)
        if n != 8:
            raise ValueError(f"final protocol requires 8 inspection points, got {n}")
        for level, expected in (("low", 300.0), ("medium", 700.0), ("high", 1000.0)):
            payload = self.payloads(level)
            if len(payload) != n:
                raise ValueError(f"{level} payload has {len(payload)} entries, expected {n}")
            if not np.isclose(payload.sum(), expected):
                raise ValueError(
                    f"{level} payload total is {payload.sum():.6f} MB, expected {expected:.1f}"
                )
        if not np.isclose(self.horizon_steps * self.delta_t_s, self.mission_horizon_s):
            raise ValueError("time step, horizon steps, and mission horizon disagree")
        if not np.isclose(self.speed_max_mps * self.delta_t_s / 100.0, self.world_speed_max):
            raise ValueError("world speed conversion is inconsistent")
        if self.arrival_mode not in ("segment", "endpoint"):
            raise ValueError("arrival_mode must be 'segment' or 'endpoint'")
        if self.map_size != int(round(self.area_m / self.map_resolution_m)) + 1:
            raise ValueError("map grid and map resolution disagree")


def load_protocol(
    map_directory: str | Path | None = None,
    overrides: Mapping[str, object] | None = None,
) -> SimulationProtocol:
    """Build the immutable final protocol, rejecting accidental value changes."""
    values: dict[str, object] = {
        "version": PROTOCOL_VERSION,
        "area_m": 2000.0,
        "map_size": 401,
        "map_resolution_m": 5.0,
        "uav_altitude_m": 100.0,
        "gbs_height_m": 25.0,
        "start_xy_m": (262.0, 265.0),
        "end_xy_m": (1895.0, 1112.0),
        "inspection_xy_m": (
            (850.0, 435.0),
            (555.0, 1145.0),
            (955.0, 1795.0),
            (1550.0, 1690.0),
            (1230.0, 1320.0),
            (1370.0, 665.0),
            (100.0, 1900.0),
            (1900.0, 100.0),
        ),
        "payload_low_mb": (42.0, 57.0, 25.0, 34.0, 44.0, 23.0, 39.0, 36.0),
        "payload_medium_mb": (92.0, 97.0, 108.0, 94.0, 80.0, 71.0, 75.0, 83.0),
        "payload_high_mb": (102.0, 108.0, 147.0, 138.0, 132.0, 118.0, 127.0, 128.0),
        "gbs_xyz_m": (
            (477.0, 456.0, 25.0),
            (1489.0, 489.0, 25.0),
            (463.0, 1378.0, 25.0),
            (1348.0, 1489.0, 25.0),
        ),
        "delta_t_s": 0.1,
        "horizon_steps": 10000,
        "mission_horizon_s": 1000.0,
        "speed_max_mps": 20.0,
        "acceptance_radius_m": 10.0,
        "arrival_mode": "endpoint",
        "outage_probability_threshold": 0.5,
        "outage_budget_s": 5.0,
        "bandwidth_mhz": 2.0,
        "carrier_frequency_ghz": 2.0,
        "g2a_sinr_threshold_db": 0.0,
        "g2a_noise_dbm": -101.9897,
        "a2g_noise_dbm": -105.9897,
        "gbs_power_dbm": 46.0,
        "uav_power_dbm": 20.0,
        "downtilt_deg": 12.0,
        "rician_k_db": 15.0,
        "map_pilot_samples": 10000,
        "map_evaluation_samples": 10000,
        "building_seed": 1,
        "training_seed": 1,
        "training_episodes": 1000,
        "gamma": 0.999,
        "priga_population": 50,
        "priga_generations": 500,
        "priga_parent_ratio": 0.20,
        "priga_mutation_probability": 0.05,
        "map_directory": str(DEFAULT_MAP_DIR if map_directory is None else Path(map_directory).resolve()),
    }
    if overrides:
        unknown = set(overrides) - set(values)
        if unknown:
            raise ValueError(f"unknown protocol override keys: {sorted(unknown)}")
        values.update(overrides)
    protocol = SimulationProtocol(**values)
    protocol.validate()
    return protocol


PROTOCOL_V14 = load_protocol()
RUNTIME_PROTOCOL_VERSION = os.environ.get(
    "SIMULATION_PROTOCOL_VERSION",
    "v14",
).strip().lower()
if RUNTIME_PROTOCOL_VERSION == "v14":
    PROTOCOL = PROTOCOL_V14
elif RUNTIME_PROTOCOL_VERSION == "v15":
    from simulation_protocol_v15_config import OVERRIDES as _V15_OVERRIDES

    PROTOCOL = load_protocol(overrides=_V15_OVERRIDES)
elif RUNTIME_PROTOCOL_VERSION == "v16":
    from simulation_protocol_v16_config import OVERRIDES as _V16_OVERRIDES

    PROTOCOL = load_protocol(overrides=_V16_OVERRIDES)
elif RUNTIME_PROTOCOL_VERSION == "v17":
    from simulation_protocol_v17_config import OVERRIDES as _V17_OVERRIDES

    PROTOCOL = load_protocol(overrides=_V17_OVERRIDES)
else:
    raise RuntimeError(
        "SIMULATION_PROTOCOL_VERSION must be 'v14', 'v15', 'v16', or "
        "'v17', got "
        f"{RUNTIME_PROTOCOL_VERSION!r}"
    )


def runtime_protocol(map_directory: str | Path | None = None) -> SimulationProtocol:
    """Return the explicitly selected runtime protocol for a map directory."""
    if RUNTIME_PROTOCOL_VERSION == "v14":
        return load_protocol(map_directory=map_directory)
    if RUNTIME_PROTOCOL_VERSION == "v15":
        from simulation_protocol_v15_config import OVERRIDES as overrides
    elif RUNTIME_PROTOCOL_VERSION == "v16":
        from simulation_protocol_v16_config import OVERRIDES as overrides
    elif RUNTIME_PROTOCOL_VERSION == "v17":
        from simulation_protocol_v17_config import OVERRIDES as overrides
    else:
        raise RuntimeError(f"unsupported runtime protocol: {RUNTIME_PROTOCOL_VERSION}")
    return load_protocol(map_directory=map_directory, overrides=overrides)


INSPECTION_XY_M = np.asarray(PROTOCOL.inspection_xy_m, dtype=float)
PAYLOADS_MB = {
    level: PROTOCOL.payloads(level)
    for level in ("low", "medium", "high")
}
