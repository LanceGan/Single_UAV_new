"""Fixed heterogeneous tasks built from the repository's legacy inputs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parents[1]
DATA_VECTORS_PATH = Path(__file__).with_name("data_vectors.json")
LEGACY_USERS_PATH = ROOT / "results" / "datas" / "Users_6.txt"
LEGACY_TRAIN_PATH = ROOT / "Train_SINR.py"


@dataclass(frozen=True)
class Scenario:
    start_xy: tuple[float, float]
    end_xy: tuple[float, float]
    inspection_xy: np.ndarray
    gbs_xyz: np.ndarray
    delta_t: float
    speed_max: float
    outage_max_s: float
    payload_mb: np.ndarray


def _assignment_values() -> dict[str, object]:
    # Keep the archived environment reproducible even though Train_SINR.py now
    # has a protocol switch.  Parsing source with ``ast.literal_eval`` stopped
    # working when V_max became conditional, so the frozen historical constants
    # are retained here explicitly.
    return {
        "ini_loc": (2.62, 2.65),
        "end_loc": (18.95, 11.12),
        "BS_loc": (
            (4.77, 4.56, 0.25),
            (14.89, 4.89, 0.25),
            (4.63, 13.78, 0.25),
            (13.48, 14.89, 0.25),
        ),
        "delta_t": 0.5,
        "V_max": 0.5,
    }


def _inspection_positions() -> np.ndarray:
    rows = [line.split() for line in LEGACY_USERS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    return np.asarray([[float(row[0]), float(row[1])] for row in rows], dtype=float)


def load_scenario(
    load_level: Literal["low", "medium", "high"],
    protocol_mode: Literal["legacy", "final"] = "legacy",
) -> Scenario:
    if protocol_mode == "final":
        return Scenario(
            start_xy=tuple(value / 100.0 for value in PROTOCOL.start_xy_m),
            end_xy=tuple(value / 100.0 for value in PROTOCOL.end_xy_m),
            inspection_xy=np.asarray(PROTOCOL.inspection_xy_m, dtype=float) / 100.0,
            gbs_xyz=np.asarray(PROTOCOL.gbs_xyz_m, dtype=float) / 100.0,
            delta_t=PROTOCOL.delta_t_s,
            speed_max=PROTOCOL.speed_max_mps,
            outage_max_s=PROTOCOL.outage_budget_s,
            payload_mb=PROTOCOL.payloads(load_level),
        )
    stored = json.loads(DATA_VECTORS_PATH.read_text(encoding="utf-8"))
    if load_level not in stored["vectors_mb"]:
        raise ValueError(f"unknown load level: {load_level}")
    values = _assignment_values()
    payload = np.asarray(stored["vectors_mb"][load_level], dtype=float)
    inspection = _inspection_positions()
    if len(payload) != len(inspection):
        raise ValueError("payload vector and inspection point count differ")
    return Scenario(
        start_xy=tuple(map(float, values["ini_loc"])),
        end_xy=tuple(map(float, values["end_loc"])),
        inspection_xy=inspection,
        gbs_xyz=np.asarray(values["BS_loc"], dtype=float),
        delta_t=float(values["delta_t"]),
        speed_max=float(values["V_max"]),
        outage_max_s=100.0,
        payload_mb=payload,
    )
