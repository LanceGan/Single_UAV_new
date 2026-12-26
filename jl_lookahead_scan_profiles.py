"""Frozen profiles for the DRM-HO J/L sensitivity scan."""

from __future__ import annotations

from dataclasses import dataclass

from simulation_protocol import load_protocol
from simulation_protocol_v16_config import OVERRIDES as V16_OVERRIDES


SCHEMA_VERSION = "jl-lookahead-scan-icc-v1"
DATA_LEVEL = "medium"
DATA_LEVELS = ("low", "medium", "high")
EVAL_INTERVAL = 25
SENSITIVITY_EPISODES = 100
SEED = 1
FROZEN_LOW_ORDER = (1, 8, 6, 5, 3, 2, 7, 4)
FROZEN_MEDIUM_ORDER = (1, 8, 6, 5, 4, 7, 2, 3)
FROZEN_ORDERS_BY_LEVEL = {
    "low": FROZEN_LOW_ORDER,
    "medium": FROZEN_MEDIUM_ORDER,
    "high": (1, 8, 6, 5, 4, 7, 2, 3),
}

J_VALUES = (4, 6, 8, 12, 16)
L_VALUES = tuple(range(1, 11))
DEFAULT_J = 8
DEFAULT_L = 5

PROTOCOL_ICC = load_protocol(overrides=V16_OVERRIDES)
EXPECTED_PAYLOADS_BY_LEVEL = {
    level: tuple(float(value) for value in PROTOCOL_ICC.payloads(level))
    for level in DATA_LEVELS
}
EXPECTED_PAYLOAD_MEDIUM_MB = EXPECTED_PAYLOADS_BY_LEVEL["medium"]
EXPECTED_PAYLOAD_HIGH_MB = EXPECTED_PAYLOADS_BY_LEVEL["high"]


@dataclass(frozen=True)
class JLScanProfile:
    profile_id: str
    sweep: str
    lookahead_directions: int
    lookahead_samples: int
    training_required: bool
    training_episodes: int | None
    label: str
    role: str

    @property
    def max_samples(self) -> int:
        return self.lookahead_directions * self.lookahead_samples

    @property
    def lookahead_distance_m(self) -> float:
        return float(
            self.lookahead_samples
            * PROTOCOL_ICC.speed_max_mps
            * PROTOCOL_ICC.delta_t_s
        )

    @property
    def angular_spacing_deg(self) -> float:
        return 360.0 / float(self.lookahead_directions)

    def as_dict(self) -> dict:
        return {
            "profile_id": self.profile_id,
            "sweep": self.sweep,
            "label": self.label,
            "role": self.role,
            "lookahead_directions": self.lookahead_directions,
            "lookahead_samples": self.lookahead_samples,
            "map_neighborhood_steps": self.lookahead_samples,
            "max_samples": self.max_samples,
            "lookahead_distance_m": self.lookahead_distance_m,
            "angular_spacing_deg": self.angular_spacing_deg,
            "training_required": self.training_required,
            "training_episodes": self.training_episodes,
        }


def _profile(
    j: int,
    l: int,
    *,
    level: str,
) -> JLScanProfile:
    is_default = (j, l) == (DEFAULT_J, DEFAULT_L)
    default_is_external_reference = level in ("low", "medium") and is_default
    if is_default:
        sweep = "default"
        role = (
            "shared formal E2E reference"
            if default_is_external_reference
            else "equal-budget High scan default"
        )
    elif l == DEFAULT_L:
        sweep = "J"
        role = "J sweep"
    else:
        sweep = "L"
        role = "L sweep"
    return JLScanProfile(
        profile_id=f"J{j}_L{l}",
        sweep=sweep,
        lookahead_directions=j,
        lookahead_samples=l,
        training_required=not default_is_external_reference,
        training_episodes=(
            None
            if default_is_external_reference
            else SENSITIVITY_EPISODES
        ),
        label=f"J={j}, L={l}",
        role=role,
    )


def _profiles_for_level(level: str) -> tuple[JLScanProfile, ...]:
    if level not in DATA_LEVELS:
        raise ValueError(f"unknown data level: {level!r}")
    j_sweep = tuple(
        _profile(j, DEFAULT_L, level=level)
        for j in J_VALUES
    )
    l_sweep = tuple(
        _profile(DEFAULT_J, l, level=level)
        for l in L_VALUES
        if l != DEFAULT_L
    )
    return tuple(dict.fromkeys((*j_sweep, *l_sweep)))


PROFILES_BY_LEVEL = {
    level: _profiles_for_level(level)
    for level in DATA_LEVELS
}
PROFILES_BY_ID_BY_LEVEL = {
    level: {
        profile.profile_id: profile
        for profile in profiles
    }
    for level, profiles in PROFILES_BY_LEVEL.items()
}
TRAINING_PROFILES_BY_LEVEL = {
    level: tuple(
        profile
        for profile in profiles
        if profile.training_required
    )
    for level, profiles in PROFILES_BY_LEVEL.items()
}
REFERENCE_PROFILES_BY_LEVEL = {
    level: tuple(
        profile
        for profile in profiles
        if not profile.training_required
    )
    for level, profiles in PROFILES_BY_LEVEL.items()
}

ALL_PROFILES = PROFILES_BY_LEVEL[DATA_LEVEL]
TRAINING_PROFILES = TRAINING_PROFILES_BY_LEVEL[DATA_LEVEL]
REFERENCE_PROFILES = REFERENCE_PROFILES_BY_LEVEL[DATA_LEVEL]
TRAINING_PROFILE_IDS = tuple(
    profile.profile_id for profile in TRAINING_PROFILES
)

# Frozen reference points for the sensitivity plots.  Low and Medium reuse the
# official DRM-HO Lookahead-On E2E results with J=8 and L=5 rather than
# retraining these points in this study.
DEFAULT_LOW_REFERENCE = {
    "profile_id": f"J{DEFAULT_J}_L{DEFAULT_L}",
    "data_level": "low",
    "lookahead_directions": DEFAULT_J,
    "lookahead_samples": DEFAULT_L,
    "lookahead_mode": "Lookahead-On",
    "training_required": False,
    "training_episodes": None,
    "protocol_version": "paper-final-v13-relative-high-exploration-3000ep-seed1",
    "eval_best_episode": None,
    "objective_s": 650.9,
    "max_contiguous_outage_s": 2.447276010517117,
    "mean_upload_rate_mb_s": 2.7740722520180543,
    "mean_uplink_rate_all_samples_mb_s": 2.6857575037988464,
    "source": "Official E2E Low DRM-HO Lookahead-On formal result",
}
DEFAULT_REFERENCE = {
    "profile_id": f"J{DEFAULT_J}_L{DEFAULT_L}",
    "data_level": DATA_LEVEL,
    "lookahead_directions": DEFAULT_J,
    "lookahead_samples": DEFAULT_L,
    "lookahead_mode": "Lookahead-On",
    "training_required": False,
    "training_episodes": None,
    "protocol_version": "paper-final-v13-relative-high-exploration-3000ep-seed1",
    "eval_best_episode": 1150,
    "objective_s": 911.4,
    "max_contiguous_outage_s": 4.172337203058755,
    "mean_upload_rate_mb_s": 2.7192921117942914,
    "mean_uplink_rate_all_samples_mb_s": 2.670645425207553,
    "source": "Official E2E Medium DRM-HO Lookahead-On formal result",
}
DEFAULT_REFERENCE_BY_LEVEL = {
    "low": DEFAULT_LOW_REFERENCE,
    "medium": DEFAULT_REFERENCE,
    "high": {
        "profile_id": f"J{DEFAULT_J}_L{DEFAULT_L}",
        "data_level": "high",
        "lookahead_directions": DEFAULT_J,
        "lookahead_samples": DEFAULT_L,
        "lookahead_mode": "Lookahead-Off",
        "training_required": True,
        "training_episodes": SENSITIVITY_EPISODES,
        "note": (
            "Official E2E High DRM-HO uses Lookahead-Off and cannot serve "
            "as a J/L reference; the High scan trains J=8, L=5 under the "
            "same 100-episode ICC-style configuration."
        ),
    },
}


def get_profile(
    profile_id: str,
    *,
    level: str = DATA_LEVEL,
) -> JLScanProfile:
    try:
        return PROFILES_BY_ID_BY_LEVEL[level][str(profile_id)]
    except KeyError as error:
        raise ValueError(
            f"unknown J/L scan profile for {level!r}: {profile_id!r}"
        ) from error


def profiles_for_level(level: str) -> tuple[JLScanProfile, ...]:
    try:
        return PROFILES_BY_LEVEL[level]
    except KeyError as error:
        raise ValueError(f"unknown data level: {level!r}") from error


def training_profiles_for_level(level: str) -> tuple[JLScanProfile, ...]:
    profiles_for_level(level)
    return TRAINING_PROFILES_BY_LEVEL[level]


def reference_profiles_for_level(level: str) -> tuple[JLScanProfile, ...]:
    profiles_for_level(level)
    return REFERENCE_PROFILES_BY_LEVEL[level]


def validate_profiles() -> None:
    expected_j = {(j, DEFAULT_L) for j in J_VALUES}
    expected_l = {(DEFAULT_J, l) for l in L_VALUES}
    expected_coordinates = expected_j | expected_l
    for level in DATA_LEVELS:
        profiles = PROFILES_BY_LEVEL[level]
        observed_coordinates = {
            (profile.lookahead_directions, profile.lookahead_samples)
            for profile in profiles
        }
        if observed_coordinates != expected_coordinates:
            raise ValueError(f"{level} J/L scan coordinate matrix drifted")
        if len(profiles) != 14:
            raise ValueError(f"{level} J/L scan must contain 14 points")
    if len(TRAINING_PROFILES_BY_LEVEL["low"]) != 13:
        raise ValueError("Low scan must contain 13 new runs")
    if len(TRAINING_PROFILES_BY_LEVEL["medium"]) != 13:
        raise ValueError("Medium scan must contain 13 new runs")
    if len(TRAINING_PROFILES_BY_LEVEL["high"]) != 14:
        raise ValueError("High scan must train all 14 equal-budget points")
    if (
        default_profile("low").training_required
        or default_profile("medium").training_required
    ):
        raise ValueError(
            "Low/Medium J=8, L=5 must reuse the official E2E reference"
        )
    if not default_profile("high").training_required:
        raise ValueError("High J=8, L=5 must be trained inside the scan")
    if (
        PROTOCOL_ICC.delta_t_s != 0.5
        or PROTOCOL_ICC.horizon_steps != 2000
        or PROTOCOL_ICC.acceptance_radius_m != 20.0
        or PROTOCOL_ICC.arrival_mode != "segment"
    ):
        raise ValueError("ICC-style protocol drift")


def default_profile(level: str = DATA_LEVEL) -> JLScanProfile:
    return get_profile(
        f"J{DEFAULT_J}_L{DEFAULT_L}",
        level=level,
    )


validate_profiles()
