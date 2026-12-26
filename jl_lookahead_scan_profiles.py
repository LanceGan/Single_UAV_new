"""Frozen profiles for the Medium-only DRM-HO J/L sensitivity scan."""

from __future__ import annotations

from dataclasses import dataclass

from simulation_protocol import load_protocol
from simulation_protocol_v16_config import OVERRIDES as V16_OVERRIDES


SCHEMA_VERSION = "jl-lookahead-scan-icc-v1"
DATA_LEVEL = "medium"
EVAL_INTERVAL = 25
SENSITIVITY_EPISODES = 100
SEED = 1
FROZEN_MEDIUM_ORDER = (1, 8, 6, 5, 4, 7, 2, 3)

J_VALUES = (4, 6, 8, 12, 16)
L_VALUES = tuple(range(1, 11))
DEFAULT_J = 8
DEFAULT_L = 5

PROTOCOL_ICC = load_protocol(overrides=V16_OVERRIDES)
EXPECTED_PAYLOAD_MEDIUM_MB = tuple(
    float(value) for value in PROTOCOL_ICC.payloads(DATA_LEVEL)
)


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


def _profile(j: int, l: int) -> JLScanProfile:
    is_default = (j, l) == (DEFAULT_J, DEFAULT_L)
    if is_default:
        sweep = "default"
        role = "shared formal E2E reference"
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
        training_required=not is_default,
        training_episodes=None if is_default else SENSITIVITY_EPISODES,
        label=f"J={j}, L={l}",
        role=role,
    )


_J_SWEEP = tuple(_profile(j, DEFAULT_L) for j in J_VALUES)
_L_SWEEP = tuple(
    _profile(DEFAULT_J, l)
    for l in L_VALUES
    if l != DEFAULT_L
)

ALL_PROFILES = tuple(dict.fromkeys((*_J_SWEEP, *_L_SWEEP)))
PROFILES_BY_ID = {
    profile.profile_id: profile
    for profile in ALL_PROFILES
}
TRAINING_PROFILES = tuple(
    profile
    for profile in ALL_PROFILES
    if profile.training_required
)
REFERENCE_PROFILES = tuple(
    profile
    for profile in ALL_PROFILES
    if not profile.training_required
)
TRAINING_PROFILE_IDS = tuple(
    profile.profile_id for profile in TRAINING_PROFILES
)

# Frozen reference point for the sensitivity plots.  This is the official
# Medium DRM-HO Lookahead-On E2E result with J=8 and L=5; it is reused rather
# than retrained in this study.
DEFAULT_REFERENCE = {
    "profile_id": f"J{DEFAULT_J}_L{DEFAULT_L}",
    "data_level": DATA_LEVEL,
    "lookahead_directions": DEFAULT_J,
    "lookahead_samples": DEFAULT_L,
    "protocol_version": "paper-final-v13-relative-high-exploration-3000ep-seed1",
    "eval_best_episode": 1150,
    "objective_s": 911.4,
    "max_contiguous_outage_s": 4.172337203058755,
    "mean_upload_rate_mb_s": 2.7192921117942914,
    "mean_uplink_rate_all_samples_mb_s": 2.670645425207553,
    "source": "Official E2E Medium DRM-HO Lookahead-On formal result",
}


def get_profile(profile_id: str) -> JLScanProfile:
    try:
        return PROFILES_BY_ID[str(profile_id)]
    except KeyError as error:
        raise ValueError(f"unknown J/L scan profile: {profile_id!r}") from error


def validate_profiles() -> None:
    expected_j = {(j, DEFAULT_L) for j in J_VALUES}
    expected_l = {(DEFAULT_J, l) for l in L_VALUES}
    expected_coordinates = expected_j | expected_l
    observed_coordinates = {
        (profile.lookahead_directions, profile.lookahead_samples)
        for profile in ALL_PROFILES
    }
    if observed_coordinates != expected_coordinates:
        raise ValueError("J/L scan coordinate matrix drifted")
    if len(ALL_PROFILES) != 14 or len(TRAINING_PROFILES) != 13:
        raise ValueError("J/L scan must contain 14 points and 13 new runs")
    if default_profile().training_required:
        raise ValueError("J=8, L=5 must reuse the official E2E reference")
    if (
        PROTOCOL_ICC.delta_t_s != 0.5
        or PROTOCOL_ICC.horizon_steps != 2000
        or PROTOCOL_ICC.acceptance_radius_m != 20.0
        or PROTOCOL_ICC.arrival_mode != "segment"
    ):
        raise ValueError("ICC-style protocol drift")


def default_profile() -> JLScanProfile:
    return get_profile(f"J{DEFAULT_J}_L{DEFAULT_L}")


validate_profiles()
