"""Frozen configurations for the local-RM lookahead ablation and J/L sweeps."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import final_launch_profiles as launch_profiles_v14
from final_launch_profiles_v15 import DRM_HO_V15_PROFILE
from simulation_protocol_v15 import PROTOCOL_V15
from simulation_protocol_v15_config import (
    PAYLOAD_HIGH_MB,
    PAYLOAD_LOW_MB,
    PAYLOAD_MEDIUM_MB,
)


SCHEMA_VERSION = "lookahead-ablation-profiles-v2"
DATA_LEVEL = "medium"
DATA_LEVELS = ("low", "medium", "high")
EVAL_INTERVAL = 25
FORMAL_EPISODES = int(PROTOCOL_V15.training_episodes)
SENSITIVITY_EPISODES = 100
DEFAULT_EPISODES = FORMAL_EPISODES
SEED = int(PROTOCOL_V15.training_seed)

# Frozen from the v15 PRIGA runs on each data-level payload vector.
FROZEN_PRIGA_ORDERS = {
    "low": (1, 8, 6, 5, 3, 2, 7, 4),
    "medium": (1, 8, 6, 5, 4, 7, 2, 3),
    "high": (1, 8, 6, 5, 4, 7, 2, 3),
}
FROZEN_PRIGA_MEDIUM_ORDER = FROZEN_PRIGA_ORDERS["medium"]
EXPECTED_PAYLOAD_LOW_MB = tuple(float(value) for value in PAYLOAD_LOW_MB)
EXPECTED_PAYLOAD_MEDIUM_MB = tuple(float(value) for value in PAYLOAD_MEDIUM_MB)
EXPECTED_PAYLOAD_HIGH_MB = tuple(float(value) for value in PAYLOAD_HIGH_MB)
EXPECTED_PAYLOADS_MB = {
    "low": EXPECTED_PAYLOAD_LOW_MB,
    "medium": EXPECTED_PAYLOAD_MEDIUM_MB,
    "high": EXPECTED_PAYLOAD_HIGH_MB,
}


@dataclass(frozen=True)
class LookaheadAblationProfile:
    experiment_id: str
    slug: str
    label: str
    role: str
    lookahead_enabled: bool
    lookahead_directions: int | None
    lookahead_samples: int | None
    data_levels: tuple[str, ...] = (DATA_LEVEL,)
    training_episodes: int | None = SENSITIVITY_EPISODES
    training_required: bool = True
    reference_source: str | None = None
    base_profile: launch_profiles_v14.LaunchProfile = DRM_HO_V15_PROFILE

    @property
    def map_neighborhood_steps(self) -> int:
        """Legacy horizon field expected by the v15 launch profile."""
        return (
            int(self.lookahead_samples)
            if self.lookahead_enabled
            else int(self.base_profile.map_neighborhood_steps)
        )

    @property
    def max_samples(self) -> int | None:
        if not self.lookahead_enabled:
            return None
        return int(self.lookahead_directions) * int(self.lookahead_samples)

    @property
    def lookahead_distance_m(self) -> float | None:
        if not self.lookahead_enabled:
            return None
        return float(
            int(self.lookahead_samples)
            * PROTOCOL_V15.speed_max_mps
            * PROTOCOL_V15.delta_t_s
        )

    @property
    def angular_spacing_deg(self) -> float | None:
        if not self.lookahead_enabled:
            return None
        return 360.0 / int(self.lookahead_directions)

    def as_dict(self) -> dict:
        return {
            "experiment_id": self.experiment_id,
            "slug": self.slug,
            "label": self.label,
            "role": self.role,
            "lookahead_enabled": self.lookahead_enabled,
            "lookahead_directions": self.lookahead_directions,
            "lookahead_samples": self.lookahead_samples,
            "data_levels": list(self.data_levels),
            "training_episodes": self.training_episodes,
            "training_required": self.training_required,
            "reference_source": self.reference_source,
            "map_neighborhood_steps": self.map_neighborhood_steps,
            "lookahead_distance_m": self.lookahead_distance_m,
            "angular_spacing_deg": self.angular_spacing_deg,
            "max_samples": self.max_samples,
        }


LOOKAHEAD_PROFILES = (
    LookaheadAblationProfile(
        experiment_id="E1",
        slug="lookahead_off",
        label="w/o Lookahead",
        role="ablation reference",
        lookahead_enabled=False,
        lookahead_directions=None,
        lookahead_samples=None,
        data_levels=DATA_LEVELS,
        training_episodes=FORMAL_EPISODES,
    ),
    LookaheadAblationProfile(
        experiment_id="E2",
        slug="j4_l5",
        label="J=4, L=5",
        role="J sweep",
        lookahead_enabled=True,
        lookahead_directions=4,
        lookahead_samples=5,
    ),
    LookaheadAblationProfile(
        experiment_id="E3",
        slug="j8_l5_default",
        label="Default (J=8, L=5)",
        role="default and shared reference",
        lookahead_enabled=True,
        lookahead_directions=8,
        lookahead_samples=5,
        data_levels=DATA_LEVELS,
        training_episodes=None,
        training_required=False,
        reference_source=(
            "Official e2e v15 DRM-HO results; Medium is also the reused "
            "default reference for the J/L sensitivity plots"
        ),
    ),
    LookaheadAblationProfile(
        experiment_id="E4",
        slug="j16_l5",
        label="J=16, L=5",
        role="J sweep",
        lookahead_enabled=True,
        lookahead_directions=16,
        lookahead_samples=5,
    ),
    LookaheadAblationProfile(
        experiment_id="E5",
        slug="j32_l5",
        label="J=32, L=5",
        role="J sweep",
        lookahead_enabled=True,
        lookahead_directions=32,
        lookahead_samples=5,
    ),
    LookaheadAblationProfile(
        experiment_id="E6",
        slug="j8_l1",
        label="J=8, L=1",
        role="L sweep",
        lookahead_enabled=True,
        lookahead_directions=8,
        lookahead_samples=1,
    ),
    LookaheadAblationProfile(
        experiment_id="E7",
        slug="j8_l3",
        label="J=8, L=3",
        role="L sweep",
        lookahead_enabled=True,
        lookahead_directions=8,
        lookahead_samples=3,
    ),
    LookaheadAblationProfile(
        experiment_id="E8",
        slug="j8_l10",
        label="J=8, L=10",
        role="L sweep",
        lookahead_enabled=True,
        lookahead_directions=8,
        lookahead_samples=10,
    ),
    LookaheadAblationProfile(
        experiment_id="E9",
        slug="j8_l20",
        label="J=8, L=20",
        role="L sweep",
        lookahead_enabled=True,
        lookahead_directions=8,
        lookahead_samples=20,
    ),
)
LOOKAHEAD_PROFILES_BY_ID = {
    profile.experiment_id: profile
    for profile in LOOKAHEAD_PROFILES
}
TRAINING_PROFILES = tuple(
    profile
    for profile in LOOKAHEAD_PROFILES
    if profile.training_required
)
REFERENCE_PROFILES = tuple(
    profile
    for profile in LOOKAHEAD_PROFILES
    if not profile.training_required
)
TRAINING_EXPERIMENT_IDS = tuple(
    profile.experiment_id for profile in TRAINING_PROFILES
)


def get_lookahead_profile(experiment_id: str) -> LookaheadAblationProfile:
    try:
        return LOOKAHEAD_PROFILES_BY_ID[str(experiment_id).upper()]
    except KeyError as exc:
        raise ValueError(f"unknown lookahead experiment: {experiment_id!r}") from exc


def expected_run_config(profile: LookaheadAblationProfile) -> dict:
    """Return the launch-profile fields that must remain matched in a run."""
    matched = replace(
        profile.base_profile,
        map_neighborhood_steps=profile.map_neighborhood_steps,
    )
    return {
        **asdict(matched),
        "lookahead_enabled": profile.lookahead_enabled,
        "lookahead_directions": (
            profile.lookahead_directions
            if profile.lookahead_enabled
            else None
        ),
        "lookahead_samples": (
            profile.lookahead_samples
            if profile.lookahead_enabled
            else None
        ),
    }


def run_config_matches_profile(config: dict, profile: LookaheadAblationProfile) -> bool:
    expected_base = replace(
        profile.base_profile,
        map_neighborhood_steps=profile.map_neighborhood_steps,
    )
    base_config = {
        key: value
        for key, value in config.items()
        if key
        not in (
            "lookahead_enabled",
            "lookahead_directions",
            "lookahead_samples",
        )
    }
    if not launch_profiles_v14.run_config_matches_profile(
        base_config,
        expected_base,
    ):
        return False
    if "lookahead_enabled" not in config:
        return False
    if bool(config.get("lookahead_enabled")) != profile.lookahead_enabled:
        return False
    if profile.lookahead_enabled:
        return (
            config.get("lookahead_directions")
            == profile.lookahead_directions
            and config.get("lookahead_samples") == profile.lookahead_samples
        )
    return (
        config.get("lookahead_directions") is None
        and config.get("lookahead_samples") is None
    )


def validate_lookahead_profiles() -> None:
    if len(LOOKAHEAD_PROFILES) != 9:
        raise ValueError("lookahead study must contain exactly nine profiles")
    ids = [profile.experiment_id for profile in LOOKAHEAD_PROFILES]
    if ids != [f"E{index}" for index in range(1, 10)]:
        raise ValueError("lookahead experiment ids must be E1 through E9")
    for level in DATA_LEVELS:
        if (
            tuple(float(value) for value in PROTOCOL_V15.payloads(level))
            != EXPECTED_PAYLOADS_MB[level]
        ):
            raise ValueError(f"v15 {level} payload vector drifted")
        if sorted(FROZEN_PRIGA_ORDERS[level]) != list(range(1, 9)):
            raise ValueError(
                f"frozen PRIGA {level} order is not a permutation"
            )
    if (
        DRM_HO_V15_PROFILE.variant != "paper_lookahead"
        or DRM_HO_V15_PROFILE.state_dim != 12
        or DRM_HO_V15_PROFILE.map_neighborhood_steps != 5
    ):
        raise ValueError("v15 DRM-HO base profile drifted")
    enabled = [profile for profile in LOOKAHEAD_PROFILES if profile.lookahead_enabled]
    if len(enabled) != 8 or any(
        profile.lookahead_directions is None
        or profile.lookahead_samples is None
        for profile in enabled
    ):
        raise ValueError("eight lookahead-enabled profiles are required")
    e1 = get_lookahead_profile("E1")
    if (
        not e1.training_required
        or e1.data_levels != DATA_LEVELS
        or e1.training_episodes != FORMAL_EPISODES
        or e1.lookahead_enabled
    ):
        raise ValueError(
            "E1 must be the three-level Lookahead-Off ablation arm"
        )
    e3 = get_lookahead_profile("E3")
    if (
        e3.training_required
        or e3.data_levels != DATA_LEVELS
        or e3.training_episodes is not None
        or not e3.lookahead_enabled
        or e3.lookahead_directions != 8
        or e3.lookahead_samples != 5
    ):
        raise ValueError(
            "E3 must be the reused three-level default DRM-HO reference"
        )
    for profile in LOOKAHEAD_PROFILES:
        if profile.experiment_id in ("E1", "E3"):
            continue
        if (
            not profile.training_required
            or profile.data_levels != (DATA_LEVEL,)
            or profile.training_episodes != SENSITIVITY_EPISODES
        ):
            raise ValueError(
                f"{profile.experiment_id} must be a 100-episode "
                "Medium-only sweep arm"
            )
    training_instances = sum(
        len(profile.data_levels) for profile in TRAINING_PROFILES
    )
    if training_instances != 10:
        raise ValueError(
            "lookahead study must require exactly ten training instances"
        )


validate_lookahead_profiles()
