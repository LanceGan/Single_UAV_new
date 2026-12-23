"""Frozen configurations for the local-RM lookahead ablation and J/L sweeps."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import final_launch_profiles as launch_profiles_v14
from final_launch_profiles_v15 import DRM_HO_V15_PROFILE
from simulation_protocol_v15 import PROTOCOL_V15


SCHEMA_VERSION = "lookahead-ablation-profiles-v1"
DATA_LEVEL = "medium"
EVAL_INTERVAL = 25
DEFAULT_EPISODES = int(PROTOCOL_V15.training_episodes)
SEED = int(PROTOCOL_V15.training_seed)

# Frozen from the v15 PRIGA run on the representative Medium payload vector.
FROZEN_PRIGA_MEDIUM_ORDER = (1, 8, 6, 5, 4, 7, 2, 3)
EXPECTED_PAYLOAD_MEDIUM_MB = (
    73.0,
    60.0,
    136.0,
    125.0,
    55.0,
    104.0,
    63.0,
    84.0,
)


@dataclass(frozen=True)
class LookaheadAblationProfile:
    experiment_id: str
    slug: str
    label: str
    role: str
    lookahead_enabled: bool
    lookahead_directions: int | None
    lookahead_samples: int | None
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
    if tuple(PROTOCOL_V15.payloads(DATA_LEVEL)) != EXPECTED_PAYLOAD_MEDIUM_MB:
        raise ValueError("v15 Medium payload vector drifted")
    if sorted(FROZEN_PRIGA_MEDIUM_ORDER) != list(range(1, 9)):
        raise ValueError("frozen PRIGA Medium order is not a permutation")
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


validate_lookahead_profiles()
