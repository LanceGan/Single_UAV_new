"""Side-by-side v15 learning-profile candidate.

This module records the requested next-version changes while preserving the
v14 profiles in ``final_launch_profiles.py`` for existing results.
"""

from __future__ import annotations

from dataclasses import asdict, replace

import final_launch_profiles as v14


PROFILE_VERSION = (
    "e5-official-v15-priga2-hotspots-3000ep-seed42-paper-lookahead"
)

DRM_HO_V15_PROFILE = replace(
    v14.DRM_HO_PROFILE,
    name="drm_ho_v15_paper_lookahead",
    state_dim=12,
    variant="paper_lookahead",
    map_neighborhood_steps=5,
    heading_representation="target_bearing_residual",
    heading_residual_limit_deg=30.0,
    random_heading_residual_init=True,
    navigation_speed_floor_mps=5.0,
    a2g_potential_weight=5.0,
    a2g_upload_margin_weight=20.0,
    a2g_upload_safety_margin_s=2.0,
    a2g_upload_slowdown_speed_mps=0.0,
    upload_delay_weight=10.0,
    upload_rate_weight=5.0,
    upload_rate_reference_mb_s=10.0,
)

EEGA_TD3_V15_PROFILE = replace(
    v14.EEGA_TD3_REPAIR_PROFILE,
    name="eega_td3_v15",
)

CAPUD_PPO_V15_PROFILE = replace(
    v14.CAPUD_PPO_E5_PROFILE,
    name="capud_ppo_v15",
)

SA_D3QN_V15_PROFILE = replace(
    v14.SA_D3QN_REPAIR_PROFILE,
    name="sa_d3qn_v15",
)

CA_TD3_BLIND_V15_PROFILE = replace(
    v14.CA_TD3_E5_BLIND_PROFILE,
    name="ca_td3_e5_blind_v15",
)

PROFILES_V15 = {
    profile.name: profile
    for profile in (
        DRM_HO_V15_PROFILE,
        EEGA_TD3_V15_PROFILE,
        CAPUD_PPO_V15_PROFILE,
        SA_D3QN_V15_PROFILE,
        CA_TD3_BLIND_V15_PROFILE,
    )
}


def get_profile(name: str) -> v14.LaunchProfile:
    try:
        return PROFILES_V15[str(name)]
    except KeyError as exc:
        raise ValueError(f"unknown v15 launch profile: {name!r}") from exc


def profile_metadata(profile: v14.LaunchProfile | str) -> dict:
    if isinstance(profile, str):
        profile = get_profile(profile)
    return {
        "version": PROFILE_VERSION,
        **asdict(profile),
    }


def validate_v15_profiles() -> None:
    if DRM_HO_V15_PROFILE.state_dim != 12:
        raise ValueError("v15 DRM-HO paper lookahead requires 12D state")
    if DRM_HO_V15_PROFILE.variant != "paper_lookahead":
        raise ValueError("v15 DRM-HO must use paper_lookahead")
    if DRM_HO_V15_PROFILE.map_neighborhood_steps != 5:
        raise ValueError("v15 DRM-HO must use five lookahead samples")
    if not DRM_HO_V15_PROFILE.random_heading_residual_init:
        raise ValueError("v15 DRM-HO must use random residual-head init")
    if DRM_HO_V15_PROFILE.heading_representation != "target_bearing_residual":
        raise ValueError("v15 DRM-HO must keep relative target bearing")
    if DRM_HO_V15_PROFILE.heading_residual_limit_deg != 30.0:
        raise ValueError("v15 DRM-HO residual limit must be 30 degrees")
    if DRM_HO_V15_PROFILE.navigation_speed_floor_mps != 5.0:
        raise ValueError("v15 DRM-HO remote speed floor must be 5 m/s")
    if DRM_HO_V15_PROFILE.a2g_upload_slowdown_speed_mps != 0.0:
        raise ValueError("v15 DRM-HO upload-tightening slowdown must be off")
    if DRM_HO_V15_PROFILE.a2g_potential_weight != 5.0:
        raise ValueError("v15 DRM-HO A2G potential weight must be 5")
    if DRM_HO_V15_PROFILE.a2g_upload_margin_weight != 20.0:
        raise ValueError("v15 DRM-HO upload-margin weight must be 20")
    if DRM_HO_V15_PROFILE.upload_delay_weight != 10.0:
        raise ValueError("shared upload-delay weight must remain 10")
    if DRM_HO_V15_PROFILE.upload_rate_weight != 5.0:
        raise ValueError("v15 DRM-HO upload-rate weight must be 5")


validate_v15_profiles()
