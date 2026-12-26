"""Deterministic, guide-free evaluation for trained continuous-control policies."""

import argparse
import contextlib
import hashlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from World import World
from journal.final_radio_maps import FinalRadioMaps
from evaluation_protocol import (
    DEFAULT_BANDWIDTH_MHZ,
    DEFAULT_EVAL_DELTA_T_S,
    DEFAULT_POLICY_INTERVAL_S,
    TRAINING_CONTROL_INTERVAL_S,
    action_repeat_count,
    equivalent_step_count,
)
from training_config import ALGORITHMS
from td3_actor import Actor, FinalActor, TargetBearingResidualActor
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
# Checkpoints trained on a different observation layout cannot be replayed in the current World.
STATE_SCHEMA = (
    "v4-max-contiguous: uav xy, target-minus-uav xy, pending payload, "
    "current contiguous outage usage, A2G SNR, G2A outage probability"
)
DUAL_LOOKAHEAD_STATE_SCHEMA = (
    "v6-compressed-dual-map-guidance: uav xy, target-minus-uav xy, pending payload, "
    "current contiguous outage usage, A2G SNR, G2A outage probability; "
    "AB adds best-A2G direction xy and quality, then safest-G2A "
    "direction xy and outage quality from a 10 m eight-direction ring"
)
PAPER_LOOKAHEAD_STATE_SCHEMA = (
    "v7-paper-dual-map-lookahead: uav xy, target-minus-uav xy, pending payload, "
    "current contiguous outage usage, A2G SNR, G2A outage probability; "
    "paper_lookahead adds safest-G2A direction xy and best-A2G direction "
    "xy selected over eight directions and five samples per direction"
)
PAPER_LOOKAHEAD_CONFIGURABLE_STATE_SCHEMA = (
    "v7-paper-dual-map-lookahead-configured: uav xy, target-minus-uav xy, "
    "pending payload, current contiguous outage usage, A2G SNR, G2A outage "
    "probability; paper_lookahead adds safest-G2A direction xy and best-A2G "
    "direction xy selected over the configured J directions and L samples "
    "per direction"
)
PAPER_LOOKAHEAD_DISABLED_STATE_SCHEMA = (
    "v7-paper-dual-map-lookahead-disabled: uav xy, target-minus-uav xy, "
    "pending payload, current contiguous outage usage, A2G SNR, G2A outage "
    "probability; the four trailing lookahead direction placeholders are "
    "always zero and no lookahead map queries are issued"
)
PAPER_LOOKAHEAD_A2G_BLIND_STATE_SCHEMA = (
    "v8-paper-dual-map-lookahead-a2g-blind: uav xy, target-minus-uav xy, "
    "pending payload, current contiguous outage usage, zero A2G SNR "
    "placeholder, G2A outage probability, safest-G2A lookahead direction xy, "
    "and zero A2G lookahead direction placeholders; G2A lookahead uses eight "
    "directions and five samples per direction; no A2G lookahead query is "
    "issued, while physical uplink simulation still uses the A2G channel"
)
A2G_BLIND_STATE_SCHEMA = ("v4-max-contiguous-blind: uav xy, target-minus-uav xy, pending payload, "
                          "current contiguous outage usage, "
                          "G2A outage probability (A2G SNR feature denied to sequence baselines)")
CAPUD_HYBRID_BS_A2G_BLIND_STATE_SCHEMA = (
    "v10-capud-hybrid-bs-a2g-blind: uav xy, target-minus-uav xy, "
    "pending payload, current contiguous outage usage, G2A outage "
    "probability, current G2A base-station one-hot (4 sites)"
)
REQUIRED_CONFIG_FIELDS = {
    "algorithm",
    "data_level",
    "episodes",
    "map_hashes",
    "net_width",
    "order",
    "outage_max_s",
    "payloads_mb",
    "state_dim",
    "qos_constraint",
    "uav_h",
    "variant",
}


def validate_final_run_config(config):
    """Reject final runs whose stored physics or training contract drifted."""
    nested = config.get("protocol")
    if not isinstance(nested, dict):
        raise ValueError("final run_config.json is missing the frozen protocol object")
    expected = json.loads(json.dumps(PROTOCOL.as_dict()))
    stored = json.loads(json.dumps(nested))
    expected.pop("map_directory", None)
    stored.pop("map_directory", None)
    if stored != expected:
        raise ValueError("run_config protocol object differs from the frozen final protocol")
    if config.get("protocol_version") != PROTOCOL.version:
        raise ValueError("final run protocol_version is stale")
    if int(config.get("total_steps", -1)) != PROTOCOL.horizon_steps:
        raise ValueError("final run total_steps differs from the frozen protocol")
    if not math.isclose(
        float(config.get("delta_t_s", -1.0)), PROTOCOL.delta_t_s
    ):
        raise ValueError("final run delta_t_s differs from the frozen protocol")
    if not math.isclose(
        float(config.get("dist_max", -1.0)), PROTOCOL.world_speed_max
    ):
        raise ValueError("final run dist_max differs from the frozen protocol")
    if not math.isclose(
        float(config.get("bandwidth_mhz", -1.0)), PROTOCOL.bandwidth_mhz
    ):
        raise ValueError("final run bandwidth differs from the frozen protocol")
    if not math.isclose(
        float(config.get("uav_h", -1.0)),
        PROTOCOL.uav_altitude_m / 100.0,
    ):
        raise ValueError("final run UAV height differs from the frozen protocol")
    if config.get("qos_enforcement") != "continue":
        raise ValueError("final run must use qos_enforcement='continue'")
    if not math.isclose(
        float(config.get("outage_probability_threshold", -1.0)),
        PROTOCOL.outage_probability_threshold,
    ):
        raise ValueError("final run outage probability threshold is stale")
    outage_budget = float(config.get("outage_max_s", 0.0))
    if outage_budget <= 0.0:
        raise ValueError("final run outage budget must be positive")
    if (
        not math.isclose(outage_budget, PROTOCOL.outage_budget_s)
        and not bool(config.get("allow_qos_budget_override", False))
    ):
        raise ValueError(
            "non-default final outage budget requires explicit override provenance"
        )
    if config.get("map_hashes") != _map_hashes("final"):
        raise ValueError("final run radio-map hashes do not match the frozen maps")


def paper_lookahead_state_schema(
    *,
    enabled=True,
    directions=World.NEIGHBOR_DIRECTIONS,
    samples=World.PAPER_LOOKAHEAD_SAMPLES,
):
    """Return the observation-schema label for a paper-lookahead run."""
    if not bool(enabled):
        return PAPER_LOOKAHEAD_DISABLED_STATE_SCHEMA
    if (
        int(directions) == World.NEIGHBOR_DIRECTIONS
        and int(samples) == World.PAPER_LOOKAHEAD_SAMPLES
    ):
        return PAPER_LOOKAHEAD_STATE_SCHEMA
    return PAPER_LOOKAHEAD_CONFIGURABLE_STATE_SCHEMA


@dataclass(frozen=True)
class RunContext:
    run_dir: Path
    config: dict
    algorithm: str
    state_dim: int
    net_width: int
    variant: str
    order: tuple
    payloads_mb: np.ndarray
    outage_max_s: float
    map_neighborhood_steps: int = 1
    lookahead_enabled: bool = False
    lookahead_directions: int | None = None
    lookahead_samples: int | None = None
    outage_probability_threshold: float = 0.5
    a2g_blind: bool = False
    total_steps: int = 1000
    qos_enforcement: str = "hard"
    length: float = 20.0
    width: float = 20.0
    delta_t: float = 0.5
    dist_max: float = 0.25
    source_delta_t: float = TRAINING_CONTROL_INTERVAL_S
    policy_interval_s: float = DEFAULT_POLICY_INTERVAL_S
    bandwidth_mhz: float = DEFAULT_BANDWIDTH_MHZ
    data_rate_in_mb: bool = True
    protocol_mode: str = "legacy"
    max_speed_mps: float = 0.25
    acceptance_radius_m: float = 5.0
    arrival_mode: str = "segment"
    heading_representation: str = "absolute"
    heading_residual_limit_rad: float = math.pi
    navigation_speed_floor_mps: float = 0.0
    navigation_goal_radius_m: float = 10.0
    boundary_heading_projection: bool = False
    boundary_guard_margin_m: float = 0.0
    progress_weight: float = 4.0
    progress_speed_weight: float = 0.0
    infeasible_penalty: float = World.INFEASIBLE_PENALTY
    a2g_upload_slowdown_enabled: bool = False
    a2g_upload_slowdown_speed_mps: float = 0.0
    a2g_upload_safety_margin_s: float = 2.0
    a2g_snr_min_db: float | None = None
    a2g_snr_max_db: float | None = None
    max_payload_mb: float | None = None
    g2a_bs_control: bool = False
    g2a_bs_count: int = 4
    protocol: object = PROTOCOL

    @property
    def action_repeat(self):
        return action_repeat_count(self.policy_interval_s, self.delta_t)

    def action_bounds(self):
        if self.protocol_mode == "final":
            return self.protocol.action_bounds()
        return (
            np.asarray([-np.pi, 0.0], dtype=np.float32),
            np.asarray([np.pi, self.max_speed_mps], dtype=np.float32),
        )


def method_display_name(algorithm):
    """Paper-facing method name: *_bc demonstration variants are reported as the base algorithm."""
    return str(algorithm).upper().removesuffix("_BC").replace("_", "-")


def _map_hashes(protocol_mode="legacy"):
    if protocol_mode == "final":
        data_dir = Path(PROTOCOL.map_directory)
        names = ("RadioMap_G2A.npz", "RadioMap_A2G.npz")
    else:
        data_dir = ROOT / "results" / "datas"
        names = ("Radio_datas.npz", "Radio_datas_A2G.npz")
    return {
        name: hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
        for name in names
    }


def load_run_context(
    run_dir,
    *,
    delta_t=None,
    total_steps=None,
    policy_interval_s=None,
    bandwidth_mhz=None,
):
    run_dir = Path(run_dir).resolve()
    config_path = run_dir / "run_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"run_config.json not found in {run_dir}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    protocol_mode = str(
        config.get("protocol_mode")
        or ("final" if config.get("protocol_version") == PROTOCOL.version else "legacy")
    )
    if protocol_mode not in ("legacy", "final"):
        raise ValueError(f"unsupported protocol_mode: {protocol_mode!r}")
    final = protocol_mode == "final"
    if final:
        validate_final_run_config(config)
    missing = sorted(REQUIRED_CONFIG_FIELDS - config.keys())
    if missing:
        raise ValueError(f"run_config.json missing required fields: {', '.join(missing)}")
    if config["algorithm"] not in ALGORITHMS:
        raise ValueError(f"unsupported algorithm: {config['algorithm']!r}")
    if config["variant"] not in World.VARIANTS:
        raise ValueError(f"unsupported variant: {config['variant']!r}")
    a2g_blind = bool(config.get("a2g_blind", False))
    g2a_bs_control = bool(
        config.get("g2a_bs_control", False)
    )
    g2a_bs_count = int(config.get("g2a_bs_count", 4))
    if g2a_bs_count != World.G2A_BS_STATE_DIM:
        raise ValueError(
            "run_config.json g2a_bs_count must equal "
            f"{World.G2A_BS_STATE_DIM}"
        )
    if g2a_bs_control and (
        not final or not a2g_blind
    ):
        raise ValueError(
            "CAPUD hybrid G2A BS control requires final A2G-blind runs"
        )
    source_total_steps = int(
        config.get("total_steps", PROTOCOL.horizon_steps if final else 1000)
    )
    if source_total_steps <= 0:
        raise ValueError("run_config.json total_steps must be positive")
    source_delta_t = float(
        config.get("delta_t_s", PROTOCOL.delta_t_s if final else TRAINING_CONTROL_INTERVAL_S)
    )
    target_delta_t = (
        source_delta_t if delta_t is None else float(delta_t)
    )
    if final and not math.isclose(target_delta_t, PROTOCOL.delta_t_s):
        raise ValueError("final evaluation delta_t_s must equal the frozen protocol")
    target_total_steps = (
        equivalent_step_count(
            source_total_steps,
            source_delta_t_s=source_delta_t,
            target_delta_t_s=target_delta_t,
        )
        if total_steps is None
        else int(total_steps)
    )
    if target_total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if final and policy_interval_s is None:
        # Default policy cadence follows the active frozen/formal protocol.
        # This is 0.1 s under V15 evaluation and 0.5 s under V17 half-step
        # training so internal deterministic evaluation remains executable.
        target_policy_interval = PROTOCOL.delta_t_s
    else:
        target_policy_interval = float(
            source_delta_t if policy_interval_s is None else policy_interval_s
        )
    action_repeat_count(target_policy_interval, target_delta_t)
    if final and not math.isclose(
        target_policy_interval, PROTOCOL.delta_t_s
    ):
        raise ValueError("final evaluation policy interval must equal delta_t_s")
    source_bandwidth_mhz = float(config.get("bandwidth_mhz", 1.0))
    target_bandwidth_mhz = (
        source_bandwidth_mhz if bandwidth_mhz is None else float(bandwidth_mhz)
    )
    if target_bandwidth_mhz <= 0.0:
        raise ValueError("bandwidth_mhz must be positive")
    source_dist_max = float(
        config.get("dist_max", PROTOCOL.world_speed_max if final else 0.25)
    )
    target_dist_max = source_dist_max * target_delta_t / source_delta_t
    qos_enforcement = str(config.get("qos_enforcement", "hard"))
    if qos_enforcement not in World.QOS_ENFORCEMENT_MODES:
        raise ValueError(
            f"run_config.json has unsupported qos_enforcement {qos_enforcement!r}; "
            f"expected one of {World.QOS_ENFORCEMENT_MODES}"
        )
    outage_probability_threshold = float(
        config.get("outage_probability_threshold", 0.5)
    )
    if not 0.0 < outage_probability_threshold <= 1.0:
        raise ValueError("outage_probability_threshold must be in (0, 1]")
    acceptance_radius_m = float(
        config.get(
            "acceptance_radius_m",
            PROTOCOL.acceptance_radius_m if final else 5.0,
        )
    )
    if acceptance_radius_m <= 0.0:
        raise ValueError("acceptance_radius_m must be positive")
    arrival_mode = str(config.get("arrival_mode", "segment"))
    if arrival_mode not in World.ARRIVAL_MODES:
        raise ValueError(
            f"run_config.json has unsupported arrival_mode {arrival_mode!r}; "
            f"expected one of {World.ARRIVAL_MODES}"
        )
    heading_representation = str(
        config.get("heading_representation", "absolute")
    )
    if heading_representation not in ("absolute", "target_bearing_residual"):
        raise ValueError(
            "run_config.json has unsupported heading_representation "
            f"{heading_representation!r}"
        )
    if heading_representation == "target_bearing_residual" and not final:
        raise ValueError(
            "target_bearing_residual heading is only supported in final protocol"
        )
    stored_residual_limit = config.get(
        "heading_residual_limit_deg",
        180.0,
    )
    heading_residual_limit_deg = float(
        180.0 if stored_residual_limit is None else stored_residual_limit
    )
    if not 0.0 < heading_residual_limit_deg <= 180.0:
        raise ValueError(
            "heading_residual_limit_deg must be in (0, 180]"
        )
    heading_residual_limit_rad = math.radians(
        heading_residual_limit_deg
    )
    navigation_speed_floor_mps = float(
        config.get("navigation_speed_floor_mps", 0.0)
    )
    if not 0.0 <= navigation_speed_floor_mps <= PROTOCOL.speed_max_mps:
        raise ValueError(
            "run_config.json navigation_speed_floor_mps is outside "
            "the legal speed range"
        )
    navigation_goal_radius_m = float(
        config.get("navigation_goal_radius_m", acceptance_radius_m)
    )
    if navigation_goal_radius_m <= 0.0:
        raise ValueError(
            "run_config.json navigation_goal_radius_m must be positive"
        )
    boundary_heading_projection = bool(
        config.get("boundary_heading_projection", False)
    )
    boundary_guard_margin_m = float(
        config.get("boundary_guard_margin_m", 0.0)
    )
    if boundary_guard_margin_m < 0.0:
        raise ValueError(
            "run_config.json boundary_guard_margin_m must be non-negative"
        )
    if boundary_heading_projection and not final:
        raise ValueError(
            "boundary_heading_projection requires the final protocol"
        )
    progress_weight = float(config.get("progress_weight", 4.0))
    progress_speed_weight = float(
        config.get("progress_speed_weight", 0.0)
    )
    if not 0.0 <= progress_speed_weight <= 1.0:
        raise ValueError(
            "run_config.json progress_speed_weight must be in [0, 1]"
        )
    infeasible_penalty = float(
        config.get("infeasible_penalty", World.INFEASIBLE_PENALTY)
    )
    if infeasible_penalty < 0.0 or not math.isfinite(infeasible_penalty):
        raise ValueError(
            "run_config.json infeasible_penalty must be non-negative"
        )
    a2g_upload_margin_weight = float(
        config.get("a2g_upload_margin_weight", 0.0)
    )
    a2g_upload_slowdown_speed_mps = float(
        config.get("a2g_upload_slowdown_speed_mps", 0.0)
    )
    a2g_upload_safety_margin_s = float(
        config.get("a2g_upload_safety_margin_s", 2.0)
    )
    if a2g_upload_margin_weight < 0.0:
        raise ValueError("run_config.json A2G upload margin weight is negative")
    if not 0.0 <= a2g_upload_slowdown_speed_mps <= PROTOCOL.speed_max_mps:
        raise ValueError("run_config.json A2G slowdown speed is illegal")
    if a2g_upload_safety_margin_s < 0.0:
        raise ValueError("run_config.json A2G upload safety margin is negative")
    a2g_upload_slowdown_enabled = bool(
        final
        and not a2g_blind
        and a2g_upload_margin_weight > 0.0
        and a2g_upload_slowdown_speed_mps > 0.0
    )
    a2g_snr_min_db = config.get("a2g_snr_min_db")
    a2g_snr_max_db = config.get("a2g_snr_max_db")
    if a2g_upload_slowdown_enabled and (
        a2g_snr_min_db is None or a2g_snr_max_db is None
    ):
        radio_maps = FinalRadioMaps(PROTOCOL.map_directory)
        a2g_snr_min_db = float(np.min(radio_maps.a2g_mean_snr_db_grid))
        a2g_snr_max_db = float(np.max(radio_maps.a2g_mean_snr_db_grid))
    if a2g_blind and config["variant"] == "AB":
        raise ValueError(
            "a2g_blind runs cannot use a map-lookahead variant"
        )
    map_neighborhood_steps = int(
        config.get("map_neighborhood_steps", 1)
    )
    if map_neighborhood_steps <= 0:
        raise ValueError("map_neighborhood_steps must be positive")
    if (
        final
        and config["variant"] == "AB"
        and map_neighborhood_steps != 5
    ):
        raise ValueError(
            "final map look-ahead must use exactly five samples"
        )
    lookahead_enabled = False
    lookahead_directions = None
    lookahead_samples = None
    if config["variant"] == "paper_lookahead":
        stored_enabled = config.get("lookahead_enabled")
        lookahead_enabled = (
            True if stored_enabled is None else bool(stored_enabled)
        )
        stored_directions = config.get("lookahead_directions")
        stored_samples = config.get("lookahead_samples")
        if stored_directions is not None:
            lookahead_directions = int(stored_directions)
            if lookahead_directions <= 0:
                raise ValueError("lookahead_directions must be positive")
        if stored_samples is not None:
            lookahead_samples = int(stored_samples)
            if lookahead_samples <= 0:
                raise ValueError("lookahead_samples must be positive")
        if not lookahead_enabled and (
            lookahead_directions is not None
            or lookahead_samples is not None
        ):
            raise ValueError(
                "disabled paper_lookahead runs must not store active "
                "lookahead_directions or lookahead_samples"
            )
        if lookahead_enabled:
            if lookahead_directions is None:
                lookahead_directions = World.NEIGHBOR_DIRECTIONS
            if lookahead_samples is None:
                lookahead_samples = map_neighborhood_steps
            map_neighborhood_steps = lookahead_samples
    elif (
        bool(config.get("lookahead_enabled", False))
        or config.get("lookahead_directions") is not None
        or config.get("lookahead_samples") is not None
    ):
        raise ValueError(
            "lookahead options require variant='paper_lookahead'"
        )
    expected_dim = (
        World.BASE_STATE_DIM
        - (
            1
            if a2g_blind and config["variant"] != "paper_lookahead"
            else 0
        )
        + (
            World.MAP_GUIDANCE_FEATURE_DIM
            if config["variant"] == "AB"
            else World.PAPER_LOOKAHEAD_FEATURE_DIM
            if config["variant"] == "paper_lookahead"
            else 0
        )
        + (
            World.G2A_BS_STATE_DIM
            if g2a_bs_control
            else 0
        )
    )
    if int(config["state_dim"]) != expected_dim:
        raise ValueError(f"variant {config['variant']} expects state_dim {expected_dim}, got {config['state_dim']}")
    expected_schema = (
        CAPUD_HYBRID_BS_A2G_BLIND_STATE_SCHEMA
        if g2a_bs_control
        else PAPER_LOOKAHEAD_A2G_BLIND_STATE_SCHEMA
        if a2g_blind and config["variant"] == "paper_lookahead"
        else A2G_BLIND_STATE_SCHEMA
        if a2g_blind
        else paper_lookahead_state_schema(
            enabled=lookahead_enabled,
            directions=(
                World.NEIGHBOR_DIRECTIONS
                if lookahead_directions is None
                else lookahead_directions
            ),
            samples=(
                map_neighborhood_steps
                if lookahead_samples is None
                else lookahead_samples
            ),
        )
        if config["variant"] == "paper_lookahead"
        else DUAL_LOOKAHEAD_STATE_SCHEMA
        if config["variant"] == "AB"
        else STATE_SCHEMA
    )
    if config.get("state_schema") != expected_schema:
        raise ValueError(f"run was trained with state schema {config.get('state_schema')!r}, current is {expected_schema!r}")
    if config["qos_constraint"] != "max_contiguous_outage":
        raise ValueError(
            f"run uses unsupported QoS constraint {config['qos_constraint']!r}; "
            "expected 'max_contiguous_outage'"
        )
    order = tuple(int(value) for value in config["order"])
    payloads = np.asarray(config["payloads_mb"], dtype=float)
    if len(order) != len(payloads) or sorted(order) != list(range(1, len(payloads) + 1)):
        raise ValueError("run_config.json has inconsistent order and payloads_mb")
    actual_hashes = _map_hashes(protocol_mode)
    if config["map_hashes"] != actual_hashes:
        raise ValueError("fixed radio maps do not match the maps recorded during training")
    return RunContext(
        run_dir=run_dir,
        config=config,
        algorithm=config["algorithm"],
        state_dim=int(config["state_dim"]),
        variant=config["variant"],
        map_neighborhood_steps=map_neighborhood_steps,
        lookahead_enabled=lookahead_enabled,
        lookahead_directions=lookahead_directions,
        lookahead_samples=lookahead_samples,
        net_width=int(config["net_width"]),
        order=order,
        payloads_mb=payloads,
        outage_max_s=float(config["outage_max_s"]),
        outage_probability_threshold=outage_probability_threshold,
        a2g_blind=a2g_blind,
        total_steps=target_total_steps,
        qos_enforcement=qos_enforcement,
        delta_t=target_delta_t,
        dist_max=target_dist_max,
        source_delta_t=source_delta_t,
        policy_interval_s=target_policy_interval,
        bandwidth_mhz=target_bandwidth_mhz,
        data_rate_in_mb=bandwidth_mhz is not None or "bandwidth_mhz" in config,
        protocol_mode=protocol_mode,
        max_speed_mps=(
            PROTOCOL.speed_max_mps if final else target_dist_max
        ),
        acceptance_radius_m=acceptance_radius_m,
        arrival_mode=arrival_mode,
        heading_representation=heading_representation,
        heading_residual_limit_rad=heading_residual_limit_rad,
        navigation_speed_floor_mps=navigation_speed_floor_mps,
        navigation_goal_radius_m=navigation_goal_radius_m,
        boundary_heading_projection=boundary_heading_projection,
        boundary_guard_margin_m=boundary_guard_margin_m,
        progress_weight=progress_weight,
        progress_speed_weight=progress_speed_weight,
        infeasible_penalty=infeasible_penalty,
        a2g_upload_slowdown_enabled=a2g_upload_slowdown_enabled,
        a2g_upload_slowdown_speed_mps=a2g_upload_slowdown_speed_mps,
        a2g_upload_safety_margin_s=a2g_upload_safety_margin_s,
        a2g_snr_min_db=(
            None if a2g_snr_min_db is None else float(a2g_snr_min_db)
        ),
        a2g_snr_max_db=(
            None if a2g_snr_max_db is None else float(a2g_snr_max_db)
        ),
        max_payload_mb=float(
            config.get("max_payload_mb", np.max(payloads))
        ),
        g2a_bs_count=g2a_bs_count,
        g2a_bs_control=g2a_bs_control,
    )


def checkpoint_paths(run_dir, algorithm, episodes):
    if algorithm not in ALGORITHMS:
        raise ValueError(f"unsupported algorithm: {algorithm!r}")
    model_dir = Path(run_dir) / "models"
    # Files are "<output name>_<agent save prefix>actor..."; *_bc runs save with the base agent's prefix.
    prefix = f"{algorithm}_{ALGORITHMS[algorithm]['base']}_actor"
    paths = {
        "final": model_dir / f"{prefix}{episodes}.pth",
        "training_best": model_dir / f"{prefix}best.pth",
    }
    if (model_dir / f"{prefix}eval_best.pth").is_file():
        paths["eval_best"] = model_dir / f"{prefix}eval_best.pth"
    return paths


def selection_key(report, w1=0.5, w2=0.5):
    """Rank checkpoints by mission progress, feasibility, and objective.

    Feasibility is a reported property rather than an eligibility gate, so a
    baseline with no feasible checkpoint still receives its best observed one.
    """
    objective = 2.0 * (w1 * report["task_time_s"] + w2 * report["transmission_delay_s"])
    points = int(report.get("visited_inspection_points", 0))
    uploaded = float(report.get("uploaded_mb", 0.0))
    qos_feasible = bool(report.get("qos_feasible", report["success"]))
    mission_complete = bool(
        report.get("mission_complete", report.get("success", False))
    )
    outage = report.get("outage_time_s")
    limit = report.get("outage_limit_s")
    if outage is not None and limit is not None:
        qos_excess = max(0.0, float(outage) - float(limit))
    elif qos_feasible:
        qos_excess = 0.0
    else:
        qos_excess = float("inf")
    return (
        0 if mission_complete else 1,
        -points,
        -uploaded,
        0 if qos_feasible else 1,
        qos_excess,
        objective,
    )


def load_actor(
    checkpoint,
    state_dim,
    net_width,
    algorithm="td3",
    max_distance=0.25,
    max_action_value=None,
    final_action_order=False,
    heading_representation="absolute",
    heading_residual_limit_rad=math.pi,
    navigation_speed_floor_mps=0.0,
    navigation_goal_radius_m=10.0,
    boundary_heading_projection=False,
    boundary_guard_margin_m=0.0,
    a2g_upload_slowdown_enabled=False,
    a2g_upload_slowdown_speed_mps=0.0,
    a2g_upload_safety_margin_s=2.0,
    a2g_snr_min_db=None,
    a2g_snr_max_db=None,
    bandwidth_mhz=None,
    max_payload_mb=None,
    sector_count=0,
):
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    second_bound = float(max_distance if max_action_value is None else max_action_value)
    max_action = torch.tensor(
        [second_bound, math.pi] if final_action_order else [math.pi, second_bound],
        dtype=torch.float32,
    )
    if algorithm == "sac":
        from SAC import SACDeploymentActor, SACActor

        policy = SACActor(
            state_dim,
            net_width,
            max_action,
            action_order="final" if final_action_order else "legacy",
        ).cpu()
        actor = SACDeploymentActor(policy).cpu()
        checkpoint_actor = policy
    else:
        if (
            final_action_order
            and heading_representation == "target_bearing_residual"
        ):
            actor = TargetBearingResidualActor(
                state_dim,
                net_width,
                max_action,
                heading_residual_limit_rad=heading_residual_limit_rad,
                navigation_speed_floor_mps=navigation_speed_floor_mps,
                navigation_goal_radius_m=navigation_goal_radius_m,
                boundary_heading_projection=boundary_heading_projection,
                boundary_guard_margin_m=boundary_guard_margin_m,
                a2g_upload_slowdown_enabled=a2g_upload_slowdown_enabled,
                a2g_upload_slowdown_speed_mps=a2g_upload_slowdown_speed_mps,
                a2g_upload_safety_margin_s=a2g_upload_safety_margin_s,
                a2g_snr_min_db=a2g_snr_min_db,
                a2g_snr_max_db=a2g_snr_max_db,
                bandwidth_mhz=bandwidth_mhz,
                max_payload_mb=max_payload_mb,
                sector_count=sector_count,
            ).cpu()
        else:
            actor_class = FinalActor if final_action_order else Actor
            if actor_class is FinalActor:
                actor = FinalActor(
                    state_dim,
                    2,
                    net_width,
                    max_action,
                    navigation_speed_floor_mps=navigation_speed_floor_mps,
                    navigation_goal_radius_m=navigation_goal_radius_m,
                ).cpu()
            else:
                actor = actor_class(
                    state_dim, 2, net_width, max_action
                ).cpu()
        checkpoint_actor = actor
    try:
        state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
        checkpoint_actor.load_state_dict(state_dict, strict=True)
    except (RuntimeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"checkpoint is incompatible with run_config.json: {checkpoint}") from error
    actor.eval()
    return actor


def classify_termination(
    *,
    terminal,
    step,
    max_steps,
    max_contiguous_outage_s,
    outage_max_s,
    visited_points,
    expected_points,
    uploaded_mb,
    expected_upload_mb,
):
    if max_contiguous_outage_s > outage_max_s:
        return False, "qos_violation"
    if step >= max_steps and not terminal:
        return False, "timeout"
    full_upload = uploaded_mb >= expected_upload_mb - 1e-7
    all_points = visited_points >= expected_points
    if terminal and full_upload and all_points:
        return True, "success"
    if not full_upload and all_points:
        return False, "incomplete_upload_at_target"
    if not all_points:
        return False, "premature_termination"
    return False, "invalid_terminal_state"


def _build_world(context):
    lookahead_kwargs = (
        {
            "lookahead_enabled": context.lookahead_enabled,
            "lookahead_directions": context.lookahead_directions,
            "lookahead_samples": context.lookahead_samples,
        }
        if context.variant == "paper_lookahead"
        else {}
    )
    if context.protocol_mode == "final":
        return World(
            length=PROTOCOL.world_length,
            width=PROTOCOL.world_length,
            uav_num=1,
            dist_max=PROTOCOL.world_speed_max,
            delta_t=PROTOCOL.delta_t_s,
            t=context.total_steps,
            uav_h=float(context.config["uav_h"]),
            data_size=300,
            data_sizes=context.payloads_mb,
            outage_max_s=context.outage_max_s,
            state_outage_max_s=float(context.config["outage_max_s"]),
            ini_loc=PROTOCOL.start_world,
            end_loc=PROTOCOL.end_world,
            users_name=str(ROOT / "results" / "datas" / "Users_8.txt"),
            BS_loc=PROTOCOL.gbs_world,
            traverse_sequence=list(context.order),
            variant=context.variant,
            map_neighborhood_steps=context.map_neighborhood_steps,
            **lookahead_kwargs,
            a2g_blind=context.a2g_blind,
            outage_probability_threshold=context.outage_probability_threshold,
            qos_enforcement=context.qos_enforcement,
            bandwidth_mhz=context.bandwidth_mhz,
            data_rate_in_mb=context.data_rate_in_mb,
            protocol_mode="final",
            g2a_bs_control=context.g2a_bs_control,
            acceptance_radius_override_m=context.acceptance_radius_m,
            arrival_mode=context.arrival_mode,
            progress_weight=context.progress_weight,
            progress_speed_weight=context.progress_speed_weight,
            infeasible_penalty=context.infeasible_penalty,
            allow_budget_override=not math.isclose(
                context.outage_max_s, PROTOCOL.outage_budget_s
            ),
        )
    return World(
        length=context.length,
        width=context.width,
        uav_num=1,
        dist_max=context.dist_max,
        delta_t=context.delta_t,
        t=context.total_steps,
        uav_h=float(context.config["uav_h"]),
        data_size=300,
        data_sizes=context.payloads_mb,
        outage_max_s=context.outage_max_s,
        state_outage_max_s=float(context.config["outage_max_s"]),
        ini_loc=[2.62, 2.65],
        end_loc=[18.95, 11.12],
        users_name=str(ROOT / "results" / "datas" / "Users_6.txt"),
        BS_loc=np.array(
            [[4.77, 4.56, 0.25], [14.89, 4.89, 0.25], [4.63, 13.78, 0.25], [13.48, 14.89, 0.25]]
        ),
        traverse_sequence=list(context.order),
        variant=context.variant,
        map_neighborhood_steps=context.map_neighborhood_steps,
        **lookahead_kwargs,
        a2g_blind=context.a2g_blind,
        outage_probability_threshold=context.outage_probability_threshold,
        qos_enforcement=context.qos_enforcement,
        bandwidth_mhz=context.bandwidth_mhz,
        data_rate_in_mb=context.data_rate_in_mb,
        progress_weight=context.progress_weight,
        progress_speed_weight=context.progress_speed_weight,
        infeasible_penalty=context.infeasible_penalty,
    )


def evaluate_checkpoint(context, checkpoint):
    actor = load_actor(
        checkpoint,
        context.state_dim,
        context.net_width,
        algorithm=context.algorithm,
        max_distance=context.dist_max,
        max_action_value=(
            context.max_speed_mps
            if context.protocol_mode == "final"
            else context.dist_max
        ),
        final_action_order=context.protocol_mode == "final",
        heading_representation=context.heading_representation,
        heading_residual_limit_rad=context.heading_residual_limit_rad,
        navigation_speed_floor_mps=context.navigation_speed_floor_mps,
        navigation_goal_radius_m=context.navigation_goal_radius_m,
        boundary_heading_projection=context.boundary_heading_projection,
        boundary_guard_margin_m=context.boundary_guard_margin_m,
        a2g_upload_slowdown_enabled=context.a2g_upload_slowdown_enabled,
        a2g_upload_slowdown_speed_mps=context.a2g_upload_slowdown_speed_mps,
        a2g_upload_safety_margin_s=context.a2g_upload_safety_margin_s,
        a2g_snr_min_db=context.a2g_snr_min_db,
        a2g_snr_max_db=context.a2g_snr_max_db,
        bandwidth_mhz=context.bandwidth_mhz,
        max_payload_mb=context.max_payload_mb,
        sector_count=(
            context.g2a_bs_count
            if context.g2a_bs_control
            else 0
        ),
    )
    with contextlib.redirect_stdout(io.StringIO()):
        world = _build_world(context)

    def act(state):
        with torch.no_grad():
            return actor(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0))[0].numpy()

    report, trace = rollout(context, world, act)
    report["checkpoint"] = str(Path(checkpoint).resolve())
    return report, trace


def rollout(context, world, act, action_repeat=None):
    """Run one deterministic episode; ``act`` maps a state to a raw action."""
    action_repeat = (
        context.action_repeat if action_repeat is None else int(action_repeat)
    )
    if action_repeat <= 0:
        raise ValueError("action_repeat must be positive")
    if hasattr(context, "action_bounds"):
        lower, upper = context.action_bounds()
    elif getattr(context, "protocol_mode", "legacy") == "final":
        lower, upper = PROTOCOL.action_bounds()
    else:
        lower = np.asarray([-math.pi, 0.0])
        upper = np.asarray([math.pi, context.dist_max])
    g2a_bs_control = bool(
        getattr(context, "g2a_bs_control", False)
    )
    g2a_bs_count = int(
        getattr(context, "g2a_bs_count", 4)
    )
    if g2a_bs_control and action_repeat != 1:
        raise ValueError(
            "hybrid G2A BS control requires action_repeat=1"
        )
    with contextlib.redirect_stdout(io.StringIO()):
        state, step = world.reset()
    positions = [[world.UAVs[0].x, world.UAVs[0].y]]
    times = [0.0]
    outage_times = [0.0]
    total_outage_times = [0.0]
    current_contiguous_outages = [0.0]
    pending = [float(world.data_size)]
    visited = [int(world.Traverse_order)]
    a2g_snr = [float(world.current_a2g_snr)]
    g2a_outage = [float(world.current_g2a_outage_probability)]
    g2a_sinr = [float(world.current_g2a_sinr)]
    selected_g2a_sectors = [
        -1
        if getattr(world, "current_g2a_sector", None) is None
        else int(world.current_g2a_sector)
    ]
    selected_g2a_bs = [
        -1
        if getattr(world, "current_g2a_bs", None) is None
        else int(world.current_g2a_bs)
    ]
    g2a_handover_events = [0]
    data_rates_mb_s = [0.0]
    instantaneous_snr_linear = [float("nan")]
    selected_uplink_sectors = [-1]
    actions = [[0.0, 0.0]]
    visits = []
    total_reward = 0.0
    uploaded_mb = 0.0
    flight_distance_m = 0.0
    done = False
    terminal = False
    held_absolute_heading = None
    held_distance = None

    while not done:
        selected_g2a_bs_action = None
        if g2a_bs_control:
            raw_action = np.asarray(act(state), dtype=float).reshape(-1)
            if raw_action.size != 3:
                raise ValueError(
                    "hybrid CAPUD policy must return "
                    "[speed, heading, BS]"
                )
            action = np.clip(raw_action[:2], lower, upper)
            selected_g2a_bs_action = int(round(float(raw_action[2])))
            if not 0 <= selected_g2a_bs_action < g2a_bs_count:
                raise ValueError(
                    f"selected G2A BS {selected_g2a_bs_action} is out of range"
                )
        elif action_repeat == 1:
            action = np.clip(
                np.asarray(act(state), dtype=float),
                lower,
                upper,
            )
        elif held_absolute_heading is None or step % action_repeat == 0:
            policy_action = np.clip(
                np.asarray(act(state), dtype=float),
                lower,
                upper,
            )
            absolute = world.action_to_absolute(policy_action)
            held_absolute_heading = float(absolute[0])
            held_distance = float(policy_action[1])
            action = world.absolute_to_action(np.array(
                [held_absolute_heading, held_distance],
                dtype=float,
            ))
            action = np.clip(
                action,
                lower,
                upper,
            )
        else:
            action = world.absolute_to_action(np.array(
                [held_absolute_heading, held_distance],
                dtype=float,
            ))
            action = np.clip(
                action,
                lower,
                upper,
            )
        previous_position = np.array([world.UAVs[0].x, world.UAVs[0].y])
        previous_visit = world.Traverse_order
        handover = False
        if selected_g2a_bs_action is not None:
            handover = world.select_g2a_bs(selected_g2a_bs_action)
        with contextlib.redirect_stdout(io.StringIO()):
            state, reward, done, step, terminal = world.step_inside(action, state, step)
        position = np.array([world.UAVs[0].x, world.UAVs[0].y])
        flight_distance_m += float(np.linalg.norm(position - previous_position) * 100.0)
        total_reward += float(reward)
        uploaded_mb += float(world.last_uploaded_data)
        positions.append(position.tolist())
        times.append(float(step * context.delta_t))
        outage_times.append(float(world.max_contiguous_outage_s))
        total_outage_times.append(float(world.out_time))
        current_contiguous_outages.append(float(world.current_contiguous_outage_s))
        pending.append(float(world.data_size))
        visited.append(int(world.Traverse_order))
        a2g_snr.append(float(world.current_a2g_snr))
        g2a_outage.append(float(world.current_g2a_outage_probability))
        g2a_sinr.append(float(world.current_g2a_sinr))
        selected_g2a_sectors.append(
            -1
            if getattr(world, "current_g2a_sector", None) is None
            else int(world.current_g2a_sector)
        )
        selected_g2a_bs.append(
            -1
            if getattr(world, "current_g2a_bs", None) is None
            else int(world.current_g2a_bs)
        )
        g2a_handover_events.append(int(bool(handover)))
        data_rates_mb_s.append(float(world.data_rate))
        instantaneous_snr_linear.append(
            float("nan")
            if world.last_instantaneous_snr_linear is None
            else float(world.last_instantaneous_snr_linear)
        )
        selected_uplink_sectors.append(
            -1
            if world.last_upload_selected_sector is None
            else int(world.last_upload_selected_sector)
        )
        actions.append(action.tolist())
        if world.Traverse_order != previous_visit or terminal:
            node = context.order[previous_visit] if previous_visit < len(context.order) else "end"
            visits.append(
                {
                    "node": node,
                    "time_s": float(step * context.delta_t),
                    "outage_s": float(world.out_time),
                    "max_contiguous_outage_s": float(world.max_contiguous_outage_s),
                    "uploaded_total_mb": float(uploaded_mb),
                }
            )

    success, termination_reason = classify_termination(
        terminal=terminal,
        step=step,
        max_steps=context.total_steps,
        max_contiguous_outage_s=world.max_contiguous_outage_s,
        outage_max_s=context.outage_max_s,
        visited_points=world.Traverse_order,
        expected_points=len(context.order),
        uploaded_mb=uploaded_mb,
        expected_upload_mb=float(context.payloads_mb.sum()),
    )
    full_upload = uploaded_mb >= float(context.payloads_mb.sum()) - 1e-7
    all_points = world.Traverse_order >= len(context.order)
    mission_complete = bool(terminal and full_upload and all_points)
    outage_budget_exceeded = bool(
        world.max_contiguous_outage_s > context.outage_max_s
    )
    qos_feasible = bool(mission_complete and not outage_budget_exceeded)
    time_s = float(step * context.delta_t)
    reward_terms = {key: float(value) for key, value in world.reward_summary().items()}
    trace = {
        "positions": np.asarray(positions, dtype=float),
        "time_s": np.asarray(times, dtype=float),
        "outage_s": np.asarray(outage_times, dtype=float),
        "total_outage_s": np.asarray(total_outage_times, dtype=float),
        "current_contiguous_outage_s": np.asarray(current_contiguous_outages, dtype=float),
        "pending_mb": np.asarray(pending, dtype=float),
        "visited_points": np.asarray(visited, dtype=int),
        "a2g_snr_db": np.asarray(a2g_snr, dtype=float),
        "g2a_outage_probability": np.asarray(g2a_outage, dtype=float),
        "g2a_sinr_db": np.asarray(g2a_sinr, dtype=float),
        "selected_g2a_sector": np.asarray(
            selected_g2a_sectors,
            dtype=int,
        ),
        "selected_g2a_bs": np.asarray(
            selected_g2a_bs,
            dtype=int,
        ),
        "g2a_handover": np.asarray(
            g2a_handover_events,
            dtype=int,
        ),
        "data_rate_mb_s": np.asarray(data_rates_mb_s, dtype=float),
        "instantaneous_snr_linear": np.asarray(
            instantaneous_snr_linear,
            dtype=float,
        ),
        "selected_uplink_sector": np.asarray(
            selected_uplink_sectors,
            dtype=int,
        ),
        "actions": np.asarray(actions, dtype=float),
    }
    position_array = np.asarray(positions, dtype=float)
    g2a_probability_array = np.asarray(g2a_outage, dtype=float)
    a2g_snr_array = np.asarray(a2g_snr, dtype=float)
    rate_array = np.asarray(data_rates_mb_s, dtype=float)
    pending_array = np.asarray(pending, dtype=float)
    high_outage_mask = (
        g2a_probability_array[1:]
        >= context.outage_probability_threshold
    )
    step_distance_m = (
        np.linalg.norm(np.diff(position_array, axis=0), axis=1) * 100.0
    )
    upload_mask = pending_array[:-1] > 1e-12
    upload_rates = rate_array[1:][upload_mask]
    upload_a2g_snr = a2g_snr_array[1:][upload_mask]
    upload_g2a_probability = g2a_probability_array[1:][upload_mask]
    high_rate_threshold_mb_s = 8.0
    report = {
        "checkpoint": None,
        "algorithm": context.algorithm,
        "policy_mode": "deterministic actor only (no MapGuide, no exploration noise)",
        "qos_constraint": "max_contiguous_outage",
        "contiguous_outage_mode": getattr(
            world,
            "contiguous_outage_mode",
            "probability_weighted_since_last_recovery"
            if context.protocol_mode == "final"
            else "binary_threshold_slots",
        ),
        "outage_probability_threshold": context.outage_probability_threshold,
        "qos_enforcement": context.qos_enforcement,
        "success": success,
        "mission_complete": mission_complete,
        "qos_feasible": qos_feasible,
        "constraint_satisfied": qos_feasible,
        "outage_budget_exceeded": outage_budget_exceeded,
        "termination_reason": termination_reason,
        "visited_inspection_points": int(min(world.Traverse_order, len(context.order))),
        "expected_inspection_points": len(context.order),
        "uploaded_mb": float(round(uploaded_mb, 8)),
        "expected_upload_mb": float(context.payloads_mb.sum()),
        "task_time_s": time_s,
        "trajectory_steps": int(step),
        "mission_horizon_s": context.total_steps * context.delta_t,
        "evaluation_delta_t_s": context.delta_t,
        "acceptance_radius_m": context.acceptance_radius_m,
        "arrival_mode": context.arrival_mode,
        "heading_representation": getattr(
            context,
            "heading_representation",
            "discrete_relative_heading",
        ),
        "heading_residual_limit_deg": math.degrees(
            getattr(context, "heading_residual_limit_rad", 0.0)
        ),
        "policy_interval_s": context.policy_interval_s,
        "action_repeat_slots": action_repeat,
        "bandwidth_mhz": context.bandwidth_mhz,
        "data_rate_unit": "MB/s",
        "flight_distance_m": flight_distance_m,
        "average_speed_mps": flight_distance_m / time_s if time_s else 0.0,
        "outage_time_s": float(world.max_contiguous_outage_s),
        "max_contiguous_outage_s": float(world.max_contiguous_outage_s),
        "total_outage_time_s": float(world.out_time),
        "current_contiguous_outage_s": float(world.current_contiguous_outage_s),
        "outage_limit_s": context.outage_max_s,
        "outage_fraction": float(world.max_contiguous_outage_s / time_s) if time_s else 0.0,
        "total_outage_fraction": float(world.out_time / time_s) if time_s else 0.0,
        "transmission_delay_s": float(world.trans_delay * context.delta_t),
        "boundary_violations": int(world.fa),
        "stall_steps": int(world.stall_steps),
        "max_stall_run": int(world.max_stall_run),
        "mean_a2g_snr_db": float(np.mean(a2g_snr)),
        "min_a2g_snr_db": float(np.min(a2g_snr)),
        "mean_g2a_sinr_db": float(np.mean(g2a_sinr)),
        "mean_g2a_outage_probability": float(np.mean(g2a_outage)),
        "g2a_bs_control": bool(g2a_bs_control),
        "g2a_bs_count": int(g2a_bs_count),
        "g2a_handover_count": (
            int(world.g2a_handover_count)
            if g2a_bs_control
            else 0
        ),
        "g2a_handover_per_100s": (
            float(
                100.0
                * int(world.g2a_handover_count)
                / time_s
            )
            if g2a_bs_control and time_s
            else 0.0
        ),
        "g2a_selected_bs_counts": (
            [int(value) for value in world.g2a_selected_bs_counts]
            if g2a_bs_control
            else []
        ),
        "g2a_selected_sector_counts": (
            [int(value) for value in world.g2a_selected_sector_counts]
            if g2a_bs_control
            else []
        ),
        "high_outage_time_fraction": float(np.mean(high_outage_mask)),
        "outage_region_distance_m": float(
            np.sum(step_distance_m[high_outage_mask])
        ),
        "upload_active_time_s": float(
            np.count_nonzero(upload_mask) * context.delta_t
        ),
        "mean_upload_rate_mb_s": (
            float(np.mean(upload_rates)) if upload_rates.size else 0.0
        ),
        "median_upload_rate_mb_s": (
            float(np.median(upload_rates)) if upload_rates.size else 0.0
        ),
        "p10_upload_rate_mb_s": (
            float(np.quantile(upload_rates, 0.10))
            if upload_rates.size
            else 0.0
        ),
        "p90_upload_rate_mb_s": (
            float(np.quantile(upload_rates, 0.90))
            if upload_rates.size
            else 0.0
        ),
        "high_rate_upload_time_fraction": float(
            np.mean(upload_rates >= high_rate_threshold_mb_s)
        )
        if upload_rates.size
        else 0.0,
        "high_upload_rate_threshold_mb_s": high_rate_threshold_mb_s,
        "mean_upload_a2g_snr_db": (
            float(np.mean(upload_a2g_snr))
            if upload_a2g_snr.size
            else 0.0
        ),
        "mean_upload_g2a_outage_probability": (
            float(np.mean(upload_g2a_probability))
            if upload_g2a_probability.size
            else 0.0
        ),
        "total_return": total_reward,
        "reward_terms": reward_terms,
        "reward_accounting_error": float(abs(sum(reward_terms.values()) - total_reward)),
        "progress_schema": World.PROGRESS_SCHEMA,
        "inspection_order": list(context.order),
        "payloads_mb": context.payloads_mb.tolist(),
        "visits": visits,
        "map_hashes": _map_hashes(context.protocol_mode),
    }
    return report, trace


def plot_trajectory(context, trace, output_stem, title):
    trajectory = trace["positions"] * 100.0
    if context.protocol_mode == "final":
        maps = FinalRadioMaps(PROTOCOL.map_directory)
        users = np.asarray(PROTOCOL.inspection_xy_m, dtype=float)
        start = np.asarray(PROTOCOL.start_xy_m, dtype=float)
        end = np.asarray(PROTOCOL.end_xy_m, dtype=float)
        panels = (
            (maps.x_m, maps.y_m, 1.0 - maps.g2a_outage_probability_grid,
             "G2A coverage probability", "Coverage probability"),
            (maps.x_m, maps.y_m, maps.a2g_mean_snr_db_grid,
             "A2G mean SNR", "Mean SNR (dB)"),
        )
    else:
        data_dir = ROOT / "results" / "datas"
        g2a = np.load(data_dir / "Radio_datas.npz")
        a2g = np.load(data_dir / "Radio_datas_A2G.npz")
        users = np.loadtxt(data_dir / "Users_6.txt")[:, :2] * 100.0
        start = np.array([2.62, 2.65]) * 100.0
        end = np.array([18.95, 11.12]) * 100.0
        panels = (
            (np.asarray(g2a["arr_2"]) * 10.0,
             np.asarray(g2a["arr_3"]) * 10.0,
             1.0 - g2a["arr_0"],
             "G2A coverage probability", "Coverage probability"),
            (np.asarray(a2g["arr_2"]) * 10.0,
             np.asarray(a2g["arr_3"]) * 10.0,
             a2g["arr_1"],
             "A2G SNR", "SNR (dB)"),
        )

    figure, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    for axis, panel in zip(axes, panels):
        x_values, y_values, background, panel_title, color_label = panel
        contour = axis.pcolormesh(
            x_values,
            y_values,
            background,
            shading="auto",
        )
        axis.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            color="white",
            linewidth=2.0,
            label=f"{method_display_name(context.algorithm)} trajectory",
        )
        axis.scatter(users[:, 0], users[:, 1], c="black", marker="^", s=55, label="Inspection point", zorder=3)
        axis.scatter(*start, c="red", s=70, label="Start", zorder=4)
        axis.scatter(*end, c="orange", s=70, label="End", zorder=4)
        for visit_number, node_index in enumerate(context.order, start=1):
            axis.annotate(str(visit_number), users[node_index - 1], xytext=(5, 5), textcoords="offset points", color="white", weight="bold")
        axis.set_title(panel_title)
        axis.set_xlabel("X (m)")
        axis.set_ylabel("Y (m)")
        axis.set_aspect("equal")
        axis.legend(loc="upper right", fontsize=8)
        figure.colorbar(contour, ax=axis, label=color_label)
    figure.suptitle(title)
    output_stem = Path(output_stem)
    figure.savefig(output_stem.with_suffix(".png"), dpi=300)
    figure.savefig(output_stem.with_suffix(".pdf"))
    plt.close(figure)


def _save_evaluation(context, checkpoint, label, output_dir):
    report, trace = evaluate_checkpoint(context, checkpoint)
    target = output_dir / label
    target.mkdir(parents=True, exist_ok=True)
    (target / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez(target / "trajectory.npz", **trace)
    plot_trajectory(
        context,
        trace,
        target / "trajectory_dual_maps",
        f"{method_display_name(context.algorithm)} {label}: {report['termination_reason']}",
    )
    return report


def training_provenance(config, best_episode):
    strategy = config.get("exploration_strategy")
    warmup = int(config.get("guided_warmup_episodes", 0))
    in_guided_period = None
    if best_episode is not None:
        legacy_guidance = (
            "guide_prob" not in config and "guide_min_prob" not in config
        )
        guide_probability = float(config.get("guide_prob", 0.5) or 0.0)
        guide_floor = float(
            config.get("guide_min_prob", guide_probability) or 0.0
        )
        if legacy_guidance:
            probability_at_best = 1.0 if best_episode <= warmup else 0.0
        elif best_episode <= warmup and warmup > 0:
            fraction = max(
                0.0, 1.0 - (best_episode - 1) / float(warmup)
            )
            probability_at_best = guide_floor + (
                guide_probability - guide_floor
            ) * fraction
        else:
            probability_at_best = guide_floor
        in_guided_period = bool(
            strategy == "guided" and probability_at_best > 0.0
        )
    return {
        "exploration_strategy": strategy,
        "guided_warmup_episodes": warmup,
        "training_best_in_guided_period": in_guided_period,
        "training_best_guidance_note": (
            "The episode was eligible for whole-episode MapGuide demonstrations; "
            "this does not mean every action was guided."
            if in_guided_period
            else "The episode was outside the configured MapGuide warmup period."
            if in_guided_period is False
            else "Training history was unavailable, so guidance eligibility is unknown."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", default="journal_results/formal-v2/low/td3")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument(
        "--delta-t",
        type=float,
        default=DEFAULT_EVAL_DELTA_T_S,
        help="Physical integration and outage-classification slot duration",
    )
    parser.add_argument(
        "--policy-interval",
        type=float,
        default=None,
        help="Held-control interval; final defaults to delta-t, legacy to source delta-t",
    )
    parser.add_argument(
        "--total-steps",
        type=int,
        default=None,
        help="Override integration-slot horizon; default preserves the recorded mission duration",
    )
    parser.add_argument(
        "--bandwidth-mhz",
        type=float,
        default=DEFAULT_BANDWIDTH_MHZ,
    )
    args = parser.parse_args()

    context = load_run_context(
        args.run_dir,
        delta_t=args.delta_t,
        total_steps=args.total_steps,
        policy_interval_s=args.policy_interval,
        bandwidth_mhz=args.bandwidth_mhz,
    )
    output_dir = Path(args.output_dir).resolve() if args.output_dir else context.run_dir / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = {label: path for label, path in
                   checkpoint_paths(context.run_dir, context.algorithm, context.config["episodes"]).items()
                   if path.is_file()}
    if not checkpoints:
        raise FileNotFoundError(f"no saved actor checkpoints in {context.run_dir / 'models'}")
    reports = {label: _save_evaluation(context, path, label, output_dir) for label, path in checkpoints.items()}
    history_path = context.run_dir / "UAV_TD3_improved.npz"
    training_best_episode = None
    if history_path.is_file():
        history = np.load(history_path)
        if "ep_rewards" in history:
            training_best_episode = int(np.argmax(history["ep_rewards"]) + 1)
    summary = {
        "run_dir": str(context.run_dir),
        "algorithm": context.algorithm,
        "training_best_episode": training_best_episode,
        **training_provenance(context.config, training_best_episode),
        "evaluation": {
            label: {
                key: report[key]
                for key in (
                    "checkpoint",
                    "success",
                    "mission_complete",
                    "qos_feasible",
                    "constraint_satisfied",
                    "outage_budget_exceeded",
                    "termination_reason",
                    "visited_inspection_points",
                    "uploaded_mb",
                    "task_time_s",
                    "outage_time_s",
                    "total_return",
                )
            }
            for label, report in reports.items()
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
