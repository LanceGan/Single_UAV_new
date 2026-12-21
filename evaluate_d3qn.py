"""Deterministically evaluate D3QN checkpoints without continuous Actor loading."""

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from D3QN import D3QNAgent, DuelingQNetwork
from World import World
from discrete_actions import (
    DiscreteActionCodec,
    FINAL_ACTION_SCHEMA,
    FINAL_ACTION_SCHEMA_LEGACY,
    final_discrete_action_codec,
)
from evaluation_protocol import (
    DEFAULT_BANDWIDTH_MHZ,
    DEFAULT_EVAL_DELTA_T_S,
    DEFAULT_POLICY_INTERVAL_S,
    TRAINING_CONTROL_INTERVAL_S,
    action_repeat_count,
    equivalent_step_count,
)
from evaluate_policy import (
    A2G_BLIND_STATE_SCHEMA,
    STATE_SCHEMA,
    plot_trajectory,
    rollout,
    validate_final_run_config,
)
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
D3QN_STATE_SCHEMA = STATE_SCHEMA
D3QN_G2A_STATE_SCHEMA = A2G_BLIND_STATE_SCHEMA
ACTION_SCHEMA = "hover + 16 relative headings at 0.125 + 16 relative headings at 0.25"
REQUIRED_CONFIG_FIELDS = {
    "algorithm", "data_level", "episodes", "map_hashes", "net_width", "order",
    "outage_max_s", "payloads_mb", "state_dim", "state_schema", "qos_constraint",
    "uav_h", "variant",
    "action_count", "action_schema",
}


@dataclass(frozen=True)
class D3QNRunContext:
    run_dir: Path
    config: dict
    algorithm: str
    state_dim: int
    net_width: int
    variant: str
    action_count: int
    order: tuple
    payloads_mb: np.ndarray
    outage_max_s: float
    a2g_blind: bool = False
    total_steps: int = 1000
    outage_probability_threshold: float = 0.5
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
    navigation_heading_limit_deg: float = 180.0

    @property
    def action_repeat(self):
        return action_repeat_count(self.policy_interval_s, self.delta_t)


def _map_hashes(protocol_mode="legacy"):
    if protocol_mode == "final":
        names = ("RadioMap_G2A.npz", "RadioMap_A2G.npz")
        data_dir = Path(PROTOCOL.map_directory)
    else:
        names = ("Radio_datas.npz", "Radio_datas_A2G.npz")
        data_dir = ROOT / "results" / "datas"
    return {
        name: hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
        for name in names
    }


def load_d3qn_run_context(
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
    final = protocol_mode == "final"
    if final:
        validate_final_run_config(config)
    missing = sorted(REQUIRED_CONFIG_FIELDS - config.keys())
    if missing:
        raise ValueError(f"D3QN run_config.json missing required fields: {', '.join(missing)}")
    if config["algorithm"] != "d3qn":
        raise ValueError("D3QN evaluator only accepts algorithm='d3qn'")
    a2g_blind = bool(config.get("a2g_blind", False))
    expected_dim = 7 if a2g_blind else 8
    expected_schema = D3QN_G2A_STATE_SCHEMA if a2g_blind else D3QN_STATE_SCHEMA
    expected_variant = "baseline" if final else "A"
    if config["variant"] != expected_variant or int(config["state_dim"]) != expected_dim:
        raise ValueError(
            f"D3QN requires variant {expected_variant} and state_dim {expected_dim}"
        )
    if config["state_schema"] != expected_schema:
        raise ValueError("D3QN state schema is incompatible with the current World")
    if config["qos_constraint"] != "max_contiguous_outage":
        raise ValueError("D3QN run does not use max_contiguous_outage")
    if final:
        if config["action_schema"] not in (
            FINAL_ACTION_SCHEMA,
            FINAL_ACTION_SCHEMA_LEGACY,
        ):
            raise ValueError("D3QN final action schema is unsupported")
        expected_action_count = len(
            final_discrete_action_codec(config["action_schema"])
        )
    else:
        expected_action_count = 33
        if config["action_schema"] != ACTION_SCHEMA:
            raise ValueError("D3QN legacy action schema is incompatible")
    if int(config["action_count"]) != expected_action_count:
        raise ValueError("D3QN action count disagrees with its action schema")
    order = tuple(int(value) for value in config["order"])
    payloads = np.asarray(config["payloads_mb"], dtype=float)
    if len(order) != len(payloads) or sorted(order) != list(range(1, len(payloads) + 1)):
        raise ValueError("D3QN run_config.json has inconsistent order and payloads")
    if config["map_hashes"] != _map_hashes(protocol_mode):
        raise ValueError("fixed radio maps do not match this D3QN run")
    source_total_steps = int(config.get("total_steps", 1000))
    if source_total_steps <= 0:
        raise ValueError("D3QN run_config.json total_steps must be positive")
    source_delta_t = float(
        config.get("delta_t_s", TRAINING_CONTROL_INTERVAL_S)
    )
    target_delta_t = (
        source_delta_t if delta_t is None else float(delta_t)
    )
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
        raise ValueError("D3QN total_steps must be positive")
    target_policy_interval = float(
        PROTOCOL.delta_t_s
        if final and policy_interval_s is None
        else source_delta_t
        if policy_interval_s is None
        else policy_interval_s
    )
    action_repeat_count(target_policy_interval, target_delta_t)
    if final and not math.isclose(target_policy_interval, PROTOCOL.delta_t_s):
        raise ValueError("final D3QN policy interval must equal delta_t_s")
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
    outage_probability_threshold = float(
        config.get("outage_probability_threshold", 0.5)
    )
    if not 0.0 < outage_probability_threshold <= 1.0:
        raise ValueError("outage_probability_threshold must be in (0, 1]")
    qos_enforcement = str(config.get("qos_enforcement", "hard"))
    if qos_enforcement not in World.QOS_ENFORCEMENT_MODES:
        raise ValueError(f"unsupported qos_enforcement {qos_enforcement!r}")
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
        raise ValueError(f"unsupported arrival_mode {arrival_mode!r}")
    navigation_heading_limit_deg = float(
        config.get("navigation_heading_limit_deg", 180.0)
    )
    if not 0.0 < navigation_heading_limit_deg <= 180.0:
        raise ValueError(
            "navigation_heading_limit_deg must be in (0, 180]"
        )
    return D3QNRunContext(
        run_dir=run_dir,
        config=config,
        algorithm="d3qn",
        state_dim=expected_dim,
        net_width=int(config["net_width"]),
        variant=expected_variant,
        action_count=33,
        order=order,
        payloads_mb=payloads,
        outage_max_s=float(config["outage_max_s"]),
        a2g_blind=a2g_blind,
        outage_probability_threshold=outage_probability_threshold,
        qos_enforcement=qos_enforcement,
        total_steps=target_total_steps,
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
        navigation_heading_limit_deg=navigation_heading_limit_deg,
    )


def d3qn_checkpoint_paths(run_dir):
    model_dir = Path(run_dir) / "models"
    return {
        "final": model_dir / "d3qn_final.pt",
        "training_best": model_dir / "d3qn_training_best.pt",
        "eval_best": model_dir / "d3qn_eval_best.pt",
    }


def load_d3qn_checkpoint(checkpoint, state_dim, action_count, net_width):
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"D3QN checkpoint not found: {checkpoint}")
    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(checkpoint, map_location="cpu")
    if (
        not isinstance(payload, dict)
        or payload.get("schema") != D3QNAgent.CHECKPOINT_SCHEMA
        or int(payload.get("state_dim", -1)) != int(state_dim)
        or int(payload.get("action_dim", -1)) != int(action_count)
        or int(payload.get("hidden_dim", -1)) != int(net_width)
    ):
        raise ValueError(f"D3QN checkpoint is incompatible with run_config.json: {checkpoint}")
    network = DuelingQNetwork(state_dim, action_count, net_width).cpu()
    try:
        network.load_state_dict(payload["online_state_dict"], strict=True)
    except (KeyError, RuntimeError, TypeError, ValueError) as error:
        raise ValueError(f"D3QN checkpoint is incompatible with run_config.json: {checkpoint}") from error
    network.eval()
    return network, dict(payload.get("metadata", {}))


def _build_world(context):
    if context.protocol_mode == "final":
        return World(
            length=PROTOCOL.world_length,
            width=PROTOCOL.world_length,
            uav_num=1,
            dist_max=context.dist_max,
            delta_t=context.delta_t,
            t=context.total_steps,
            uav_h=float(context.config["uav_h"]),
            data_size=300,
            data_sizes=context.payloads_mb,
            outage_max_s=context.outage_max_s,
            ini_loc=PROTOCOL.start_world,
            end_loc=PROTOCOL.end_world,
            users_name=str(ROOT / "results" / "datas" / "Users_8.txt"),
            BS_loc=PROTOCOL.gbs_world,
            traverse_sequence=list(context.order),
            variant="baseline",
            a2g_blind=context.a2g_blind,
            outage_probability_threshold=context.outage_probability_threshold,
            qos_enforcement=context.qos_enforcement,
            bandwidth_mhz=context.bandwidth_mhz,
            data_rate_in_mb=context.data_rate_in_mb,
            protocol_mode="final",
            acceptance_radius_override_m=context.acceptance_radius_m,
            arrival_mode=context.arrival_mode,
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
        ini_loc=[2.62, 2.65],
        end_loc=[18.95, 11.12],
        users_name=str(ROOT / "results" / "datas" / "Users_6.txt"),
        BS_loc=np.array(
            [[4.77, 4.56, 0.25], [14.89, 4.89, 0.25],
             [4.63, 13.78, 0.25], [13.48, 14.89, 0.25]]
        ),
        traverse_sequence=list(context.order),
        variant="A",
        a2g_blind=context.a2g_blind,
        outage_probability_threshold=context.outage_probability_threshold,
        qos_enforcement=context.qos_enforcement,
        bandwidth_mhz=context.bandwidth_mhz,
        data_rate_in_mb=context.data_rate_in_mb,
    )


def evaluate_checkpoint(context, checkpoint):
    network, metadata = load_d3qn_checkpoint(
        checkpoint, context.state_dim, context.action_count, context.net_width
    )
    codec = (
        final_discrete_action_codec(
            context.config.get("action_schema")
        )
        if context.protocol_mode == "final"
        else DiscreteActionCodec()
    )
    distance_scale = context.delta_t / context.source_delta_t

    def act(state):
        with torch.no_grad():
            tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
            q_values = network(tensor)[0].cpu().numpy()
        action_index = int(np.argmax(q_values))
        target_distance_m = math.hypot(
            float(state[2]),
            float(state[3]),
        ) * 2000.0
        limit = math.radians(context.navigation_heading_limit_deg)
        if (
            target_distance_m > context.acceptance_radius_m
            and limit < math.pi
        ):
            target_bearing = math.atan2(
                float(state[3]),
                float(state[2]),
            )
            valid = []
            for index in range(1, len(codec)):
                _speed, heading = codec.decode(index)
                error = abs(
                    math.atan2(
                        math.sin(float(heading) - target_bearing),
                        math.cos(float(heading) - target_bearing),
                    )
                )
                if error <= limit:
                    valid.append(index)
            action_index = int(valid[np.argmax(q_values[valid])])
        action = np.asarray(codec.decode(action_index), dtype=float)
        if context.protocol_mode != "final":
            action[1] *= distance_scale
        return action

    report, trace = rollout(context, _build_world(context), act)
    report["checkpoint"] = str(Path(checkpoint).resolve())
    report["checkpoint_metadata"] = metadata
    report["policy_mode"] = (
        "deterministic D3QN argmax with frozen navigation safety mask "
        "(epsilon=0, no runtime MapGuide)"
    )
    return report, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument(
        "--delta-t",
        type=float,
        default=DEFAULT_EVAL_DELTA_T_S,
    )
    parser.add_argument(
        "--policy-interval",
        type=float,
        default=None,
    )
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument(
        "--bandwidth-mhz",
        type=float,
        default=DEFAULT_BANDWIDTH_MHZ,
    )
    args = parser.parse_args()
    context = load_d3qn_run_context(
        args.run_dir,
        delta_t=args.delta_t,
        total_steps=args.total_steps,
        policy_interval_s=args.policy_interval,
        bandwidth_mhz=args.bandwidth_mhz,
    )
    output_dir = Path(args.output_dir).resolve() if args.output_dir else context.run_dir / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    reports = {}
    for label, checkpoint in d3qn_checkpoint_paths(context.run_dir).items():
        if not checkpoint.is_file():
            continue
        report, trace = evaluate_checkpoint(context, checkpoint)
        target = output_dir / label
        target.mkdir(parents=True, exist_ok=True)
        (target / "metrics.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        np.savez(target / "trajectory.npz", **trace)
        plot_trajectory(context, trace, target / "trajectory_dual_maps",
                        f"D3QN {label}: {report['termination_reason']}")
        reports[label] = report
    if not reports:
        raise FileNotFoundError(f"no D3QN checkpoints found in {context.run_dir / 'models'}")
    summary = {
        "run_dir": str(context.run_dir),
        "policy_mode": "deterministic D3QN argmax (epsilon=0, no MapGuide)",
        "evaluation": reports,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
