"""Re-evaluate retained E5 actors on a 0.1 s physical-time grid."""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import io
import json
from pathlib import Path

import numpy as np

from evaluate_d3qn import D3QNRunContext, evaluate_checkpoint as evaluate_d3qn
from evaluate_policy import (
    A2G_BLIND_STATE_SCHEMA,
    STATE_SCHEMA,
    RunContext,
    evaluate_checkpoint as evaluate_continuous,
)
from evaluation_protocol import (
    DEFAULT_BANDWIDTH_MHZ,
    DEFAULT_EVAL_DELTA_T_S,
    DEFAULT_POLICY_INTERVAL_S,
    TRAINING_CONTROL_INTERVAL_S,
    action_repeat_count,
    equivalent_step_count,
)
from training_config import load_fixed_payloads


ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT.parent / "P3" / "figs" / "v5" / "source_data" / "e5_all_level_trajectories_v5.json"
DEFAULT_OUTPUT = ROOT / "journal_results" / "v5-dt01-b20-eval" / "E5_actor_only"


def _read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _algorithm_for(record, source_config):
    algorithm = source_config.get("algorithm")
    if algorithm:
        return algorithm
    actor = str(record.get("actor") or "")
    if "d3qn" in actor:
        return "d3qn"
    if "sac" in actor:
        return "sac"
    if "ppo" in actor:
        return "ppo"
    return "td3_bc"


def _context_for(record, level, *, delta_t, policy_interval_s, bandwidth_mhz):
    source = Path(record["source"])
    source_config = _read_json(source / "run_config.json")
    algorithm = _algorithm_for(record, source_config)
    a2g_blind = bool(source_config.get("a2g_blind", algorithm == "d3qn"))
    variant = str(source_config.get("variant", "A"))
    source_total_steps = int(source_config.get("total_steps", 1000))
    source_delta_t = float(
        source_config.get("delta_t_s", TRAINING_CONTROL_INTERVAL_S)
    )
    target_total_steps = equivalent_step_count(
        source_total_steps,
        source_delta_t_s=source_delta_t,
        target_delta_t_s=delta_t,
    )
    action_repeat_count(policy_interval_s, delta_t)
    target_dist_max = 0.5 * float(delta_t)
    payloads = np.asarray(load_fixed_payloads(level), dtype=float)
    order = tuple(int(value) for value in record["inspection_order"])
    outage_max_s = float(
        record.get("outage_max_s", source_config.get("outage_max_s", 6.0))
    )
    objective_w1 = float(
        record.get("w1", source_config.get("objective_w1", 0.5))
    )
    objective_w2 = float(
        record.get("w2", source_config.get("objective_w2", 0.5))
    )
    state_schema = A2G_BLIND_STATE_SCHEMA if a2g_blind else STATE_SCHEMA
    base = {
        "algorithm": algorithm,
        "data_level": level,
        "episodes": int(source_config.get("episodes", 3000)),
        "map_hashes": _read_json(source / "run_config.json").get("map_hashes", {}),
        "net_width": int(source_config.get("net_width", 256)),
        "order": list(order),
        "outage_max_s": outage_max_s,
        "payloads_mb": payloads.tolist(),
        "state_dim": int(
            source_config.get("state_dim", 7 if a2g_blind else 8)
        ),
        "state_schema": state_schema,
        "qos_constraint": "max_contiguous_outage",
        "qos_enforcement": str(
            source_config.get("qos_enforcement", "continue")
        ),
        "outage_probability_threshold": float(
            source_config.get("outage_probability_threshold", 0.5)
        ),
        "uav_h": float(source_config.get("uav_h", 1.0)),
        "variant": variant,
        "objective_w1": objective_w1,
        "objective_w2": objective_w2,
        "a2g_blind": a2g_blind,
        "total_steps": target_total_steps,
        "delta_t_s": float(delta_t),
        "policy_interval_s": float(policy_interval_s),
        "bandwidth_mhz": float(bandwidth_mhz),
    }
    common = {
        "run_dir": source,
        "config": base,
        "state_dim": int(base["state_dim"]),
        "net_width": int(base["net_width"]),
        "variant": variant,
        "order": order,
        "payloads_mb": payloads,
        "outage_max_s": outage_max_s,
        "outage_probability_threshold": float(
            base["outage_probability_threshold"]
        ),
        "a2g_blind": a2g_blind,
        "total_steps": target_total_steps,
        "qos_enforcement": str(base["qos_enforcement"]),
        "length": 20.0,
        "width": 20.0,
        "delta_t": float(delta_t),
        "dist_max": target_dist_max,
        "source_delta_t": source_delta_t,
        "policy_interval_s": float(policy_interval_s),
        "bandwidth_mhz": float(bandwidth_mhz),
    }
    if algorithm == "d3qn":
        return D3QNRunContext(
            run_dir=source,
            config=base,
            algorithm="d3qn",
            state_dim=int(base["state_dim"]),
            net_width=int(base["net_width"]),
            variant=variant,
            action_count=33,
            order=order,
            payloads_mb=payloads,
            outage_max_s=outage_max_s,
            a2g_blind=a2g_blind,
            total_steps=target_total_steps,
            outage_probability_threshold=float(
                base["outage_probability_threshold"]
            ),
            qos_enforcement=str(base["qos_enforcement"]),
            length=20.0,
            width=20.0,
            delta_t=float(delta_t),
            dist_max=target_dist_max,
            source_delta_t=source_delta_t,
            policy_interval_s=float(policy_interval_s),
            bandwidth_mhz=float(bandwidth_mhz),
        )
    return RunContext(algorithm=algorithm, **common)


def _safe_name(value):
    return (
        str(value)
        .lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("+", "_plus_")
        .replace("*", "star")
    )


def _run_task(task):
    method, level, record, output_root, protocol = task
    actor = Path(record["actor"])
    if not actor.is_file():
        raise FileNotFoundError(actor)
    context = _context_for(
        record,
        level.lower(),
        delta_t=protocol["delta_t_s"],
        policy_interval_s=protocol["policy_interval_s"],
        bandwidth_mhz=protocol["bandwidth_mhz"],
    )
    evaluator = evaluate_d3qn if context.algorithm == "d3qn" else evaluate_continuous
    with contextlib.redirect_stdout(io.StringIO()):
        report, trace = evaluator(context, actor)
    report.update(
        {
            "method": method,
            "level": level,
            "actor": str(actor.resolve()),
            "source_e5_record": {
                "source": record.get("source"),
                "previous_objective_s": record.get("objective_s"),
                "previous_contiguous_outage_s": record.get("contiguous_outage_s"),
            },
            "metric_scope": (
                "retrained actor evaluated under the unchanged physical horizon; "
                "0.1 s integration and outage classification, 0.5 s held policy "
                "command, 20 MHz bandwidth, MB/s payload rate"
            ),
        }
    )
    target = Path(output_root) / _safe_name(method) / level.lower()
    target.mkdir(parents=True, exist_ok=True)
    (target / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    np.savez(target / "trajectory.npz", **trace)
    return {
        "method": method,
        "level": level,
        "metrics_path": str(target / "metrics.json"),
        "trajectory_path": str(target / "trajectory.npz"),
        "complete": report["mission_complete"],
        "feasible": report["qos_feasible"],
        "task_time_s": report["task_time_s"],
        "transmission_delay_s": report["transmission_delay_s"],
        "objective_s": (
            report["task_time_s"] + report["transmission_delay_s"]
            if report["mission_complete"]
            else None
        ),
        "contiguous_outage_s": report["outage_time_s"],
        "visited_points": report["visited_inspection_points"],
        "uploaded_mb": report["uploaded_mb"],
        "termination_reason": report["termination_reason"],
        "evaluation_delta_t_s": report["evaluation_delta_t_s"],
        "policy_interval_s": report["policy_interval_s"],
        "bandwidth_mhz": report["bandwidth_mhz"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--delta-t", type=float, default=DEFAULT_EVAL_DELTA_T_S)
    parser.add_argument(
        "--policy-interval",
        type=float,
        default=DEFAULT_POLICY_INTERVAL_S,
    )
    parser.add_argument(
        "--bandwidth-mhz",
        type=float,
        default=DEFAULT_BANDWIDTH_MHZ,
    )
    args = parser.parse_args()
    data = _read_json(args.source)
    protocol = {
        "delta_t_s": float(args.delta_t),
        "policy_interval_s": float(args.policy_interval),
        "bandwidth_mhz": float(args.bandwidth_mhz),
        "data_rate_unit": "MB/s",
        "time_horizon_rule": "source total_steps multiplied by 0.5/delta_t",
        "policy_rule": "one held actor command per 0.5 s",
        "source": str(args.source.resolve()),
    }
    exclude = {
        "MCO-A* adaptation",
        "Communication-oriented TSP+CA-TD3",
    }
    tasks = []
    for method, levels in data["methods"].items():
        if method in exclude:
            continue
        for level, record in levels.items():
            if record.get("actor"):
                tasks.append(
                    (
                        method,
                        level,
                        record,
                        args.output.resolve(),
                        protocol,
                    )
                )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "protocol.json").write_text(
        json.dumps(
            {
                **protocol,
                "tasks": len(tasks),
                "excluded": sorted(exclude),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    if int(args.workers) <= 1:
        records = [_run_task(task) for task in tasks]
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=int(args.workers)
        ) as executor:
            records = list(executor.map(_run_task, tasks))
    summary = {
        "protocol": protocol,
        "records": sorted(
            records, key=lambda item: (item["method"], item["level"])
        ),
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "records": len(records),
                "complete": sum(item["complete"] for item in records),
                "feasible": sum(item["feasible"] for item in records),
                "output": str(args.output.resolve()),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
