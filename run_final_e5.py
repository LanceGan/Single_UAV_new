"""Plan and execute the frozen eight-pipeline E5 comparison.

The runner is resumable: a completed run is skipped only when its final
``eval_history.json`` and ``training_history.npz`` exist and its
``run_config.json`` carries the frozen protocol.  Failed or partial runs are
never treated as successful.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
LEVELS = ("low", "medium", "high")


@dataclass(frozen=True)
class Pipeline:
    pipeline_id: str
    display_name: str
    order_method: str
    executor: str
    trainer: str
    a2g_blind: bool = False


PIPELINES = (
    Pipeline("drm_ho", "DRM-HO", "priga", "CA-TD3", "ca_td3"),
    Pipeline(
        "distance_tsp_ca_td3",
        "Distance-TSP + CA-TD3",
        "distance_tsp",
        "CA-TD3",
        "ca_td3",
    ),
    Pipeline(
        "communication_tsp_ca_td3",
        "Communication-oriented TSP + CA-TD3",
        "communication_tsp",
        "CA-TD3",
        "ca_td3",
    ),
    Pipeline(
        "mco_astar_eeap_pso",
        "MCO-A* + EEAP-PSO",
        "mco_astar_eeap_pso",
        "MCO-A*",
        "deterministic_mco",
    ),
    Pipeline("eega_td3", "EEGA + TD3", "eega", "TD3", "td3"),
    Pipeline(
        "weighted_tsp_td3",
        "Weighted-TSP + TD3",
        "weighted_tsp",
        "TD3",
        "td3",
    ),
    Pipeline(
        "sa_d3qn",
        "SA-D3QN",
        "sa_distance",
        "D3QN",
        "d3qn",
        a2g_blind=True,
    ),
    Pipeline("drl_sa", "DRL-SA", "sa_g2a", "D3QN", "d3qn", a2g_blind=True),
)


def _final_sequence_solver(method: str) -> Callable:
    import final_sequences as seq

    mapping = {
        "priga": seq.solve_final_priga,
        "distance_tsp": seq.distance_tsp_final,
        "communication_tsp": seq.communication_tsp_final,
        "eega": seq.eega_final,
        "weighted_tsp": seq.weighted_tsp_final,
        "sa_distance": seq.sa_distance_final,
        "sa_g2a": seq.sa_g2a_final,
        "mco_astar_eeap_pso": seq.mco_astar_eeap_pso_final,
    }
    if method not in mapping:
        raise ValueError(f"unsupported final sequence method: {method!r}")
    return mapping[method]


def solve_orders(output_root: Path, levels=LEVELS) -> dict[str, dict[str, object]]:
    cache_path = output_root / "orders.json"
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("protocol_version") == PROTOCOL.version:
            return cached["orders"]
    orders: dict[str, dict[str, object]] = {}
    for pipeline in PIPELINES:
        solver = _final_sequence_solver(pipeline.order_method)
        orders[pipeline.pipeline_id] = {}
        for level in levels:
            order, meta = solver(level, seed=PROTOCOL.training_seed)
            order = [int(node) for node in order]
            if sorted(order) != list(range(1, 9)):
                raise ValueError(
                    f"{pipeline.pipeline_id}/{level} is not a legal 8-point permutation"
                )
            orders[pipeline.pipeline_id][level] = {
                "order": order,
                "meta": meta,
            }
    output_root.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(
            {
                "protocol_version": PROTOCOL.version,
                "orders": orders,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return orders


def run_dir(output_root: Path, pipeline: Pipeline, level: str) -> Path:
    if pipeline.trainer == "d3qn":
        return output_root / pipeline.pipeline_id / level / "d3qn"
    if pipeline.trainer == "deterministic_mco":
        return output_root / pipeline.pipeline_id / level
    algorithm = "td3_bc" if pipeline.trainer == "ca_td3" else "td3"
    return (
        output_root
        / pipeline.pipeline_id
        / "baseline"
        / level
        / algorithm
    )


def _is_complete(run: Path) -> bool:
    config_path = run / "run_config.json"
    if not (
        config_path.is_file()
        and (run / "eval_history.json").is_file()
        and (run / "training_history.npz").is_file()
    ):
        return False
    config = json.loads(config_path.read_text(encoding="utf-8"))
    return (
        config.get("protocol_version") == PROTOCOL.version
        and int(config.get("episodes", -1)) == PROTOCOL.training_episodes
        and int(config.get("total_steps", -1)) == PROTOCOL.horizon_steps
    )


def build_command(
    *,
    pipeline: Pipeline,
    level: str,
    order: list[int],
    output: Path,
    base: Path,
    python: str,
) -> list[str]:
    order_arg = ",".join(str(node) for node in order)
    common = [
        "--protocol_mode",
        "final",
        "--data_level",
        level,
        "--total_steps",
        str(PROTOCOL.horizon_steps),
        "--outage_max_s",
        str(PROTOCOL.outage_budget_s),
        "--qos_enforcement",
        "continue",
        "--seed",
        str(PROTOCOL.training_seed),
        "--eval_interval",
        "25",
        "--order",
        order_arg,
        "--output_root",
        str(base),
    ]
    if pipeline.trainer == "ca_td3":
        return [
            python,
            str(ROOT / "Train_SINR.py"),
            *common,
            "--episodes",
            str(PROTOCOL.training_episodes),
            "--gamma",
            str(PROTOCOL.gamma),
            "--algorithm",
            "td3_bc",
            "--teacher",
            "mapguide",
            "--guide_prob",
            "0.5",
            "--guide_min_prob",
            "0.5",
            "--guided_warmup_episodes",
            "400",
            "--bc_weight",
            "1.0",
            "--bc_min_weight",
            "0.25",
            "--bc_decay_episodes",
            "600",
            "--demo_fraction",
            "0.25",
            "--device",
            "cpu",
        ]
    if pipeline.trainer == "td3":
        return [
            python,
            str(ROOT / "Train_SINR.py"),
            *common,
            "--episodes",
            str(PROTOCOL.training_episodes),
            "--gamma",
            str(PROTOCOL.gamma),
            "--algorithm",
            "td3",
            "--teacher",
            "mapguide",
            "--device",
            "cpu",
        ]
    if pipeline.trainer == "d3qn":
        command = [
            python,
            str(ROOT / "Train_D3QN.py"),
            *common,
            "--episodes",
            str(PROTOCOL.training_episodes),
            "--gamma",
            str(PROTOCOL.gamma),
            "--sequence_method",
            "sa_distance" if pipeline.order_method == "sa_distance" else "sa_service",
            "--teacher",
            "mapguide",
            "--guide_prob",
            "0.5",
            "--guide_min_prob",
            "0.5",
            "--pretrain_demo_episodes",
            "40",
            "--pretrain_updates",
            "20000",
            "--n_step",
            "10",
            "--action_repeat",
            "1",
            "--device",
            "cpu",
        ]
        if pipeline.a2g_blind:
            command.append("--a2g_blind")
        return command
    if pipeline.trainer == "deterministic_mco":
        return [
            python,
            str(ROOT / "run_final_mco.py"),
            "--level",
            level,
            "--order",
            order_arg,
            "--output",
            str(output),
        ]
    raise ValueError(f"unknown trainer: {pipeline.trainer}")


def jobs_for(
    output_root: Path,
    orders,
    python: str,
    levels=LEVELS,
    pipelines=PIPELINES,
):
    jobs = []
    for pipeline in pipelines:
        for level in levels:
            output = run_dir(output_root, pipeline, level)
            order = orders[pipeline.pipeline_id][level]["order"]
            command = build_command(
                pipeline=pipeline,
                level=level,
                order=order,
                output=output,
                base=output_root / pipeline.pipeline_id,
                python=python,
            )
            jobs.append(
                {
                    "job_id": f"{pipeline.pipeline_id}/{level}",
                    "pipeline": asdict(pipeline),
                    "level": level,
                    "order": order,
                    "output": str(output),
                    "command": command,
                    "complete": _is_complete(output),
                }
            )
    return jobs


def execute_job(job):
    output = Path(job["output"])
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "stdout.log"
    started = time.time()
    environment = os.environ.copy()
    environment.update(
        {
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n$ " + " ".join(job["command"]) + "\n")
        log.flush()
        process = subprocess.run(
            job["command"],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            env=environment,
        )
    return {
        **job,
        "returncode": int(process.returncode),
        "elapsed_s": float(time.time() - started),
        "finished_at_unix": time.time(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_root", type=Path, default=ROOT / "journal_results" / "v6-e5")
    parser.add_argument("--levels", nargs="+", choices=LEVELS, default=list(LEVELS))
    parser.add_argument(
        "--pipeline",
        action="append",
        choices=tuple(pipeline.pipeline_id for pipeline in PIPELINES),
        help="run only selected pipelines; repeat to select several",
    )
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--plan_only", action="store_true")
    args = parser.parse_args()
    if args.parallel <= 0:
        raise ValueError("parallel must be positive")
    output_root = args.output_root.resolve()
    orders = solve_orders(output_root, tuple(args.levels))
    selected = tuple(
        pipeline
        for pipeline in PIPELINES
        if not args.pipeline or pipeline.pipeline_id in set(args.pipeline)
    )
    jobs = jobs_for(
        output_root,
        orders,
        args.python,
        tuple(args.levels),
        selected,
    )
    pending = [job for job in jobs if not job["complete"]]
    manifest = {
        "protocol_version": PROTOCOL.version,
        "protocol": PROTOCOL.as_dict(),
        "jobs": jobs,
        "pending_count": len(pending),
        "created_at_unix": time.time(),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "matrix_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if args.plan_only:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as executor:
        future_map = {
            executor.submit(execute_job, job): job
            for job in pending
        }
        for future in concurrent.futures.as_completed(future_map):
            result = future.result()
            results.append(result)
            print(
                json.dumps(
                    {
                        "job_id": result["job_id"],
                        "returncode": result["returncode"],
                        "elapsed_s": result["elapsed_s"],
                    }
                ),
                flush=True,
            )
            (output_root / "run_results.json").write_text(
                json.dumps(results, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
    failed = [result for result in results if result["returncode"] != 0]
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
