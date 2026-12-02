"""Plan and execute the frozen eight-pipeline E5 comparison.

The runner is resumable: a completed run is skipped only when its final
``eval_history.json`` and ``training_history.npz`` exist and its
``run_config.json`` carries the frozen protocol.  Failed or partial runs are
never treated as successful.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np

from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
LEVELS = ("low", "medium", "high")
ORDER_CACHE_SCHEMA = "final-orders-v2"


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(Path(path).read_bytes())


def order_source_fingerprint() -> str:
    """Fingerprint every source/data input that can change cached orders."""
    digest = hashlib.sha256()
    source_paths = (
        ROOT / "run_final_e5.py",
        ROOT / "final_sequences.py",
        ROOT / "sequence_optimizers.py",
        ROOT / "simulation_protocol.py",
        ROOT / "journal" / "final_radio_maps.py",
        ROOT / "journal" / "radio_map_reader.py",
        ROOT / "results" / "datas" / "Users_8.txt",
    )
    for path in source_paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    digest.update(
        json.dumps(
            {
                key: value
                for key, value in PROTOCOL.as_dict().items()
                if key != "map_directory"
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    for name in ("RadioMap_G2A.npz", "RadioMap_A2G.npz"):
        digest.update((Path(PROTOCOL.map_directory) / name).read_bytes())
    return digest.hexdigest()


def acquire_output_lock(output_root: Path) -> Path:
    """Prevent a second queue driver from writing the same output tree."""
    output_root.mkdir(parents=True, exist_ok=True)
    lock = output_root / ".queue.lock"
    try:
        lock.mkdir()
    except FileExistsError:
        owner_path = lock / "owner.json"
        try:
            owner = json.loads(owner_path.read_text(encoding="utf-8"))
            pid = int(owner["pid"])
            os.kill(pid, 0)
        except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            pid = None
        except ProcessLookupError:
            pid = None
        if pid is not None:
            raise RuntimeError(
                f"another final-E5 queue is already running for {output_root} (pid {pid})"
            )
        shutil.rmtree(lock)
        lock.mkdir()
    (lock / "owner.json").write_text(
        json.dumps({"pid": os.getpid(), "started_at_unix": time.time()}, indent=2),
        encoding="utf-8",
    )
    return lock


def release_output_lock(lock: Path) -> None:
    owner_path = lock / "owner.json"
    try:
        owner = json.loads(owner_path.read_text(encoding="utf-8"))
        owner_pid = int(owner.get("pid", -1))
    except (FileNotFoundError, ValueError, TypeError, json.JSONDecodeError):
        owner_pid = -1
    if owner_pid == os.getpid() and lock.exists():
        shutil.rmtree(lock)


@dataclass(frozen=True)
class Pipeline:
    pipeline_id: str
    display_name: str
    order_method: str
    executor: str
    trainer: str
    a2g_blind: bool = False
    reuse_group: str | None = None
    reuse_component: str | None = None


PIPELINES = (
    Pipeline(
        "drm_ho",
        "DRM-HO",
        "priga",
        "CA-TD3",
        "ca_td3",
        reuse_group="E1",
        reuse_component="E1/ca_td3/baseline/{level}/td3_bc",
    ),
    Pipeline(
        "distance_tsp_ca_td3",
        "Distance-TSP + CA-TD3",
        "distance_tsp",
        "CA-TD3",
        "ca_td3",
        reuse_group="E3",
        reuse_component="E3/distance_tsp_visible/baseline/{level}/td3_bc",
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
        "capud_priga_ppo",
        "PRIGA + CAPUD-inspired PPO (P3 adapted)",
        "priga",
        "CAPUD-inspired PPO",
        "capud_ppo",
        reuse_group="E1",
        reuse_component="E1/capud_ppo/baseline/{level}/ppo",
    ),
    Pipeline(
        "sa_d3qn",
        "SA-D3QN",
        "sa_distance",
        "D3QN",
        "d3qn",
        a2g_blind=True,
    ),
    Pipeline(
        "wu_astar_pso",
        "Wu et al. A* + PSO",
        "wu_astar_pso",
        "Wu A*",
        "wu_astar_pso",
    ),
)
SHARED_PIPELINE_IDS = frozenset(
    {"drm_ho", "distance_tsp_ca_td3", "capud_priga_ppo"}
)


def select_pipelines(requested=(), *, include_shared=False):
    requested = set(requested)
    return tuple(
        pipeline
        for pipeline in PIPELINES
        if (
            pipeline.pipeline_id in requested
            if requested
            else include_shared
            or pipeline.pipeline_id not in SHARED_PIPELINE_IDS
        )
    )


def _final_sequence_solver(method: str) -> Callable:
    import final_sequences as seq

    mapping = {
        "priga": seq.solve_final_priga,
        "distance_tsp": seq.distance_tsp_final,
        "communication_tsp": seq.communication_tsp_final,
        "eega": seq.eega_final,
        "sa_distance": seq.sa_distance_final,
        "mco_astar_eeap_pso": seq.mco_astar_eeap_pso_final,
    }
    if method not in mapping:
        raise ValueError(f"unsupported final sequence method: {method!r}")
    return mapping[method]


def solve_orders(output_root: Path, levels=LEVELS) -> dict[str, dict[str, object]]:
    cache_path = output_root / "orders.json"
    fingerprint = order_source_fingerprint()
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            cached.get("protocol_version") == PROTOCOL.version
            and cached.get("cache_schema") == ORDER_CACHE_SCHEMA
            and cached.get("source_fingerprint") == fingerprint
        ):
            return cached["orders"]
    orders: dict[str, dict[str, object]] = {}
    for pipeline in PIPELINES:
        if pipeline.order_method == "wu_astar_pso":
            orders[pipeline.pipeline_id] = {
                level: {
                    "order": None,
                    "meta": {
                        "method": "Wu A*-PSO task order",
                        "external_solver": True,
                    },
                }
                for level in levels
            }
            continue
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
                "cache_schema": ORDER_CACHE_SCHEMA,
                "source_fingerprint": fingerprint,
                "orders": orders,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return orders


def run_dir(
    output_root: Path,
    pipeline: Pipeline,
    level: str,
    component_root: Path | None = None,
) -> Path:
    if pipeline.reuse_group is not None:
        if component_root is None:
            return (
                output_root
                / pipeline.pipeline_id
                / "baseline"
                / level
                / (
                    "ppo"
                    if pipeline.trainer == "capud_ppo"
                    else "td3_bc"
                )
            )
        if pipeline.reuse_component is None:
            raise ValueError(
                f"reused pipeline lacks a component path: "
                f"{pipeline.pipeline_id}"
            )
        relative = component_root / pipeline.reuse_component.format(level=level)
        direct = relative
        if direct.exists():
            return direct
        candidates = sorted(component_root.glob(f"*/{relative.relative_to(component_root)}"))
        existing = [path for path in candidates if path.exists()]
        if len(existing) == 1:
            return existing[0]
        if len(existing) > 1:
            raise ValueError(
                f"multiple component runs match {pipeline.pipeline_id}/{level}: "
                f"{existing}"
            )
        return direct
    if pipeline.trainer == "d3qn":
        return output_root / pipeline.pipeline_id / level / "d3qn"
    if pipeline.trainer in ("deterministic_mco", "wu_astar_pso"):
        return output_root / pipeline.pipeline_id / level
    algorithm = "td3_bc" if pipeline.trainer == "ca_td3" else "td3"
    return (
        output_root
        / pipeline.pipeline_id
        / "baseline"
        / level
        / algorithm
    )


@lru_cache(maxsize=1)
def _protocol_map_hashes() -> dict[str, str]:
    directory = Path(PROTOCOL.map_directory)
    return {
        name: _sha256_file(directory / name)
        for name in ("RadioMap_G2A.npz", "RadioMap_A2G.npz")
    }


def _float_close(value, expected) -> bool:
    try:
        return np.isclose(float(value), float(expected), rtol=0.0, atol=1e-12)
    except (TypeError, ValueError):
        return False


def _is_complete(
    run: Path,
    pipeline: Pipeline | None = None,
    level: str | None = None,
    order: list[int] | tuple[int, ...] | None = None,
    device: str | None = None,
) -> bool:
    config_path = run / "run_config.json"
    if not (
        config_path.is_file()
        and (run / "eval_history.json").is_file()
        and (run / "training_history.npz").is_file()
    ):
        return False
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        eval_payload = json.loads((run / "eval_history.json").read_text(encoding="utf-8"))
        history = np.load(run / "training_history.npz", allow_pickle=False)
    except (OSError, ValueError, json.JSONDecodeError):
        return False

    if pipeline is None or level is None:
        return False
    if order is None and pipeline.trainer != "wu_astar_pso":
        return False

    deterministic = pipeline.trainer in (
        "deterministic_mco",
        "wu_astar_pso",
    )
    expected_episodes = (
        0 if deterministic else PROTOCOL.training_episodes
    )
    expected_algorithm = {
        "ca_td3": "td3_bc",
        "td3": "td3",
        "d3qn": "d3qn",
        "capud_ppo": "ppo",
        "deterministic_mco": "mco_deterministic",
        "wu_astar_pso": "wu_astar_pso",
    }[pipeline.trainer]
    expected_variant = "baseline"
    protocol = config.get("protocol") or {}
    stored_order = config.get("order")
    if pipeline.trainer == "wu_astar_pso":
        order_ok = (
            isinstance(stored_order, list)
            and sorted(int(node) for node in stored_order)
            == list(range(1, 9))
        )
    else:
        order_ok = stored_order == list(order or ())
    common_ok = (
        config.get("protocol_mode") == "final"
        and config.get("protocol_version") == PROTOCOL.version
        and protocol.get("version") == PROTOCOL.version
        and int(config.get("episodes", -1)) == expected_episodes
        and int(config.get("total_steps", -1)) == PROTOCOL.horizon_steps
        and config.get("algorithm") == expected_algorithm
        and config.get("data_level") == level
        and order_ok
        and config.get("payloads_mb") == PROTOCOL.payloads(level).tolist()
        and int(config.get("seed", -1)) == PROTOCOL.training_seed
        and config.get("map_hashes") == _protocol_map_hashes()
        and config.get("variant", expected_variant) == expected_variant
        and config.get("qos_enforcement", "continue") == "continue"
        and config.get("qos_constraint") == "max_contiguous_outage"
        and _float_close(
            config.get("outage_max_s", protocol.get("outage_budget_s")),
            PROTOCOL.outage_budget_s,
        )
        and _float_close(config.get("dist_max"), PROTOCOL.world_speed_max)
        and _float_close(config.get("delta_t_s"), PROTOCOL.delta_t_s)
        and _float_close(protocol.get("delta_t_s"), PROTOCOL.delta_t_s)
        and int(protocol.get("horizon_steps", -1)) == PROTOCOL.horizon_steps
        and _float_close(protocol.get("speed_max_mps"), PROTOCOL.speed_max_mps)
        and _float_close(protocol.get("bandwidth_mhz"), PROTOCOL.bandwidth_mhz)
        and _float_close(protocol.get("outage_budget_s"), PROTOCOL.outage_budget_s)
        and (
            deterministic
            or pipeline.reuse_group is not None
            or config.get("device") == (device or "cpu")
        )
    )
    if not common_ok:
        return False

    if deterministic:
        training_ok = (
            int(config.get("training_episodes", -1)) == 0
            and (run / "metrics.json").is_file()
            and bool(eval_payload.get("eval_best"))
            and bool(eval_payload.get("history"))
        )
        if pipeline.trainer == "wu_astar_pso":
            training_ok = training_ok and (
                config.get("objective") == "mission"
                and config.get("planning_rate_source") == "g2a_rsrp"
                and config.get("planning_a2g") is False
                and config.get("path_frozen_before_evaluation") is True
            )
        if pipeline.trainer == "deterministic_mco":
            training_ok = training_ok and (
                config.get("planning_a2g") is False
                and config.get("path_frozen_before_evaluation") is True
            )
    else:
        required_arrays = ("episode_rewards", "episode_guided")
        if not all(key in history.files for key in required_arrays):
            return False
        rewards = np.asarray(history["episode_rewards"])
        guided = np.asarray(history["episode_guided"])
        training_ok = (
            rewards.shape == (PROTOCOL.training_episodes,)
            and guided.shape == (PROTOCOL.training_episodes,)
            and list(eval_payload.get("history", []))
            and bool(eval_payload.get("eval_best") or eval_payload.get("best"))
            and _float_close(config.get("gamma"), PROTOCOL.gamma)
            and _float_close(config.get("objective_w1"), 0.5)
            and _float_close(config.get("objective_w2"), 0.5)
            and config.get("preflight_success") is True
            and config.get("allow_preflight_failure") is False
            and config.get("preflight_allowed_failure") is False
        )
        if pipeline.trainer in ("ca_td3", "d3qn"):
            training_ok = training_ok and (
                config.get("teacher") == "mapguide"
                and _float_close(config.get("guide_prob"), 0.5)
                and _float_close(config.get("guide_min_prob"), 0.5)
            )
        if pipeline.trainer == "ca_td3":
            training_ok = training_ok and (
                _float_close(config.get("bc_weight"), 1.0)
                and _float_close(config.get("bc_min_weight"), 0.25)
                and int(config.get("bc_decay_episodes", -1)) == 600
                and _float_close(config.get("demo_fraction"), 0.25)
            )
        if pipeline.trainer == "td3":
            training_ok = training_ok and (
                _float_close(config.get("guide_prob"), 0.0)
                and _float_close(config.get("guide_min_prob"), 0.0)
            )
        if pipeline.trainer == "d3qn":
            training_ok = training_ok and (
                bool(config.get("a2g_blind")) == pipeline.a2g_blind
                and int(config.get("n_step", -1)) == 10
                and int(config.get("action_repeat", -1)) == 1
                and int(config.get("pretrain_demo_episodes", -1)) == 40
                and int(config.get("pretrain_updates", -1)) == 20000
            )
        if pipeline.trainer == "capud_ppo":
            training_ok = training_ok and (
                config.get("method") == "capud_ppo"
                and config.get("capud_inspired") is True
                and isinstance(config.get("capud_adaptation"), dict)
                and bool(config.get("a2g_blind", False)) is False
                and config.get("teacher") == "none"
                and _float_close(config.get("guide_prob"), 0.0)
                and _float_close(config.get("guide_min_prob"), 0.0)
            )
    return bool(training_ok)


def build_command(
    *,
    pipeline: Pipeline,
    level: str,
    order: list[int] | None,
    output: Path,
    base: Path,
    python: str,
    device: str = "cpu",
) -> list[str]:
    if pipeline.trainer == "wu_astar_pso":
        return [
            python,
            str(ROOT / "run_wu_astar_pso.py"),
            "--level",
            level,
            "--objective",
            "mission",
            "--planning_rate_source",
            "g2a_rsrp",
            "--output_root",
            str(base),
        ]
    if order is None:
        raise ValueError(f"{pipeline.pipeline_id} requires a frozen order")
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
            device,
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
            device,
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
            device,
        ]
        if pipeline.a2g_blind:
            command.append("--a2g_blind")
        return command
    if pipeline.trainer == "capud_ppo":
        return [
            python,
            str(ROOT / "Train_CAPUD.py"),
            *common,
            "--episodes",
            str(PROTOCOL.training_episodes),
            "--gamma",
            str(PROTOCOL.gamma),
            "--teacher",
            "none",
            "--variant",
            "baseline",
            "--device",
            device,
        ]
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
    device="cpu",
    component_root: Path | None = None,
):
    jobs = []
    for pipeline in pipelines:
        for level in levels:
            output = run_dir(
                output_root, pipeline, level, component_root
            )
            order_entry = orders[pipeline.pipeline_id][level]
            order = order_entry["order"]
            if order is not None:
                order = [int(node) for node in order]
            command = (
                []
                if pipeline.reuse_group is not None
                else build_command(
                    pipeline=pipeline,
                    level=level,
                    order=order,
                    output=output,
                    base=output_root / pipeline.pipeline_id,
                    python=python,
                    device=device,
                )
            )
            jobs.append(
                {
                    "job_id": f"{pipeline.pipeline_id}/{level}",
                    "pipeline": asdict(pipeline),
                    "level": level,
                    "order": order,
                    "output": str(output),
                    "command": command,
                    "complete": _is_complete(
                        output, pipeline, level, order, device
                    ),
                    "device": device,
                    "reuse_group": pipeline.reuse_group,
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
    pipeline = Pipeline(**job["pipeline"])
    completed = _is_complete(
        output,
        pipeline,
        job["level"],
        job["order"],
        job.get("device", "cpu"),
    )
    return {
        **job,
        "returncode": int(process.returncode),
        "completed": bool(completed),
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
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "mps"),
        default="cpu",
    )
    parser.add_argument("--plan_only", action="store_true")
    parser.add_argument(
        "--include-shared",
        action="store_true",
        help=(
            "Include DRM-HO and Distance-TSP shared jobs; by default the E5 "
            "runner executes only the additional learning pipelines and MCO."
        ),
    )
    parser.add_argument(
        "--component-root",
        type=Path,
        default=None,
        help="Component matrix root used to validate shared E1/E3 runs.",
    )
    parser.add_argument(
        "--allow_partial_restart",
        action="store_true",
        help="Reuse incomplete output directories after manual inspection.",
    )
    args = parser.parse_args()
    if args.parallel <= 0:
        raise ValueError("parallel must be positive")
    if args.device == "cuda" and args.parallel > 3:
        raise ValueError(
            "the 6 GB CUDA worker is limited to three concurrent training jobs"
        )
    output_root = args.output_root.resolve()
    orders = solve_orders(output_root, tuple(args.levels))
    selected = select_pipelines(
        args.pipeline or (),
        include_shared=args.include_shared,
    )
    component_root = (
        args.component_root.resolve()
        if args.component_root is not None
        else None
    )
    if (
        any(pipeline.reuse_group is not None for pipeline in selected)
        and component_root is None
    ):
        raise ValueError(
            "--component-root is required when validating DRM-HO or "
            "Distance-TSP shared pipelines"
        )
    jobs = jobs_for(
        output_root,
        orders,
        args.python,
        tuple(args.levels),
        selected,
        args.device,
        component_root,
    )
    pending = [job for job in jobs if not job["complete"]]
    manifest = {
        "protocol_version": PROTOCOL.version,
        "protocol": PROTOCOL.as_dict(),
        "order_cache_schema": ORDER_CACHE_SCHEMA,
        "order_source_fingerprint": order_source_fingerprint(),
        "device": args.device,
        "component_root": str(component_root) if component_root else None,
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
    missing_reused = [
        job["job_id"]
        for job in pending
        if job.get("reuse_group") is not None
    ]
    if missing_reused:
        raise FileNotFoundError(
            "shared E1/E3 runs are incomplete or missing: "
            + ", ".join(missing_reused)
        )
    if not args.allow_partial_restart:
        partial = [
            str(Path(job["output"]))
            for job in pending
            if Path(job["output"]).exists()
            and any(Path(job["output"]).iterdir())
        ]
        if partial:
            raise RuntimeError(
                "incomplete final-E5 directories already exist; archive or "
                f"inspect them first: {partial}"
            )
    results = []
    lock = acquire_output_lock(output_root)
    try:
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
    finally:
        release_output_lock(lock)
    failed = [result for result in results if not result["completed"]]
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
