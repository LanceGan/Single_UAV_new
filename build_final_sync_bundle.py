"""Build provenance-preserving sync bundles for completed final-v6 actors."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from evaluate_d3qn import d3qn_checkpoint_paths, load_d3qn_run_context
from evaluate_policy import (
    checkpoint_paths,
    load_run_context,
    validate_final_run_config,
)
from final_launch_profiles import (
    PROFILE_VERSION,
    get_profile_for_algorithm,
    profile_metadata,
    run_config_matches_profile,
)
from simulation_protocol import PROTOCOL
from training_config import ALGORITHMS


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = ROOT / "sync_bundles" / PROFILE_VERSION


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(payload) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def git_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
    ).strip()


def safe_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "__", str(value).strip())
    return cleaned.strip("._") or "run"


def default_run_id(run_dir: Path, machine: str) -> str:
    run_dir = run_dir.resolve()
    try:
        relative = run_dir.relative_to(ROOT)
    except ValueError:
        group_names = {"E1", "E2", "E3", "E4A", "E4B", "E5"}
        group_index = next(
            (
                index
                for index in range(len(run_dir.parts) - 1, -1, -1)
                if run_dir.parts[index] in group_names
            ),
            None,
        )
        relative = (
            Path(*run_dir.parts[group_index:])
            if group_index is not None
            else Path(run_dir.name)
        )
    ignored = {"journal_results", "final-v6", machine, "baseline", "models"}
    parts = [part for part in relative.parts if part not in ignored]
    return safe_component("__".join(parts))


def _load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _actor_path(config: dict, run_dir: Path) -> Path:
    algorithm = str(config["algorithm"])
    episodes = int(config["episodes"])
    if algorithm == "d3qn":
        paths = d3qn_checkpoint_paths(run_dir)
    elif algorithm in ALGORITHMS:
        paths = checkpoint_paths(run_dir, algorithm, episodes)
    else:
        raise ValueError(f"algorithm {algorithm!r} does not expose a syncable actor")
    actor = paths.get("eval_best")
    if actor is None or not actor.is_file():
        raise FileNotFoundError(
            f"eval_best actor is missing for {algorithm!r} in {run_dir}"
        )
    return actor


def _training_history(run_dir: Path, config: dict) -> Path:
    path = run_dir / "training_history.npz"
    if not path.is_file():
        raise FileNotFoundError(f"training_history.npz missing in {run_dir}")
    with np.load(path, allow_pickle=False) as history:
        if "episode_rewards" not in history.files:
            raise ValueError("training_history.npz is missing episode_rewards")
        rewards = np.asarray(history["episode_rewards"])
    expected = int(config["episodes"])
    if rewards.shape != (expected,):
        raise ValueError(
            f"training history has shape {rewards.shape}, expected ({expected},)"
        )
    return path


def _eval_best(run_dir: Path) -> dict:
    path = run_dir / "eval_history.json"
    if not path.is_file():
        raise FileNotFoundError(f"eval_history.json missing in {run_dir}")
    payload = _load_json(path)
    best = payload.get("eval_best") or payload.get("best")
    if not isinstance(best, dict) or not best:
        raise ValueError("eval_history.json does not contain eval_best")
    return best


def _stdout_path(run_dir: Path) -> Path | None:
    for candidate in (run_dir / "stdout.log", run_dir / "logs" / "stdout.log"):
        if candidate.is_file():
            return candidate
    return None


def inspect_run(run_dir: Path, machine: str):
    run_dir = Path(run_dir).resolve()
    config_path = run_dir / "run_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"run_config.json missing in {run_dir}")
    config = _load_json(config_path)
    if config.get("protocol_mode") != "final":
        raise ValueError(f"run is not final-v6: {run_dir}")
    validate_final_run_config(config)
    if config.get("preflight_success") is not True:
        raise ValueError(f"run does not have a successful full-mission preflight: {run_dir}")
    if bool(config.get("preflight_allowed_failure", False)):
        raise ValueError(f"run explicitly allowed an infeasible preflight: {run_dir}")
    profile = get_profile_for_algorithm(config.get("algorithm"))
    if not run_config_matches_profile(config, profile):
        raise ValueError(
            f"run does not match frozen launch profile {profile.name!r}: {run_dir}"
        )
    if config.get("algorithm") == "d3qn":
        load_d3qn_run_context(run_dir)
    else:
        load_run_context(run_dir)
    actor = _actor_path(config, run_dir)
    training_history = _training_history(run_dir, config)
    best = _eval_best(run_dir)
    run_id = default_run_id(run_dir, machine)
    task_time = best.get("task_time_s")
    transmission_delay = best.get("transmission_delay_s")
    mission_complete = bool(
        best.get("mission_complete", best.get("success", False))
    )
    qos_feasible = bool(
        best.get("qos_feasible", best.get("success", False))
    )
    objective = (
        float(task_time) + float(transmission_delay)
        if mission_complete
        and task_time is not None
        and transmission_delay is not None
        else None
    )
    actor_stat = actor.stat()
    launch_profile = profile_metadata(profile)
    return {
        "run_id": run_id,
        "run_dir": run_dir,
        "config": config,
        "config_sha256": canonical_sha256(config),
        "launch_profile": launch_profile,
        "launch_profile_sha256": canonical_sha256(launch_profile),
        "actor": actor,
        "actor_sha256": sha256_file(actor),
        "actor_size_bytes": int(actor_stat.st_size),
        "actor_mtime_ns": int(actor_stat.st_mtime_ns),
        "training_history": training_history,
        "eval_best": best,
        "eval_best_episode": int(best["episode"]) if best.get("episode") is not None else None,
        "metrics": {
            "task_time_s": task_time,
            "transmission_delay_s": transmission_delay,
            "objective_s": objective,
            "max_contiguous_outage_s": best.get(
                "max_continuous_outage_s",
                best.get("outage_time_s"),
            ),
            "cumulative_outage_integral_s": best.get(
                "cumulative_probability_integral_s",
                best.get("total_outage_time_s"),
            ),
            "visited_inspection_points": best.get("visited_inspection_points"),
            "expected_inspection_points": best.get(
                "expected_inspection_points",
                len(config["order"]),
            ),
            "uploaded_mb": best.get("uploaded_mb"),
            "expected_upload_mb": best.get(
                "expected_upload_mb",
                float(np.sum(config["payloads_mb"])),
            ),
            "mission_complete": mission_complete,
            "qos_feasible": qos_feasible,
            "constraint_satisfied": bool(
                best.get("constraint_satisfied", qos_feasible)
            ),
            "termination_reason": best.get("termination_reason"),
        },
        "stdout": _stdout_path(run_dir),
    }


def build_manifest(record, machine: str) -> dict:
    config = record["config"]
    actor = record["actor"]
    stdout = record["stdout"]
    return {
        "schema": "final-sync-manifest-v1",
        "generated_at_unix": time.time(),
        "protocol_version": PROTOCOL.version,
        "machine": machine,
        "device": config.get("device"),
        "seed": int(config["seed"]),
        "launch_profile_version": PROFILE_VERSION,
        "launch_profile": record["launch_profile"],
        "launch_profile_sha256": record["launch_profile_sha256"],
        "run_id": record["run_id"],
        "method": {
            "algorithm": config["algorithm"],
            "base_agent": config.get("base_agent"),
            "method": config.get("method"),
            "method_display_name": config.get("method_display_name"),
            "capud_inspired": config.get("capud_inspired"),
            "sequence_method": config.get("sequence_method"),
            "sequence_selector": config.get("sequence_selector"),
            "teacher": config.get("teacher"),
            "guide_prob": config.get("guide_prob"),
            "guide_min_prob": config.get("guide_min_prob"),
            "objective_w1": config.get("objective_w1"),
            "objective_w2": config.get("objective_w2"),
            "outage_max_s": config.get("outage_max_s"),
        },
        "data_level": config["data_level"],
        "inspection_order": list(config["order"]),
        "payloads_mb": list(config["payloads_mb"]),
        "config_sha256": record["config_sha256"],
        "map_hashes": dict(config["map_hashes"]),
        "actor": {
            "source_path": str(actor.resolve()),
            "bundle_path": "actor_eval_best.pth",
            "source_sha256": record["actor_sha256"],
            "bundle_sha256": record["actor_sha256"],
            "size_bytes": record["actor_size_bytes"],
            "mtime_ns": record["actor_mtime_ns"],
            "eval_best_episode": record["eval_best_episode"],
        },
        "training_episodes": int(config["episodes"]),
        "metrics": record["metrics"],
        "source": {
            "run_dir": str(record["run_dir"]),
            "run_config": str(record["run_dir"] / "run_config.json"),
            "eval_history": str(record["run_dir"] / "eval_history.json"),
            "training_history": str(record["training_history"]),
            "stdout": str(stdout) if stdout is not None else None,
        },
        "source_commit": git_commit(),
    }


def _write_bundle(record, output_root: Path, machine: str, copy_artifacts: bool):
    target = Path(output_root) / safe_component(machine) / record["run_id"]
    manifest = build_manifest(record, machine)
    actor_target = target / "actor_eval_best.pth"
    manifest_path = target / "MANIFEST.json"
    if target.exists():
        if not (actor_target.is_file() and manifest_path.is_file()):
            raise FileExistsError(f"incomplete existing bundle: {target}")
        existing = _load_json(manifest_path)
        if (
            existing.get("actor", {}).get("bundle_sha256")
            != record["actor_sha256"]
            or existing.get("config_sha256") != record["config_sha256"]
        ):
            raise FileExistsError(
                f"bundle already exists with different content: {target}"
            )
        return target, False

    target.mkdir(parents=True, exist_ok=False)
    shutil.copy2(record["actor"], actor_target)
    if sha256_file(actor_target) != record["actor_sha256"]:
        raise RuntimeError(f"actor copy hash mismatch for {actor_target}")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if copy_artifacts:
        source_dir = target / "source"
        source_dir.mkdir()
        for source, name in (
            (record["run_dir"] / "run_config.json", "run_config.json"),
            (record["run_dir"] / "eval_history.json", "eval_history.json"),
            (record["training_history"], "training_history.npz"),
        ):
            shutil.copy2(source, source_dir / name)
    return target, True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--machine", required=True)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--copy-artifacts", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    machine = safe_component(args.machine)
    records = [inspect_run(path, machine) for path in args.run]
    if args.dry_run:
        print(
            json.dumps(
                {
                    "machine": machine,
                    "runs": [
                        {
                            "run_id": record["run_id"],
                            "source": str(record["run_dir"]),
                            "actor": str(record["actor"]),
                            "actor_sha256": record["actor_sha256"],
                            "config_sha256": record["config_sha256"],
                            "launch_profile_version": PROFILE_VERSION,
                            "launch_profile_sha256": record[
                                "launch_profile_sha256"
                            ],
                        }
                        for record in records
                    ],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    output_root = args.output_root.resolve()
    results = []
    for record in records:
        target, created = _write_bundle(
            record,
            output_root,
            machine,
            args.copy_artifacts,
        )
        results.append(
            {
                "run_id": record["run_id"],
                "bundle": str(target),
                "created": created,
                "actor_sha256": record["actor_sha256"],
            }
        )
    print(json.dumps({"machine": machine, "bundles": results}, indent=2))


if __name__ == "__main__":
    main()
