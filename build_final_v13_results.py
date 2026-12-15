"""Build a normalized deterministic eval-best result bundle for final figures."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import shutil
from pathlib import Path

import numpy as np

from evaluate_d3qn import evaluate_checkpoint as evaluate_d3qn
from evaluate_d3qn import load_d3qn_run_context
from evaluate_policy import evaluate_checkpoint as evaluate_continuous
from evaluate_policy import load_run_context


LEVELS = ("low", "medium", "high")
METHODS = {
    "drm_ho": "DRM-HO",
    "distance_tsp_ca_td3": "Distance-TSP + CA-TD3",
    "eega_td3": "EEGA + TD3",
    "capud_g2a_tsp_ppo": "CAPUD-inspired PPO",
    "sa_d3qn": "SA-D3QN",
}


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _best(history: dict) -> dict:
    return history.get("eval_best") or history.get("best") or {}


def _assert_replay_matches(report: dict, expected: dict) -> None:
    checks = (
        ("task_time_s", 1.0),
        ("transmission_delay_s", 1.0),
        ("uploaded_mb", 1e-6),
        ("outage_time_s", 1.0),
        ("visited_inspection_points", 0.0),
    )
    for key, tolerance in checks:
        actual = float(report[key])
        target = float(expected[key])
        if abs(actual - target) > tolerance:
            raise RuntimeError(
                f"eval-best replay mismatch for {key}: {actual} != {target}"
            )


def _copy_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def build(
    *,
    win1_root: Path,
    win2_root: Path,
    output_root: Path,
) -> None:
    win1_results = (
        win1_root
        / "journal_results"
        / "e5-official-v13-a2g-upload-feasibility-v1"
    )
    win1_actors = win1_root / "sync_bundles" / "win1_e5_v13_a2g_upload"
    win2_results = win2_root / "sync_bundles" / "e5-official-v13-a2g-upload-feasibility-v1" / "win2-final"
    local_results = (
        Path(__file__).resolve().parent
        / "journal_results"
        / "e5-official-v13-a2g-upload-feasibility-v1"
    )

    runs: dict[tuple[str, str], tuple[Path, Path]] = {}
    for level in LEVELS:
        runs[("drm_ho", level)] = (
            local_results / "drm_ho" / "baseline" / level / "td3_bc",
            local_results
            / "drm_ho"
            / "baseline"
            / level
            / "td3_bc"
            / "models"
            / "td3_bc_td3_actoreval_best.pth",
        )
        runs[("capud_g2a_tsp_ppo", level)] = (
            win1_results / "capud_g2a_tsp_ppo" / "baseline" / level / "ppo",
            win1_actors / f"capud_{level}_ppo_ppo_actoreval_best.pth",
        )
        runs[("sa_d3qn", level)] = (
            win1_results / "sa_d3qn" / level / "d3qn",
            win1_actors
            / (
                f"sa_d3qn_{level}_d3qn_episode_"
                f"{ {'low': '50', 'medium': '750', 'high': '25'}[level] }"
                ".pt"
            ),
        )
        runs[("distance_tsp_ca_td3", level)] = (
            win2_results / f"distance_tsp_ca_td3-{level}",
            win2_results / f"distance_tsp_ca_td3-{level}" / "actor_eval_best.pth",
        )
        runs[("eega_td3", level)] = (
            win2_results / f"eega_td3-{level}",
            win2_results / f"eega_td3-{level}" / "actor_eval_best.pth",
        )

    output_root.mkdir(parents=True, exist_ok=False)
    records = []
    for (method, level), (source, actor) in runs.items():
        print(f"building {method}/{level}", flush=True)
        if not (source / "run_config.json").is_file():
            raise FileNotFoundError(source / "run_config.json")
        if not (source / "eval_history.json").is_file():
            raise FileNotFoundError(source / "eval_history.json")
        if not actor.is_file():
            raise FileNotFoundError(actor)
        target = output_root / method / level
        target.mkdir(parents=True, exist_ok=True)
        _copy_file(source / "run_config.json", target / "run_config.json")
        _copy_file(source / "eval_history.json", target / "eval_history.json")
        for optional in ("training_history.npz", "stdout.log"):
            if (source / optional).is_file():
                _copy_file(source / optional, target / optional)
        actor_target = target / f"actor_eval_best{actor.suffix}"
        _copy_file(actor, actor_target)

        history = _json(source / "eval_history.json")
        expected = _best(history)
        context = (
            load_d3qn_run_context(source)
            if method == "sa_d3qn"
            else load_run_context(source)
        )
        evaluator = evaluate_d3qn if method == "sa_d3qn" else evaluate_continuous
        with contextlib.redirect_stdout(io.StringIO()):
            report, trace = evaluator(context, actor)
        _assert_replay_matches(report, expected)

        report.update(
            {
                "method_id": method,
                "method": METHODS[method],
                "level": level,
                "eval_best_episode": expected.get("episode"),
                "actor_source": str(actor.resolve()),
                "actor_sha256": _sha256(actor),
                "run_config_source": str((source / "run_config.json").resolve()),
                "eval_history_source": str((source / "eval_history.json").resolve()),
                "deterministic_eval_best_replay": True,
                "source_eval_best_metrics": {
                    key: expected.get(key)
                    for key in (
                        "task_time_s",
                        "transmission_delay_s",
                        "uploaded_mb",
                        "outage_time_s",
                        "visited_inspection_points",
                    )
                },
            }
        )
        (target / "metrics.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        np.savez_compressed(target / "trajectory.npz", **trace)
        records.append(
            {
                "method_id": method,
                "method": METHODS[method],
                "level": level,
                "eval_best_episode": report["eval_best_episode"],
                "mission_complete": bool(report["mission_complete"]),
                "qos_feasible": bool(report["qos_feasible"]),
                "visited_inspection_points": int(
                    report["visited_inspection_points"]
                ),
                "uploaded_mb": float(report["uploaded_mb"]),
                "task_time_s": float(report["task_time_s"]),
                "transmission_delay_s": float(report["transmission_delay_s"]),
                "cmax_s": float(report["outage_time_s"]),
                "boundary_violations": int(report["boundary_violations"]),
                "actor_sha256": report["actor_sha256"],
                    "trajectory_available": True,
            }
        )

    (output_root / "summary.json").write_text(
        json.dumps(
            {
                "schema": "e5-final-v13-normalized-results-v1",
                "selection_rule": "eval_best, or legacy best for D3QN",
                "records": records,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--win1-root", type=Path, required=True)
    parser.add_argument("--win2-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    build(
        win1_root=args.win1_root.resolve(),
        win2_root=args.win2_root.resolve(),
        output_root=args.output_root.resolve(),
    )


if __name__ == "__main__":
    main()
