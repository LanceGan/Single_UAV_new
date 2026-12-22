#!/usr/bin/env python3
"""Freeze a compact, checksum-verified archive manifest for paper-v14 results."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ARCHIVE_ROOT = (
    ROOT / "journal_results" / "v14-reproducibility-manifest"
)
COMPACT_ROOT = ARCHIVE_ROOT / "compact_assets"
E5_ROOT = ROOT / "journal_results" / "e5-final-v13-all-results-v1"
E1_ROOT = ROOT / "journal_results" / "e1-fixed-priga-v13-results-v1"
E2_ROOT = ROOT / "journal_results" / "e2-ca-td3-inspection-orders-v1"
E3_ROOT = (
    ROOT
    / "journal_results"
    / "e5-v25-drm-a2g-blind-ablation-short-100ep-v1"
)
QOS_ROOT = (
    ROOT
    / "journal_results"
    / "e5-v26-drm-qos-scan-v13-1000ep-v1"
)
REPLAY_ROOT = (
    ROOT
    / "journal_results"
    / "probability-weighted-contiguous-outage-replay-v1"
)
SOURCE_COMMIT = "a5e9220"


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_record(path: Path, *, label: str | None = None) -> dict:
    return {
        "label": label or str(path.relative_to(ROOT)),
        "path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
    }


def _commit_file_record(path: str) -> dict:
    payload = subprocess.check_output(
        ["git", "show", f"{SOURCE_COMMIT}:{path}"],
        cwd=ROOT,
    )
    return {
        "source_commit": SOURCE_COMMIT,
        "repo_path": path,
        "size_bytes": len(payload),
        "git_blob_sha256": _sha256_bytes(payload),
    }


def _essential_e5_files() -> list[Path]:
    names = {
        "summary.json",
        "final_figure_manifest.json",
        "run_config.json",
        "metrics.json",
        "eval_history.json",
        "training_history.npz",
        "trajectory.npz",
        "stdout.log",
        "repair_report.json",
    }
    files = []
    for path in E5_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if "actor_eval_best" in path.name or path.name in names:
            files.append(path)
    return sorted(files)


def _copy_compact_training_assets(
    source_root: Path,
    category: str,
) -> list[Path]:
    copied = []
    names = {
        "run_config.json",
        "eval_history.json",
        "training_history.npz",
    }
    for path in source_root.rglob("*"):
        if not path.is_file():
            continue
        is_best_model = (
            "actoreval_best" in path.name
            or "actor_eval_best" in path.name
        )
        if not is_best_model and path.name not in names:
            continue
        relative = path.relative_to(source_root)
        target = COMPACT_ROOT / category / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        copied.append(target)
    summary_names = {
        "aware_vs_blind_comparison.csv",
        "aware_vs_blind_comparison.json",
        "matrix_manifest.json",
        "run_results.json",
        "scan_manifest.json",
        "scan_summary.csv",
        "scan_summary.json",
    }
    for name in sorted(summary_names):
        source = source_root / name
        if source.is_file():
            target = COMPACT_ROOT / category / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            copied.append(target)
    return copied


def main() -> None:
    COMPACT_ROOT.mkdir(parents=True, exist_ok=True)
    e5_files = _essential_e5_files()
    e3_compact = _copy_compact_training_assets(E3_ROOT, "e3_a2g")
    qos_compact = _copy_compact_training_assets(QOS_ROOT, "qos_scan")

    support_files = []
    for path in (
        E1_ROOT / "summary.json",
        E1_ROOT / "summary.csv",
        E2_ROOT / "summary.json",
        E2_ROOT / "summary.csv",
        E2_ROOT / "orders.json",
        REPLAY_ROOT / "summary" / "combined_summary.json",
        REPLAY_ROOT / "summary" / "actor_replay_e5.json",
        REPLAY_ROOT / "summary" / "actor_replay_e1.json",
        REPLAY_ROOT / "summary" / "actor_replay_e2.json",
        REPLAY_ROOT / "summary" / "actor_replay_e3_a2g.json",
        REPLAY_ROOT / "summary" / "actor_replay_qos_scan.json",
        REPLAY_ROOT / "summary" / "priga_recompute.json",
        REPLAY_ROOT / "summary" / "priga_verification.json",
        REPLAY_ROOT / "README.md",
    ):
        if path.is_file():
            support_files.append(path)

    manifest = {
        "schema_version": 1,
        "version_label": "paper-v14-frozen",
        "source_commit": SOURCE_COMMIT,
        "protocol_version": "paper-final-v12-b2-medium700-1000ep",
        "launch_profile_version": (
            "e5-official-v14-weighted-no-slowdown-d3qn-8x5"
        ),
        "training_episodes": 1000,
        "training_seed": 1,
        "source_files_at_commit": [
            _commit_file_record(path)
            for path in (
                "simulation_protocol.py",
                "final_launch_profiles.py",
                "final_sequences.py",
                "run_final_e5.py",
                "World.py",
                "evaluate_policy.py",
                "Train_SINR.py",
                "Train_D3QN.py",
                "Train_CAPUD.py",
                "training_reward.py",
            )
        ],
        "e5_essential_files": [
            _file_record(path) for path in e5_files
        ],
        "compact_training_assets_e3_a2g": [
            _file_record(path) for path in sorted(e3_compact)
        ],
        "compact_training_assets_qos_scan": [
            _file_record(path) for path in sorted(qos_compact)
        ],
        "supporting_final_summaries": [
            _file_record(path) for path in support_files
        ],
        "excluded_large_raw_directories": [
            {
                "path": str(QOS_ROOT),
                "approx_size": "6.0G",
                "retained_content": (
                    "eval_best actors, run configs, eval/training histories "
                    "and scan summaries copied to compact_assets/qos_scan"
                ),
                "excluded_content": (
                    "intermediate checkpoints, critics, TensorBoard events "
                    "and repeated trajectories"
                ),
            },
            {
                "path": str(E3_ROOT),
                "approx_size": "129M",
                "retained_content": (
                    "eval_best actors, run configs, eval/training histories "
                    "and final summary assets"
                ),
                "excluded_content": "large duplicate training intermediates",
            },
            {
                "path": str(
                    ROOT
                    / "journal_results"
                    / "e5-official-v13-a2g-upload-feasibility-v1"
                ),
                "approx_size": "1.2G",
                "retained_content": (
                    "eval_best actors and configurations consolidated in "
                    "e5-final-v13-all-results-v1"
                ),
                "excluded_content": "full training checkpoint history",
            },
        ],
        "reproduction": {
            "source_checkout": f"git checkout {SOURCE_COMMIT}",
            "v14_archive_is_frozen": (
                "Do not mutate simulation_protocol.PROTOCOL or "
                "final_launch_profiles.py when preparing v15."
            ),
            "e5_actor_replay": (
                "python run_weighted_contiguous_outage_replay.py "
                "--output-root journal_results/"
                "v14-reproduced-probability-weighted --mode actor"
            ),
            "e5_original_metrics": (
                "Use source checkout and actor/model/config/trajectory "
                "artifacts listed above."
            ),
            "test_command": "python3 -m pytest -q",
        },
    }
    (ARCHIVE_ROOT / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(ARCHIVE_ROOT / "manifest.json")
    print(
        json.dumps(
            {
                "e5_files": len(e5_files),
                "e3_compact_files": len(e3_compact),
                "qos_compact_files": len(qos_compact),
                "support_files": len(support_files),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
