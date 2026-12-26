#!/usr/bin/env python3
"""Assemble the E3 ablation from current E2E visible and v14 blind results.

This script performs no training and no policy replay.  It copies the exact
three DRM-HO trajectories/metrics used by the current v15 E2E table as the
A2G-visible arm, and the original v14 100-episode A2G-blind eval-best results as
the blind arm.  It normalizes only trajectory key names needed by the common
plotting utilities; the original E2E trajectory is retained alongside it.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
LEVELS = ("low", "medium", "high")
DEFAULT_OUTPUT = (
    ROOT
    / "journal_results"
    / "e3-a2g-ablation-e2e-visible-v14-blind-v1"
)
DEFAULT_VISIBLE_ROOT = (
    ROOT
    / "journal_results"
    / "e1-fixed-priga-v15-evalbest-replay-v1"
    / "ca_td3"
)
DEFAULT_E2E_SUMMARY = (
    ROOT
    / "journal_results"
    / "e5-official-v15-e2e-v14-baseline-orders-v1"
    / "summary.json"
)
DEFAULT_BLIND_ROOT = (
    ROOT
    / "journal_results"
    / "e5-v25-drm-a2g-blind-ablation-short-100ep-v1"
    / "blind_eval_best_trajectories"
)
DEFAULT_BLIND_RAW_ROOT = (
    ROOT
    / "journal_results"
    / "v14-reproducibility-manifest"
    / "compact_assets"
    / "e3_a2g"
    / "drm_ho_a2g_blind"
    / "baseline"
)
REQUIRED_PROTOCOL_VERSION = (
    "paper-final-v13-relative-high-exploration-3000ep-seed1"
)
EXPECTED_VISIBLE = {
    "low": {
        "task_time_s": 542.3000000000001,
        "transmission_delay_s": 108.60000000000001,
        "outage_time_s": 2.447276010517117,
        "mean_upload_rate_mb_s": 2.7740722520180543,
        "eval_best_episode": 750,
        "lookahead_enabled": True,
        "lookahead_label": "On",
    },
    "medium": {
        "task_time_s": 653.6,
        "transmission_delay_s": 257.8,
        "outage_time_s": 4.172337203058755,
        "mean_upload_rate_mb_s": 2.7192921117942914,
        "eval_best_episode": 1150,
        "lookahead_enabled": True,
        "lookahead_label": "On",
    },
    "high": {
        "task_time_s": 624.4000000000001,
        "transmission_delay_s": 369.90000000000003,
        "outage_time_s": 3.9303422721874504,
        "mean_upload_rate_mb_s": 2.7061289756152593,
        "eval_best_episode": 600,
        "lookahead_enabled": False,
        "lookahead_label": "Off",
    },
}
EXPECTED_BLIND = {
    "low": {
        "task_time_s": 590.8000000000001,
        "transmission_delay_s": 114.30000000000001,
        "outage_time_s": 4.999999999999998,
        "mean_upload_rate_mb_s": 2.633810122242476,
        "eval_best_episode": 75,
        "actor_sha256": (
            "7d6636d9f3df0c9df64b003d5cef5abeddf07a47610218d4a74fa60e4a044a54"
        ),
    },
    "medium": {
        "task_time_s": 527.2,
        "transmission_delay_s": 258.5,
        "outage_time_s": 5.799999999999995,
        "mean_upload_rate_mb_s": 2.7118243375752527,
        "eval_best_episode": 75,
        "actor_sha256": (
            "1476ca8edf187b82ba91d225f663ad1b355958be390b7e2507b52a15a95351c4"
        ),
    },
    "high": {
        "task_time_s": 357.3,
        "transmission_delay_s": 225.10000000000002,
        "outage_time_s": 8.699999999999985,
        "mean_upload_rate_mb_s": 2.67944463990541,
        "eval_best_episode": 50,
        "actor_sha256": (
            "cfe8f95e08677e73a9e65d98fc1745dc021e6d22c8d10bda355d9e9e456b2b1f"
        ),
    },
}


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_close(name: str, actual: float, expected: float) -> None:
    if not np.isclose(float(actual), float(expected), rtol=0.0, atol=5e-7):
        raise ValueError(f"{name} mismatch: {actual} != {expected}")


def _normalized_e2e_trajectory(source: Path, target: Path) -> dict:
    """Copy E2E arrays and add aliases consumed by the common plotter."""
    original_sha = _sha256(source)
    with np.load(source, allow_pickle=False) as payload:
        arrays = {
            key: np.asarray(payload[key])
            for key in payload.files
        }
    arrays_added = []
    if "positions_m" in arrays:
        positions_world = (
            np.asarray(arrays["positions_m"], dtype=float) / 100.0
        )
    else:
        positions_world = np.asarray(arrays["positions"], dtype=float)
    arrays["positions_world"] = positions_world
    arrays_added.append("positions_world")
    current_outage = np.asarray(
        arrays["current_contiguous_outage_s"], dtype=float
    )
    if "outage_s" not in arrays:
        arrays["outage_s"] = np.maximum.accumulate(current_outage)
        arrays_added.append("outage_s")
    np.savez_compressed(target, **arrays)
    return {
        "source_trajectory_sha256": original_sha,
        "normalized_trajectory_sha256": _sha256(target),
        "arrays_added": arrays_added,
        "normalization": (
            "positions_world = positions_m / 100 when positions_m is present, "
            "otherwise the existing world-coordinate positions array is kept; "
            "outage_s is added only when absent"
        ),
    }


def _run_config_order(run_config: dict) -> list[int]:
    order = [int(value) for value in run_config["order"]]
    if sorted(order) != list(range(1, 9)):
        raise ValueError(f"invalid inspection order: {order}")
    return order


def _rate_stats(path: Path) -> tuple[float, float]:
    with np.load(path, allow_pickle=False) as payload:
        rates = np.asarray(payload["data_rate_mb_s"], dtype=float)
    if rates.ndim != 1 or rates.size == 0 or not np.all(np.isfinite(rates)):
        raise ValueError(f"invalid data_rate_mb_s in {path}")
    return float(np.mean(rates)), float(np.max(rates))


def _validate_trace(metrics: dict, trajectory: Path, label: str) -> None:
    with np.load(trajectory, allow_pickle=False) as payload:
        time_s = np.asarray(payload["time_s"], dtype=float)
        current = np.asarray(
            payload["current_contiguous_outage_s"], dtype=float
        )
    _assert_close(
        f"{label}/trajectory_final_time",
        float(time_s[-1]),
        float(metrics["task_time_s"]),
    )
    _assert_close(
        f"{label}/trajectory_peak_outage",
        float(np.max(current)),
        float(metrics["outage_time_s"]),
    )


def _copy_visible(
    level: str,
    *,
    visible_root: Path,
    e2e_records: dict[str, dict],
    output_root: Path,
) -> dict:
    source = visible_root / level
    target = output_root / "visible" / level
    target.mkdir(parents=True, exist_ok=True)
    for name in ("metrics.json", "run_config.json"):
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)
        shutil.copy2(source / name, target / name)
    source_trajectory = source / "trajectory.npz"
    if not source_trajectory.is_file():
        raise FileNotFoundError(source_trajectory)
    shutil.copy2(
        source_trajectory,
        target / "source_trajectory_e2e.npz",
    )
    normalization = _normalized_e2e_trajectory(
        source_trajectory,
        target / "trajectory.npz",
    )

    metrics = _load_json(target / "metrics.json")
    expected = EXPECTED_VISIBLE[level]
    for key in (
        "task_time_s",
        "transmission_delay_s",
        "outage_time_s",
        "mean_upload_rate_mb_s",
    ):
        _assert_close(
            f"visible/{level}/{key}",
            metrics[key],
            expected[key],
        )
    run_config = _load_json(target / "run_config.json")
    raw_lookahead_enabled = run_config.get("lookahead_enabled")
    effective_lookahead_enabled = (
        True
        if raw_lookahead_enabled is None
        and run_config.get("variant") == "paper_lookahead"
        else bool(raw_lookahead_enabled)
    )
    if effective_lookahead_enabled is not expected["lookahead_enabled"]:
        raise ValueError(
            f"visible/{level} Lookahead mode mismatch: "
            f"{effective_lookahead_enabled} != "
            f"{expected['lookahead_enabled']}"
        )
    summary_record = e2e_records[level]
    for key in ("task_time_s", "transmission_delay_s"):
        _assert_close(
            f"visible/{level}/e2e-summary-{key}",
            summary_record[key],
            expected[key],
        )
    _validate_trace(metrics, target / "trajectory.npz", f"visible/{level}")

    provenance = {
        "arm": "A2G-visible",
        "level": level,
        "model_origin": (
            "current v15 E2E DRM-HO "
            f"Lookahead-{expected['lookahead_label']} eval_best"
        ),
        "source_experiment": (
            "e5-official-v15-e2e-v14-baseline-orders-v1"
        ),
        "source_directory": str(source.resolve()),
        "source_metrics_sha256": _sha256(target / "metrics.json"),
        "source_run_config_sha256": _sha256(target / "run_config.json"),
        **normalization,
        "lookahead_mode": expected["lookahead_label"],
        "effective_lookahead_enabled": effective_lookahead_enabled,
        "raw_run_config_lookahead_enabled": raw_lookahead_enabled,
        "training_episodes": int(run_config.get("episodes", 3000)),
        "eval_best_episode": int(expected["eval_best_episode"]),
        "source_actor_description": summary_record.get("source"),
        "retraining_performed": False,
        "assembly_replayed_policy": False,
        "source_is_eval_best_deterministic_evaluation": True,
        "protocol_version": PROTOCOL.version,
    }
    _write_json(target / "provenance.json", provenance)
    return {"metrics": metrics, "provenance": provenance, "target": target}


def _copy_blind(
    level: str,
    *,
    blind_root: Path,
    blind_raw_root: Path | None,
    output_root: Path,
) -> dict:
    source = blind_root / level
    target = output_root / "blind" / level
    target.mkdir(parents=True, exist_ok=True)
    for name in ("metrics.json", "trajectory.npz"):
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)
        shutil.copy2(source / name, target / name)
    if (source / "provenance.json").is_file():
        shutil.copy2(
            source / "provenance.json",
            target / "upstream_e3_provenance.json",
        )

    metrics = _load_json(target / "metrics.json")
    expected = EXPECTED_BLIND[level]
    for key in (
        "task_time_s",
        "transmission_delay_s",
        "outage_time_s",
        "mean_upload_rate_mb_s",
    ):
        _assert_close(
            f"blind/{level}/{key}",
            metrics[key],
            expected[key],
        )
    _validate_trace(metrics, target / "trajectory.npz", f"blind/{level}")

    raw_run = (
        None
        if blind_raw_root is None
        else (blind_raw_root / level / "td3_bc")
    )
    source_actor = None
    if raw_run is not None and raw_run.is_dir():
        for source_name, target_name in (
            ("run_config.json", "run_config.json"),
            ("eval_history.json", "eval_history.json"),
        ):
            if (raw_run / source_name).is_file():
                shutil.copy2(
                    raw_run / source_name,
                    target / target_name,
                )
        history = _load_json(raw_run / "eval_history.json")
        eval_best = history.get("eval_best") or {}
        if int(eval_best["episode"]) != expected["eval_best_episode"]:
            raise ValueError(f"blind/{level} eval_best episode mismatch")
        source_actor = (
            raw_run
            / "models"
            / "td3_bc_td3_actoreval_best.pth"
        )
        if (
            source_actor.is_file()
            and _sha256(source_actor) != expected["actor_sha256"]
        ):
            raise ValueError(f"blind/{level} actor hash mismatch")

    upstream = (
        _load_json(target / "upstream_e3_provenance.json")
        if (target / "upstream_e3_provenance.json").is_file()
        else {}
    )
    source_config = (
        _load_json(target / "run_config.json")
        if (target / "run_config.json").is_file()
        else {}
    )
    provenance = {
        "arm": "A2G-blind",
        "level": level,
        "model_origin": "v14 archived 100-episode A2G-blind eval_best",
        "source_experiment": (
            "e5-v25-drm-a2g-blind-ablation-short-100ep-v1"
        ),
        "source_directory": str(source.resolve()),
        "source_metrics_sha256": _sha256(target / "metrics.json"),
        "source_trajectory_sha256": _sha256(target / "trajectory.npz"),
        "eval_best_episode": expected["eval_best_episode"],
        "source_actor": (
            None if source_actor is None else str(source_actor.resolve())
        ),
        "source_actor_sha256": expected["actor_sha256"],
        "upstream_provenance": upstream,
        "retraining_performed": False,
        "assembly_replayed_policy": False,
        "source_is_eval_best_deterministic_evaluation": True,
        "protocol_version": source_config.get("protocol_version"),
        "evaluation_asset_protocol": PROTOCOL.version,
    }
    _write_json(target / "provenance.json", provenance)
    return {"metrics": metrics, "provenance": provenance, "target": target}


def _summary_record(arm: str, level: str, entry: dict) -> dict:
    metrics = entry["metrics"]
    target: Path = entry["target"]
    provenance = entry["provenance"]
    run_config_path = target / "run_config.json"
    if run_config_path.is_file():
        order = _run_config_order(_load_json(run_config_path))
    else:
        order = [int(value) for value in metrics["inspection_order"]]
    completed = bool(metrics["mission_complete"])
    qos_feasible = bool(metrics["qos_feasible"])
    mean_all_slot, peak_rate = _rate_stats(
        target / "trajectory.npz"
    )
    task_time = float(metrics["task_time_s"])
    delay = float(metrics["transmission_delay_s"])
    return {
        "level": level,
        "arm": arm,
        "setting": (
            "A2G-visible" if arm == "visible" else "A2G-blind"
        ),
        "source_experiment": provenance["source_experiment"],
        "model_origin": provenance["model_origin"],
        "eval_best_episode": provenance["eval_best_episode"],
        "source_metrics_sha256": provenance["source_metrics_sha256"],
        "mission_complete": completed,
        "qos_feasible": qos_feasible,
        "success": bool(completed and qos_feasible),
        "visited_inspection_points": int(
            metrics["visited_inspection_points"]
        ),
        "expected_inspection_points": int(
            metrics.get("expected_inspection_points", 8)
        ),
        "uploaded_mb": float(metrics["uploaded_mb"]),
        "expected_upload_mb": float(
            metrics.get(
                "expected_upload_mb",
                float(np.sum(PROTOCOL.payloads(level))),
            )
        ),
        "task_time_s": task_time,
        "transmission_delay_s": delay,
        "T_plus_tau_s": task_time + delay if completed else None,
        "full_mission_values_available": completed,
        "max_contiguous_outage_s": float(metrics["outage_time_s"]),
        "qos_limit_s": float(
            metrics.get(
                "outage_limit_s",
                PROTOCOL.outage_budget_s,
            )
        ),
        "table_rate_mb_s": float(metrics["mean_upload_rate_mb_s"]),
        "table_rate_definition": (
            "source metrics field mean_upload_rate_mb_s "
            "(upload-active arithmetic mean)"
        ),
        "mean_upload_active_rate_mb_s": float(
            metrics["mean_upload_rate_mb_s"]
        ),
        "mean_uplink_rate_all_samples_mb_s": mean_all_slot,
        "peak_uplink_rate_mb_s": peak_rate,
        "inspection_order": order,
        "metrics_path": str((target / "metrics.json").resolve()),
        "trajectory_path": str(
            (target / "trajectory.npz").resolve()
        ),
        "provenance_path": str(
            (target / "provenance.json").resolve()
        ),
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    flatten = []
    for row in rows:
        item = dict(row)
        item["inspection_order"] = " ".join(
            str(value) for value in item["inspection_order"]
        )
        flatten.append(item)
    fields = []
    for item in flatten:
        for key in item:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fields,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(flatten)


def _latex_table(rows: list[dict]) -> str:
    level_tex = {
        "low": r"\(\mathbf I^{\mathrm{low}}\)",
        "medium": r"\(\mathbf I^{\mathrm{medium}}\)",
        "high": r"\(\mathbf I^{\mathrm{high}}\)",
    }
    lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        (
            r"\caption{A2G-observability ablation. The visible arm is "
            r"the exact DRM-HO trajectory and metrics reported in the "
            r"end-to-end experiment (Lookahead-On for Low and Medium, "
            r"Lookahead-Off for High); the blind arm is the v14 "
            r"A2G-blind 100-episode result.}"
        ),
        r"\label{tab:e3-a2g}",
        (
            r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}"
            r"|c|c|r|r|r|r|r|c|}"
        ),
        r"\hline",
        (
            r"Prof. & A2G & \(T\) & \(\tau\) & \(J\) & "
            r"\(T_{\mathrm{out}}\) & "
            r"\(\overline{R}_{\mathrm{up}}\) (MB/s) & C/Q \\"
        ),
        r"\hline",
    ]
    for level in LEVELS:
        selected = [
            row for row in rows if row["level"] == level
        ]
        lines.append(
            rf"\multirow{{2}}{{*}}{{{level_tex[level]}}} &"
        )
        for index, row in enumerate(selected):
            prefix = "" if index == 0 else "& "
            completion = (
                r"\checkmark" if row["mission_complete"] else r"\times"
            )
            qos = (
                r"\checkmark" if row["qos_feasible"] else r"\times"
            )
            if row["mission_complete"]:
                body = (
                    f"{row['setting']} & "
                    f"{row['task_time_s']:.1f} & "
                    f"{row['transmission_delay_s']:.1f} & "
                    f"{row['T_plus_tau_s']:.1f} & "
                    f"{row['max_contiguous_outage_s']:.1f} & "
                    f"{row['table_rate_mb_s']:.3f} & "
                )
            else:
                body = (
                    f"{row['setting']} & "
                    r"\multicolumn{5}{c|}{Infeasible} & "
                )
            lines.append(
                prefix
                + body
                + f"\\({completion}/{qos}\\) \\\\"
            )
            if index == 0:
                lines.append(r"\cline{2-8}")
        lines.append(r"\hline")
    lines.extend(
        [
            r"\end{tabular*}",
            r"\vspace{2pt}",
            r"\parbox{\columnwidth}{\footnotesize "
            r"Infeasible means the mission ends before all inspections and "
            r"upload are complete. The v14 blind High rollout stops at "
            r"5/8 inspection points and 602.6/1000~MB, with an observed "
            r"partial-run peak outage of 8.7~s.}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def _markdown_table(rows: list[dict]) -> str:
    lines = [
        "| Data | A2G | T (s) | tau (s) | J (s) | Tout (s) | R_up (MB/s) | C/Q |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for level in LEVELS:
        for row in rows:
            if row["level"] != level:
                continue
            c = "✓" if row["mission_complete"] else "×"
            q = "✓" if row["qos_feasible"] else "×"
            if row["mission_complete"]:
                values = (
                    f"{row['task_time_s']:.1f} | "
                    f"{row['transmission_delay_s']:.1f} | "
                    f"{row['T_plus_tau_s']:.1f} | "
                    f"{row['max_contiguous_outage_s']:.1f} | "
                    f"{row['table_rate_mb_s']:.3f}"
                )
            else:
                values = "Infeasible | — | — | — | —"
            lines.append(
                f"| {level.title()} | {row['setting']} | "
                f"{values} | {c}/{q} |"
            )
    lines.extend(
        [
            "",
            "High A2G-blind stops at 5/8 inspection points after uploading "
            "602.6/1000 MB; its partial-run peak outage is 8.7 s.",
        ]
    )
    return "\n".join(lines) + "\n"


def _read_e2e_records(summary_path: Path) -> dict[str, dict]:
    if not summary_path.is_file():
        return {}
    payload = _load_json(summary_path)
    return {
        str(record["level"]): record
        for record in payload["records"]
        if record.get("method_id") == "drm_ho"
    }


def build(args: argparse.Namespace) -> dict:
    output_root = args.output_root.resolve()
    visible_root = args.visible_root.resolve()
    blind_root = args.blind_root.resolve()
    blind_raw_root = (
        None if args.blind_raw_root is None else args.blind_raw_root.resolve()
    )
    e2e_records = _read_e2e_records(args.e2e_summary.resolve())
    if args.e2e_summary.is_file():
        source_root = output_root / "source_provenance"
        source_root.mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            args.e2e_summary,
            source_root / "e2e_drm_ho_summary_source.json",
        )
        payload = _load_json(args.e2e_summary)
        _write_json(
            source_root / "e2e_drm_ho_records.json",
            {
                "source": str(args.e2e_summary.resolve()),
                "records": [
                    record
                    for record in payload["records"]
                    if record.get("method_id") == "drm_ho"
                ],
            },
        )
    else:
        for level in LEVELS:
            e2e_records[level] = {
                "method_id": "drm_ho",
                "level": level,
                "eval_best_episode": EXPECTED_VISIBLE[level][
                    "eval_best_episode"
                ],
                "actor_path": None,
                "actor_sha256": None,
                "source_path": None,
                "source_sha256": None,
            }

    visible = {
        level: _copy_visible(
            level,
            visible_root=visible_root,
            e2e_records=e2e_records,
            output_root=output_root,
        )
        for level in LEVELS
    }
    blind = {
        level: _copy_blind(
            level,
            blind_root=blind_root,
            blind_raw_root=blind_raw_root,
            output_root=output_root,
        )
        for level in LEVELS
    }
    rows = []
    for level in LEVELS:
        rows.append(_summary_record("visible", level, visible[level]))
        rows.append(_summary_record("blind", level, blind[level]))

    payload = {
        "schema_version": 2,
        "experiment": (
            "E3 A2G-observability ablation "
            "(v15 E2E visible + original v14 blind)"
        ),
        "protocol_version": PROTOCOL.version,
        "visible_source": (
            "current E2E DRM-HO results in "
            "e5-official-v15-e2e-v14-baseline-orders-v1: "
            "Low/Medium Lookahead-On; High Lookahead-Off"
        ),
        "blind_source": "original v14 100-episode A2G-blind eval_best results",
        "visible_is_exact_e2e_copy": True,
        "blind_is_exact_v14_copy": True,
        "retraining_performed": False,
        "assembly_replayed_policy": False,
        "metric_definitions": {
            "T": "mission completion flight time for completed missions",
            "tau": "transmission delay for completed missions",
            "J": "T + tau for completed missions",
            "max_contiguous_outage_s": (
                "probability-weighted contiguous outage peak"
            ),
            "table_rate_mb_s": (
                "mean_upload_rate_mb_s from the source metrics "
                "(upload-active arithmetic mean)"
            ),
            "mean_uplink_rate_all_samples_mb_s": (
                "arithmetic mean of data_rate_mb_s over every trajectory slot"
            ),
        },
        "records": rows,
    }
    _write_json(output_root / "summary.json", payload)
    _write_csv(output_root / "summary.csv", rows)
    (output_root / "metrics_table.tex").write_text(
        _latex_table(rows), encoding="utf-8"
    )
    (output_root / "metrics_table.md").write_text(
        _markdown_table(rows), encoding="utf-8"
    )
    (output_root / "README.md").write_text(
        "# E3 A2G ablation: E2E-matched visible and original v14 blind\n\n"
        "This bundle uses the current mixed v15 E2E visible arm and the "
        "original v14 A2G-blind eval-best result.\n\n"
        "- `visible/{low,medium,high}` is an exact copy of the DRM-HO "
        "trajectory and metrics used by the latest mixed v15 E2E data: "
        "Low and Medium use Lookahead-On, while High uses Lookahead-Off "
        "(`T=542.3/653.6/624.4 s`).  The untouched source trajectory is "
        "retained as `source_trajectory_e2e.npz`.\n"
        "- `blind/{low,medium,high}` is the exact original v14 100-episode "
        "A2G-blind eval-best result.\n"
        "- This assembly performs no training and no additional policy "
        "replay.\n\n"
        "The data table uses the mixed E2E visible arm above.  The A2G "
        "trajectory figures follow the E2E trajectory-plot convention and "
        "use Lookahead-On eval_best at all three visible levels.\n\n"
        "The paper-facing rate column uses the existing source metrics "
        "`mean_upload_rate_mb_s` field.  The arithmetic mean over all "
        "trajectory slots is also recorded as "
        "`mean_uplink_rate_all_samples_mb_s` in `summary.json`.\n",
        encoding="utf-8",
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--visible-root",
        type=Path,
        default=DEFAULT_VISIBLE_ROOT,
    )
    parser.add_argument(
        "--e2e-summary",
        type=Path,
        default=DEFAULT_E2E_SUMMARY,
    )
    parser.add_argument(
        "--blind-root",
        type=Path,
        default=DEFAULT_BLIND_ROOT,
    )
    parser.add_argument(
        "--blind-raw-root",
        type=Path,
        default=DEFAULT_BLIND_RAW_ROOT,
    )
    args = parser.parse_args()
    if PROTOCOL.version != REQUIRED_PROTOCOL_VERSION:
        raise RuntimeError(
            "run with SIMULATION_PROTOCOL_VERSION=v15; got "
            f"{PROTOCOL.version}"
        )
    args.output_root = args.output_root.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = build(args)
    print(json.dumps({
        "output_root": str(args.output_root),
        "protocol_version": payload["protocol_version"],
        "record_count": len(payload["records"]),
    }, indent=2))


if __name__ == "__main__":
    main()
