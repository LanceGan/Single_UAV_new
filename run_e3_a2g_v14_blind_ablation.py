#!/usr/bin/env python3
"""Build the A2G ablation using archived v14 blind eval-best actors.

The v15 A2G-visible arm is reused from the retained Lookahead-On evaluation.
The blind arm is a deterministic, guide-free replay of the three v14 archived
7D A2G-blind eval-best actors under the current v15 protocol and the
level-specific v15 PRIGA inspection order.  No network is retrained.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np

from run_e1_fixed_priga import ActorRun, build_context, evaluate_actor
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
LEVELS = ("low", "medium", "high")
LEVEL_ORDER = {level: index for index, level in enumerate(LEVELS)}
OUTPUT_ROOT = (
    ROOT
    / "journal_results"
    / "e3-v15-a2g-ablation-v14-blind-replay-v1"
)
VISIBLE_SOURCE_ROOT = (
    ROOT
    / "journal_results"
    / "e3-v15-a2g-blind-ablation-v1"
    / "visible"
)
BLIND_ACTOR_SOURCE_ROOT = (
    ROOT
    / "journal_results"
    / "v14-reproducibility-manifest"
    / "compact_assets"
    / "e3_a2g"
    / "drm_ho_a2g_blind"
    / "baseline"
)
EXPECTED_ACTOR_SHA256 = {
    "low": "7d6636d9f3df0c9df64b003d5cef5abeddf07a47610218d4a74fa60e4a044a54",
    "medium": "1476ca8edf187b82ba91d225f663ad1b355958be390b7e2507b52a15a95351c4",
    "high": "cfe8f95e08677e73a9e65d98fc1745dc021e6d22c8d10bda355d9e9e456b2b1f",
}
REQUIRED_PROTOCOL_VERSION = (
    "paper-final-v13-relative-high-exploration-3000ep-seed1"
)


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


def _trajectory_rate_metrics(path: Path) -> tuple[float, float]:
    with np.load(path, allow_pickle=False) as payload:
        rates = np.asarray(payload["data_rate_mb_s"], dtype=float)
    if rates.ndim != 1 or rates.size == 0 or not np.all(np.isfinite(rates)):
        raise ValueError(f"invalid data_rate_mb_s trajectory: {path}")
    return float(np.mean(rates)), float(np.max(rates))


def _order_for(level: str, metrics: dict) -> tuple[int, ...]:
    provenance = _load_json(VISIBLE_SOURCE_ROOT / level / "provenance.json")
    order = tuple(int(value) for value in provenance["fixed_priga_order"])
    metric_order = tuple(int(value) for value in metrics["inspection_order"])
    if order != metric_order:
        raise ValueError(
            f"visible order/provenance mismatch for {level}: "
            f"{order} != {metric_order}"
        )
    if sorted(order) != list(range(1, 9)):
        raise ValueError(f"invalid PRIGA order for {level}: {order}")
    return order


def _visible_record(level: str) -> dict:
    source = VISIBLE_SOURCE_ROOT / level
    target = OUTPUT_ROOT / "visible" / level
    target.mkdir(parents=True, exist_ok=True)
    for name in ("metrics.json", "trajectory.npz", "run_config.json"):
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)
        shutil.copy2(source / name, target / name)

    metrics = _load_json(target / "metrics.json")
    order = _order_for(level, metrics)
    mean_rate, peak_rate = _trajectory_rate_metrics(
        target / "trajectory.npz"
    )
    report = dict(metrics)
    report.update(
        {
            "ablation_arm": "A2G-visible",
            "evaluation_protocol_version": PROTOCOL.version,
            "evaluation_payloads_mb": PROTOCOL.payloads(level).tolist(),
            "fixed_inspection_order": list(order),
            "mean_uplink_rate_all_samples_mb_s": mean_rate,
            "max_uplink_rate_mb_s": peak_rate,
            "T_plus_tau_s": (
                float(metrics["task_time_s"])
                + float(metrics["transmission_delay_s"])
            ),
            "source_provenance": str((source / "provenance.json").resolve()),
        }
    )
    _write_json(target / "metrics.json", report)

    upstream = _load_json(source / "provenance.json")
    provenance = {
        "arm": "A2G-visible",
        "level": level,
        "model_origin": "v15 DRM-HO Lookahead-On eval_best",
        "upstream_provenance": upstream,
        "upstream_source_directory": str(source.resolve()),
        "source_actor": "v15 DRM-HO Lookahead-On eval_best",
        "retraining_performed": False,
        "evaluation_protocol_version": PROTOCOL.version,
        "evaluation_payloads_mb": PROTOCOL.payloads(level).tolist(),
        "fixed_inspection_order": list(order),
        "metrics_sha256": _sha256(target / "metrics.json"),
        "trajectory_sha256": _sha256(target / "trajectory.npz"),
    }
    _write_json(target / "provenance.json", provenance)
    return _summary_record("visible", report, target, provenance)


def _blind_record(level: str, order: tuple[int, ...]) -> dict:
    source = BLIND_ACTOR_SOURCE_ROOT / level / "td3_bc"
    actor = source / "models" / "td3_bc_td3_actoreval_best.pth"
    config = source / "run_config.json"
    history = source / "eval_history.json"
    for path in (actor, config, history):
        if not path.is_file():
            raise FileNotFoundError(path)
    actual_hash = _sha256(actor)
    expected_hash = EXPECTED_ACTOR_SHA256[level]
    if actual_hash != expected_hash:
        raise ValueError(
            f"v14 blind actor hash mismatch for {level}: "
            f"{actual_hash} != {expected_hash}"
        )

    run = ActorRun(
        method="ca_td3",
        level=level,
        actor=actor,
        source_config=config,
        source_history=history,
        source_label=(
            f"v14 archived 100-episode A2G-blind eval-best actor; {level}; "
            f"sha256={actual_hash[:12]}"
        ),
    )
    target = OUTPUT_ROOT / "blind" / level
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"e3_v14_blind_{level}_") as temp:
        evaluate_actor(run, Path(temp), order=order)
        staged = Path(temp) / "runs" / "ca_td3" / level
        for name in ("metrics.json", "trajectory.npz"):
            shutil.copy2(staged / name, target / name)

    report = _load_json(target / "metrics.json")
    mean_rate, peak_rate = _trajectory_rate_metrics(
        target / "trajectory.npz"
    )
    report.update(
        {
            "ablation_arm": "A2G-blind",
            "evaluation_protocol_version": PROTOCOL.version,
            "evaluation_payloads_mb": PROTOCOL.payloads(level).tolist(),
            "evaluation_inspection_order": list(order),
            "mean_uplink_rate_all_samples_mb_s": mean_rate,
            "max_uplink_rate_mb_s": peak_rate,
            "T_plus_tau_s": (
                float(report["task_time_s"])
                + float(report["transmission_delay_s"])
            ),
            "source_actor_manifest": "v14-reproducibility-manifest",
            "source_actor_config_protocol_version": _load_json(config).get(
                "protocol_version"
            ),
        }
    )
    _write_json(target / "metrics.json", report)

    replay_context = build_context(run, order=order)
    evaluation_config = dict(replay_context.config)
    evaluation_config["protocol"] = PROTOCOL.as_dict()
    evaluation_config["evaluation_protocol_version"] = PROTOCOL.version
    evaluation_config["source_actor"] = str(actor.resolve())
    evaluation_config["source_actor_sha256"] = actual_hash
    evaluation_config["source_protocol_version"] = _load_json(config).get(
        "protocol_version"
    )
    evaluation_config["retraining_performed"] = False
    _write_json(target / "evaluation_config.json", evaluation_config)
    shutil.copy2(config, target / "source_run_config.v14.json")

    upstream = _load_json(history).get("eval_best") or {}
    provenance = {
        "arm": "A2G-blind",
        "level": level,
        "model_origin": "v14 reproducibility archive",
        "source_actor": str(actor.resolve()),
        "source_actor_sha256": actual_hash,
        "source_run_config": str(config.resolve()),
        "source_run_config_sha256": _sha256(config),
        "source_eval_history": str(history.resolve()),
        "source_eval_history_sha256": _sha256(history),
        "training_episodes": _load_json(config).get("episodes"),
        "eval_best_episode": upstream.get("episode"),
        "source_eval_best_saved_result": upstream,
        "source_protocol_version": _load_json(config).get("protocol_version"),
        "retraining_performed": False,
        "evaluation_protocol_version": PROTOCOL.version,
        "evaluation_payloads_mb": PROTOCOL.payloads(level).tolist(),
        "evaluation_inspection_order": list(order),
        "metrics_sha256": _sha256(target / "metrics.json"),
        "trajectory_sha256": _sha256(target / "trajectory.npz"),
    }
    _write_json(target / "provenance.json", provenance)
    return _summary_record("blind", report, target, provenance)


def _summary_record(
    arm: str,
    report: dict,
    target: Path,
    provenance: dict,
) -> dict:
    completed = bool(report.get("mission_complete", False))
    qos_feasible = bool(report.get("qos_feasible", False))
    task_time = float(report.get("task_time_s", 0.0))
    delay = float(report.get("transmission_delay_s", 0.0))
    return {
        "level": str(target.name),
        "arm": arm,
        "setting": "A2G-visible" if arm == "visible" else "A2G-blind",
        "model_origin": provenance["model_origin"],
        "eval_best_episode": provenance.get("eval_best_episode"),
        "evaluation_protocol_version": report[
            "evaluation_protocol_version"
        ],
        "inspection_order": report.get(
            "fixed_inspection_order",
            report.get("evaluation_inspection_order"),
        ),
        "mission_complete": completed,
        "qos_feasible": qos_feasible,
        "success": bool(completed and qos_feasible),
        "termination_reason": report.get("termination_reason"),
        "visited_inspection_points": int(
            report.get("visited_inspection_points", 0)
        ),
        "expected_inspection_points": int(
            report.get("expected_inspection_points", 8)
        ),
        "uploaded_mb": float(report.get("uploaded_mb", 0.0)),
        "expected_upload_mb": float(
            report.get("expected_upload_mb", 0.0)
        ),
        "task_time_s": task_time,
        "transmission_delay_s": delay,
        "T_plus_tau_s": task_time + delay if completed else None,
        "max_contiguous_outage_s": float(
            report.get(
                "outage_time_s",
                report.get("max_continuous_outage_s", 0.0),
            )
        ),
        "qos_limit_s": float(report.get("outage_limit_s", 5.0)),
        "mean_uplink_rate_mb_s": float(
            report["mean_uplink_rate_all_samples_mb_s"]
        ),
        "mean_uplink_rate_definition": (
            "arithmetic mean of data_rate_mb_s over every 0.1 s trajectory sample"
        ),
        "upload_active_mean_rate_mb_s": float(
            report.get("mean_upload_rate_mb_s", 0.0)
        ),
        "upload_active_rate_definition": (
            "arithmetic mean of data_rate_mb_s over active upload samples"
        ),
        "metrics_path": str((target / "metrics.json").resolve()),
        "trajectory_path": str(
            (target / "trajectory.npz").resolve()
        ),
        "provenance_path": str(
            (target / "provenance.json").resolve()
        ),
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    flattened = []
    for row in rows:
        item = dict(row)
        if isinstance(item.get("inspection_order"), (list, tuple)):
            item["inspection_order"] = " ".join(
                str(value) for value in item["inspection_order"]
            )
        flattened.append(item)
    fields = []
    for item in flattened:
        for key in item:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flattened)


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
            r"\caption{A2G-observability ablation evaluated on the current "
            r"v15 protocol. The blind arm replays the archived v14 "
            r"A2G-blind \texttt{eval\_best} actor without retraining.}"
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
            objective = (
                f"{row['T_plus_tau_s']:.1f}"
                if row["T_plus_tau_s"] is not None
                else "---"
            )
            completion = (
                r"\checkmark" if row["mission_complete"] else r"\times"
            )
            qos = r"\checkmark" if row["qos_feasible"] else r"\times"
            lines.append(
                prefix
                + (
                    f"{row['setting']} & "
                    f"{row['task_time_s']:.1f} & "
                    f"{row['transmission_delay_s']:.1f} & "
                    f"{objective} & "
                    f"{row['max_contiguous_outage_s']:.1f} & "
                    f"{row['mean_uplink_rate_mb_s']:.3f} & "
                    f"\\({completion}/{qos}\\) \\\\"
                )
            )
            if index == 0:
                lines.append(r"\cline{2-8}")
        lines.append(r"\hline")
    lines.extend(
        [
            r"\end{tabular*}",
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
            j_value = (
                f"{row['T_plus_tau_s']:.1f}"
                if row["T_plus_tau_s"] is not None
                else "---"
            )
            lines.append(
                f"| {level.title()} | {row['setting']} | "
                f"{row['task_time_s']:.1f} | "
                f"{row['transmission_delay_s']:.1f} | "
                f"{j_value} | "
                f"{row['max_contiguous_outage_s']:.1f} | "
                f"{row['mean_uplink_rate_mb_s']:.3f} | {c}/{q} |"
            )
    return "\n".join(lines) + "\n"


def build_summary() -> dict:
    visible_records = []
    visible_orders = {}
    for level in LEVELS:
        source_metrics = _load_json(
            VISIBLE_SOURCE_ROOT / level / "metrics.json"
        )
        visible_orders[level] = _order_for(level, source_metrics)
        visible_records.append(_visible_record(level))
    blind_records = [
        _blind_record(level, visible_orders[level])
        for level in LEVELS
    ]
    records = []
    for level in LEVELS:
        records.extend(
            row for row in visible_records if row["level"] == level
        )
        records.extend(
            row for row in blind_records if row["level"] == level
        )
    records.sort(
        key=lambda row: (
            LEVEL_ORDER[row["level"]],
            0 if row["arm"] == "visible" else 1,
        )
    )
    payload = {
        "schema_version": 1,
        "experiment": "E3 A2G-observability ablation",
        "evaluation_protocol_version": PROTOCOL.version,
        "visible_model": "v15 DRM-HO Lookahead-On eval_best",
        "blind_model": "v14 archived 100-episode A2G-blind eval_best",
        "retraining_performed": False,
        "shared_evaluation": {
            "delta_t_s": PROTOCOL.delta_t_s,
            "speed_max_mps": PROTOCOL.speed_max_mps,
            "mission_horizon_s": PROTOCOL.mission_horizon_s,
            "outage_probability_threshold": (
                PROTOCOL.outage_probability_threshold
            ),
            "outage_budget_s": PROTOCOL.outage_budget_s,
            "payload_profiles_mb": {
                level: PROTOCOL.payloads(level).tolist()
                for level in LEVELS
            },
            "inspection_orders": {
                level: list(order)
                for level, order in visible_orders.items()
            },
        },
        "metric_definitions": {
            "T_plus_tau_s": "T + transmission delay for completed missions",
            "max_contiguous_outage_s": (
                "probability-weighted contiguous outage peak"
            ),
            "mean_uplink_rate_mb_s": (
                "arithmetic mean of data_rate_mb_s over every 0.1 s "
                "trajectory sample"
            ),
            "upload_active_mean_rate_mb_s": (
                "arithmetic mean of data_rate_mb_s over active upload samples"
            ),
        },
        "records": records,
    }
    _write_json(OUTPUT_ROOT / "summary.json", payload)
    _write_csv(OUTPUT_ROOT / "summary.csv", records)
    (OUTPUT_ROOT / "metrics_table.tex").write_text(
        _latex_table(records), encoding="utf-8"
    )
    (OUTPUT_ROOT / "metrics_table.md").write_text(
        _markdown_table(records), encoding="utf-8"
    )
    (OUTPUT_ROOT / "README.md").write_text(
        "# E3 A2G-observability ablation (v15 protocol, v14 blind actor)\n\n"
        "This result bundle replaces the newly trained v15 blind arm with the "
        "three A2G-blind `eval_best` actors archived by v14.  The archived "
        "actors are deterministically replayed without retraining or guidance "
        "under the current v15 payload profiles, radio maps, probability-"
        "weighted outage ledger, and level-specific v15 PRIGA inspection "
        "orders.  The A2G-visible side is the retained v15 DRM-HO "
        "Lookahead-On `eval_best` evaluation.\n\n"
        "Primary outputs:\n\n"
        "- `summary.json` / `summary.csv`: six machine-readable records.\n"
        "- `metrics_table.tex` / `metrics_table.md`: paper-ready table.\n"
        "- `figures/e3_a2g_trajectories_v14blind_panel_{a,b,c}.pdf`: "
        "high-resolution trajectory panels on the A2G radio map.\n"
        "- `blind/{low,medium,high}/`: replayed metrics and trajectories.\n"
        "- `visible/{low,medium,high}/`: retained v15 visible reference.\n\n"
        "The main `R_up` column is the arithmetic mean of `data_rate_mb_s` "
        "over every 0.1 s trajectory sample.  The upload-active mean is also "
        "stored in each record as `upload_active_mean_rate_mb_s`.\n\n"
        "Reproduce with:\n\n"
        "```bash\n"
        "SIMULATION_PROTOCOL_VERSION=v15 python3 "
        "run_e3_a2g_v14_blind_ablation.py\n"
        "SIMULATION_PROTOCOL_VERSION=v15 python3 "
        "plot_e3_a2g_v14_blind_ablation.py\n"
        "```\n\n"
        "The blind actors are from v14 (7D baseline observation) while the "
        "visible reference is the retained v15 Lookahead-On actor.  This "
        "cross-version pairing is intentional and follows the requested "
        "fallback to the archived v14 blind `eval_best` models.\n",
        encoding="utf-8",
    )
    return payload


def main() -> None:
    global OUTPUT_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=None)
    args = parser.parse_args()
    if PROTOCOL.version != REQUIRED_PROTOCOL_VERSION:
        raise RuntimeError(
            "run with SIMULATION_PROTOCOL_VERSION=v15; got "
            f"{PROTOCOL.version}"
        )
    if args.output_root is not None:
        OUTPUT_ROOT = args.output_root.resolve()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    payload = build_summary()
    print(json.dumps({
        "output_root": str(OUTPUT_ROOT),
        "protocol_version": payload["evaluation_protocol_version"],
        "record_count": len(payload["records"]),
    }, indent=2))


if __name__ == "__main__":
    main()
