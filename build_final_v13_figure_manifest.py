#!/usr/bin/env python3
"""Assemble the final v13 figure delivery manifest and QA gate checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
E5_ROOT = ROOT / "journal_results" / "e5-final-v13-all-results-v1"
E1_ROOT = ROOT / "journal_results" / "e1-fixed-priga-v13-results-v1"
OUTPUT = E5_ROOT / "final_figure_manifest.json"

CATEGORIES = {
    "e5_map_trajectories": (
        E5_ROOT
        / "figures"
        / "final_plot_v1"
        / "trajectories"
    ),
    "e5_timeseries": (
        E5_ROOT
        / "figures"
        / "final_plot_v1"
        / "timeseries"
    ),
    "e5_qos_scan": (
        E5_ROOT
        / "figures"
        / "final_plot_v1"
        / "qos_scan"
    ),
    "e1_fixed_priga": E1_ROOT / "figures",
}
EXPECTED_COUNTS = {
    "e5_map_trajectories": 12,
    "e5_timeseries": 21,
    "e5_qos_scan": 3,
    "e1_fixed_priga": 3,
}
QA_ROOTS = {
    "e5_map_trajectories": (
        E5_ROOT
        / "qa"
        / "final_plot_v1"
        / "trajectories"
    ),
    "e5_timeseries": (
        E5_ROOT
        / "qa"
        / "final_plot_v1"
        / "timeseries"
    ),
    "e5_qos_scan": (
        E5_ROOT
        / "qa"
        / "final_plot_v1"
        / "qos_scan"
    ),
    "e1_fixed_priga": E1_ROOT / "qa",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_validation(qa_root: Path) -> dict:
    path = qa_root / "source_validation.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        "path": str(path.resolve()),
        "ready": bool(payload["summary"]["ready"]),
        "counts": payload["summary"]["counts"],
    }


def _figure_entry(path: Path, qa_root: Path) -> dict:
    stem = path.with_suffix("")
    collision = qa_root / f"{stem.name}.collision-audit.json"
    text = qa_root / f"{stem.name}.text-audit.json"
    collision_payload = json.loads(collision.read_text(encoding="utf-8"))
    text_payload = json.loads(text.read_text(encoding="utf-8"))
    return {
        "name": stem.name,
        "pdf": str(path.resolve()),
        "svg": str(path.with_suffix(".svg").resolve()),
        "png": str(path.with_suffix(".png").resolve()),
        "tiff": str(path.with_suffix(".tiff").resolve()),
        "pdf_sha256": _sha256(path),
        "qa": {
            "collision_verdict": collision_payload["verdict"],
            "collision_fail": int(collision_payload["summary"]["fail"]),
            "collision_warn": int(collision_payload["summary"]["warn"]),
            "minimum_text_pt": float(text_payload["minimum_found_pt"]),
            "below_minimum_text_count": int(
                text_payload["below_minimum_count"]
            ),
        },
    }


def main() -> None:
    categories = {}
    all_pdf = []
    errors = []
    for category, directory in CATEGORIES.items():
        pdfs = sorted(directory.glob("*.pdf"))
        expected = EXPECTED_COUNTS[category]
        if len(pdfs) != expected:
            errors.append(
                f"{category}: expected {expected} PDFs, found {len(pdfs)}"
            )
        qa_root = QA_ROOTS[category]
        validation = _source_validation(qa_root)
        if not validation["ready"]:
            errors.append(f"{category}: strict source validation is not ready")
        entries = []
        for pdf in pdfs:
            entry = _figure_entry(pdf, qa_root)
            if entry["qa"]["collision_verdict"] != "PASS":
                errors.append(
                    f"{pdf.name}: collision audit "
                    f"{entry['qa']['collision_verdict']}"
                )
            if entry["qa"]["below_minimum_text_count"]:
                errors.append(
                    f"{pdf.name}: {entry['qa']['below_minimum_text_count']} "
                    "text runs below 5 pt"
                )
            entries.append(entry)
            all_pdf.append(entry["pdf"])
        categories[category] = {
            "directory": str(directory.resolve()),
            "expected_count": expected,
            "actual_count": len(pdfs),
            "source_validation": validation,
            "figures": entries,
        }
    if len(all_pdf) != 39:
        errors.append(f"expected 39 total PDFs, found {len(all_pdf)}")

    payload = {
        "schema_version": 1,
        "status": "PASS" if not errors else "FAIL",
        "figure_count": len(all_pdf),
        "format_exports": ["pdf", "svg", "png", "tiff"],
        "categories": categories,
        "data_caveats": {
            "mco_astar_eeap_pso": (
                "paper-average MCO-A* on a 10 m eight-neighbour lattice with "
                "0.5 s outage buckets, physical-distance cost, and pending-upload "
                "progress; all levels reach 8/8 points, while Medium/High have "
                "incomplete uploads and all levels fail the World QoS ledger."
            ),
            "capud_g2a_tsp_ppo/high": (
                "Partial 4/8-point trajectory; its endpoint is marked with a "
                "black cross in trajectory plots."
            ),
        },
        "metric_definitions": {
            "trajectory_units": "positions are rendered in metres",
            "G2A_background": (
                "coverage probability from results/radio_maps_v6_b2_dense"
            ),
            "A2G_background": (
                "mean SNR in dB from results/radio_maps_v6_b2_dense"
            ),
            "continuous_outage": (
                "current_contiguous_outage_s from deterministic eval-best replay"
            ),
            "cumulative_outage": "total_outage_s from deterministic replay",
            "outage_phase": (
                "current_contiguous_outage_s versus total_outage_s at each "
                "0.1 s replay sample"
            ),
            "cumulative_upload": (
                "segment-wise uploaded data reconstructed from pending_mb"
            ),
            "instantaneous_rate": "data_rate_mb_s at each 0.1 s sample",
            "mean_rate": (
                "arithmetic mean of data_rate_mb_s over every equal-duration "
                "trajectory sample"
            ),
            "qos_scan_q5": (
                "Q=5 uses final v13 DRM-HO eval-best; other Q values use the "
                "dedicated 1000-episode scan"
            ),
        },
        "reproduction_scripts": {
            "e5_map_trajectories": str(
                (ROOT / "plot_final_v13_trajectories.py").resolve()
            ),
            "e5_timeseries": str(
                (ROOT / "plot_final_v13_timeseries.py").resolve()
            ),
            "e5_qos_scan": str(
                (ROOT / "plot_final_v13_qos_scan.py").resolve()
            ),
            "e1_replay": str(
                (ROOT / "run_e1_fixed_priga_v13.py").resolve()
            ),
            "e1_plot": str(
                (ROOT / "plot_e1_fixed_priga_v13.py").resolve()
            ),
        },
        "errors": errors,
    }
    OUTPUT.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
