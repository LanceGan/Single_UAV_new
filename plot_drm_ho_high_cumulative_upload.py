"""Plot cumulative uploaded data versus flight time for DRM-HO High.

Figure contract:
- Claim: the deterministic DRM-HO High eval-best policy uploads the complete
  1000 MB payload over the mission.
- Evidence role: show the upload trajectory over flight time and mark inspection
  arrivals.
- Archetype: single-panel quantitative time-series figure.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
RUN_DIR = (
    ROOT
    / "journal_results"
    / "e5-official-v13-a2g-upload-feasibility-v1"
    / "drm_ho"
    / "baseline"
    / "high"
    / "td3_bc"
)
OUT_DIR = (
    ROOT
    / "journal_results"
    / "e5-official-v13-a2g-upload-feasibility-v1"
    / "figures"
    / "drm_ho_high_cumulative_upload"
)
ACTOR = RUN_DIR / "models" / "td3_bc_td3_actoreval_best.pth"

SKILL_SCRIPTS = Path("/Users/ganruijie.1/.codex/skills/nature-figure/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment

from evaluate_policy import evaluate_checkpoint, load_run_context


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cumulative_uploaded_mb(trace: dict[str, np.ndarray]) -> np.ndarray:
    pending = np.asarray(trace["pending_mb"], dtype=float)
    visited = np.asarray(trace["visited_points"], dtype=int)
    cumulative = np.zeros_like(pending)
    completed_mb = 0.0
    segment_initial_mb = 0.0

    for index in range(len(pending)):
        if index > 0 and visited[index] != visited[index - 1]:
            completed_mb += segment_initial_mb
            segment_initial_mb = float(pending[index])
            cumulative[index] = completed_mb
            continue
        uploaded_in_segment = max(
            0.0,
            segment_initial_mb - float(pending[index]),
        )
        cumulative[index] = completed_mb + uploaded_in_segment
    return np.minimum(cumulative, float(cumulative[-1]))


def _arrival_indices(visited: np.ndarray) -> list[int]:
    return [
        index
        for index in range(1, len(visited))
        if visited[index] != visited[index - 1]
    ]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    source_dir = OUT_DIR / "source_data"
    source_dir.mkdir(parents=True, exist_ok=True)

    context = load_run_context(RUN_DIR)
    report, trace = evaluate_checkpoint(context, ACTOR)
    expected_path = RUN_DIR / "eval_history.json"
    expected = json.loads(expected_path.read_text(encoding="utf-8"))["eval_best"]

    checks = {
        "task_time_s": ("task_time_s", 1e-9),
        "transmission_delay_s": ("transmission_delay_s", 1e-9),
        "uploaded_mb": ("uploaded_mb", 1e-7),
        "outage_time_s": ("outage_time_s", 1e-9),
        "visited_inspection_points": ("visited_inspection_points", 0.0),
    }
    for report_key, (expected_key, tolerance) in checks.items():
        actual = float(report[report_key])
        target = float(expected[expected_key])
        if not math.isclose(actual, target, rel_tol=0.0, abs_tol=tolerance):
            raise RuntimeError(
                f"eval-best replay mismatch for {report_key}: {actual} != {target}"
            )

    time_s = np.asarray(trace["time_s"], dtype=float)
    pending_mb = np.asarray(trace["pending_mb"], dtype=float)
    visited = np.asarray(trace["visited_points"], dtype=int)
    data_rate_mb_s = np.asarray(trace["data_rate_mb_s"], dtype=float)
    cumulative_mb = _cumulative_uploaded_mb(trace)
    arrivals = _arrival_indices(visited)

    np.savez_compressed(source_dir / "eval_best_trajectory.npz", **trace)
    np.savetxt(
        source_dir / "cumulative_upload_vs_time.csv",
        np.column_stack(
            (time_s, cumulative_mb, pending_mb, visited, data_rate_mb_s)
        ),
        delimiter=",",
        header=(
            "flight_time_s,cumulative_uploaded_mb,pending_mb,"
            "visited_inspection_points,instantaneous_rate_mb_s"
        ),
        comments="",
        fmt=["%.3f", "%.8f", "%.8f", "%d", "%.8f"],
    )

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "legend.frameon": False,
        }
    )

    fig, axis = plt.subplots(figsize=(89 / 25.4, 62 / 25.4))
    axis.plot(
        time_s,
        cumulative_mb,
        color="#1769AA",
        linewidth=1.35,
        label="Cumulative uploaded data",
        zorder=3,
    )
    axis.fill_between(
        time_s,
        0.0,
        cumulative_mb,
        color="#1769AA",
        alpha=0.08,
        linewidth=0.0,
        zorder=1,
    )
    arrival_times = time_s[arrivals]
    arrival_uploaded = cumulative_mb[arrivals]
    axis.scatter(
        arrival_times,
        arrival_uploaded,
        s=12,
        marker="o",
        facecolor="white",
        edgecolor="#1769AA",
        linewidth=0.7,
        zorder=4,
        label="Inspection-point arrival",
    )
    axis.axhline(
        report["expected_upload_mb"],
        color="#777777",
        linewidth=0.7,
        linestyle=(0, (3.0, 2.5)),
        zorder=2,
    )
    axis.scatter(
        [time_s[-1]],
        [cumulative_mb[-1]],
        s=18,
        color="#D55E00",
        zorder=5,
        clip_on=False,
    )
    axis.annotate(
        f"{cumulative_mb[-1]:.0f} MB",
        xy=(time_s[-1], cumulative_mb[-1]),
        xytext=(-10, 4),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=6,
        color="#A43D00",
    )

    axis.set_xlim(0.0, math.ceil(time_s[-1] / 50.0) * 50.0)
    axis.set_ylim(0.0, 1050.0)
    axis.set_xticks(np.arange(0.0, 701.0, 100.0))
    axis.set_yticks(np.arange(0.0, 1001.0, 200.0))
    axis.set_xlabel("Flight time (s)")
    axis.set_ylabel("Cumulative uploaded data (MB)")
    axis.grid(
        True,
        which="major",
        axis="y",
        color="#E6E6E6",
        linewidth=0.45,
        zorder=0,
    )
    axis.legend(
        loc="lower right",
        fontsize=5.8,
        handlelength=1.5,
        borderaxespad=0.25,
    )
    fig.tight_layout(pad=0.35)

    stem = OUT_DIR / "drm_ho_high_cumulative_upload"
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(stem) + ".alignment-layout.json",
        overlay_svg=str(stem) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
    )
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "figure": str(stem.with_suffix(".pdf")),
        "core_claim": (
            "DRM-HO High uploads the complete 1000 MB payload over flight time."
        ),
        "source_run": str(RUN_DIR),
        "actor": str(ACTOR),
        "actor_sha256": _sha256(ACTOR),
        "replay_metrics": {
            key: report[key]
            for key in (
                "task_time_s",
                "transmission_delay_s",
                "uploaded_mb",
                "outage_time_s",
                "visited_inspection_points",
                "boundary_violations",
                "qos_feasible",
            )
        },
        "arrival_times_s": arrival_times.tolist(),
        "arrival_cumulative_uploaded_mb": arrival_uploaded.tolist(),
        "source_data": str(source_dir / "cumulative_upload_vs_time.csv"),
        "replication": (
            "Single deterministic eval-best replay; no across-seed uncertainty."
        ),
    }
    (OUT_DIR / "figure_manifest.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
