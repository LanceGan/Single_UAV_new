"""Plot win1 v10 CAPUD eval-best trajectories over the A2G and G2A radio maps."""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simulation_protocol import PROTOCOL

BASE = "journal_results/e5-official-v10-heading-cones/win1/capud_g2a_tsp_ppo/baseline"
A2G = np.load("results/radio_maps_v6_b10_dense/RadioMap_A2G.npz")
G2A = np.load("results/radio_maps_v6_b10_dense/RadioMap_G2A.npz")

# Categorical colors for the three load tiers (fixed order).
TIER_COLORS = {"low": "#1f77b4", "medium": "#ff7f0e", "high": "#2ca02c"}
TIER_LABELS = {"low": "Low (450 MB)", "medium": "Medium (900 MB)", "high": "High (1500 MB)"}


def load_traj(level: str) -> dict:
    d = np.load(f"{BASE}/{level}/ppo/eval/eval_best/trajectory.npz")
    # positions are in world units (m/100); convert to meters.
    return {
        "xy_m": d["positions"] * 100.0,
        "outage": d["g2a_outage_probability"],
        "a2g_snr": d["a2g_snr_db"],
    }


def draw_map(ax, field, cmap, vmin, vmax, cbar_label):
    im = ax.imshow(
        field.T, origin="lower", extent=[0, 2000, 0, 2000],
        cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal",
    )
    return im


def mark_geometry(ax):
    insp = np.asarray(PROTOCOL.inspection_xy_m)
    ax.scatter(insp[:, 0], insp[:, 1], marker="o", s=36, facecolor="white",
               edgecolor="black", linewidth=1.0, zorder=5, label="Inspection points")
    ax.scatter(*PROTOCOL.start_xy_m, marker="s", s=60, color="black", zorder=6, label="Start")
    ax.scatter(*PROTOCOL.end_xy_m, marker="X", s=80, color="black", zorder=6, label="End")
    gbs = np.asarray(PROTOCOL.gbs_xyz_m)
    ax.scatter(gbs[:, 0], gbs[:, 1], marker="^", s=70, color="crimson", zorder=6, label="GBS")


traj = {lv: load_traj(lv) for lv in TIER_COLORS}

fig, axes = plt.subplots(1, 2, figsize=(17, 7.2))

# --- Panel 1: A2G SNR map ---
ax = axes[0]
im1 = draw_map(ax, A2G["mean_snr_db"], "viridis",
               vmin=A2G["mean_snr_db"].min(), vmax=A2G["mean_snr_db"].max(),
               cbar_label="A2G mean SNR (dB)")
for lv in ("low", "medium", "high"):
    xy = traj[lv]["xy_m"]
    ax.plot(xy[:, 0], xy[:, 1], color=TIER_COLORS[lv], linewidth=1.6, zorder=4,
            label=TIER_LABELS[lv])
mark_geometry(ax)
ax.set_title("A2G uplink map + CAPUD eval-best trajectories")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
cb1 = fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.02)
cb1.set_label("A2G mean SNR (dB)")

# --- Panel 2: G2A outage map ---
ax = axes[1]
im2 = draw_map(ax, G2A["outage_probability"], "magma", vmin=0.0, vmax=1.0,
               cbar_label="G2A outage probability")
for lv in ("low", "medium", "high"):
    xy = traj[lv]["xy_m"]
    ax.plot(xy[:, 0], xy[:, 1], color=TIER_COLORS[lv], linewidth=1.6, zorder=4,
            label=TIER_LABELS[lv])
mark_geometry(ax)
ax.set_title("G2A downlink outage map + CAPUD eval-best trajectories")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
cb2 = fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.02)
cb2.set_label("G2A outage probability")

handles, labels = axes[0].get_legend_handles_labels()
# Keep one copy of each label (trajectory labels + geometry labels).
by_label = {}
for h, l in zip(handles, labels):
    by_label.setdefault(l, h)
fig.legend(by_label.values(), by_label.keys(), loc="lower center", ncol=6,
           frameon=False, bbox_to_anchor=(0.5, -0.02))

fig.suptitle("Win1 v10 CAPUD (distance-TSP order, ±20° heading residual)", y=0.995)
fig.tight_layout(rect=[0, 0.03, 1, 0.97])

out = "tmp_v10_capud_trajectories.png"
fig.savefig(out, dpi=130, bbox_inches="tight")
print("saved:", out)
