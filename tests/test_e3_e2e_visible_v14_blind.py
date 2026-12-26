from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = (
    ROOT
    / "journal_results"
    / "e3-a2g-ablation-e2e-visible-v14-blind-v1"
)


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_e3_visible_records_exactly_match_current_e2e_table():
    payload = _json(DATA / "summary.json")
    records = {
        (row["level"], row["arm"]): row
        for row in payload["records"]
    }
    expected = {
        "low": (542.3, 108.6, 650.9, 2.4, 2.774),
        "medium": (653.6, 257.8, 911.4, 4.2, 2.719),
        "high": (624.4, 369.9, 994.3, 3.9, 2.706),
    }
    for level, values in expected.items():
        row = records[(level, "visible")]
        assert row["mission_complete"] is True
        assert row["qos_feasible"] is True
        assert round(row["task_time_s"], 1) == values[0]
        assert round(row["transmission_delay_s"], 1) == values[1]
        assert round(row["T_plus_tau_s"], 1) == values[2]
        assert round(row["max_contiguous_outage_s"], 1) == values[3]
        assert round(row["table_rate_mb_s"], 3) == values[4]
        assert row["source_experiment"] == (
            "e5-official-v15-e2e-v14-baseline-orders-v1"
        )
        provenance = _json(
            DATA / "visible" / level / "provenance.json"
        )
        expected_mode = "Off" if level == "high" else "On"
        assert provenance["lookahead_mode"] == expected_mode
        assert provenance["effective_lookahead_enabled"] is (
            expected_mode == "On"
        )


def test_e3_blind_records_are_the_v14_experiment_results():
    payload = _json(DATA / "summary.json")
    records = {
        (row["level"], row["arm"]): row
        for row in payload["records"]
    }
    expected = {
        "low": (590.8, 114.3, 705.1, 5.0, 2.634, True),
        "medium": (527.2, 258.5, 785.7, 5.8, 2.712, False),
        "high": (357.3, 225.1, None, 8.7, 2.679, False),
    }
    for level, values in expected.items():
        row = records[(level, "blind")]
        assert row["source_experiment"] == (
            "e5-v25-drm-a2g-blind-ablation-short-100ep-v1"
        )
        assert round(row["task_time_s"], 1) == values[0]
        assert round(row["transmission_delay_s"], 1) == values[1]
        if values[2] is None:
            assert row["T_plus_tau_s"] is None
            assert row["mission_complete"] is False
            assert row["visited_inspection_points"] == 5
            assert round(row["uploaded_mb"], 1) == 602.6
        else:
            assert round(row["T_plus_tau_s"], 1) == values[2]
            assert row["mission_complete"] is True
        assert round(row["max_contiguous_outage_s"], 1) == values[3]
        assert round(row["table_rate_mb_s"], 3) == values[4]
        assert row["qos_feasible"] is values[5]


def test_e3_visible_source_trajectory_is_preserved_byte_for_byte():
    for level in ("low", "medium", "high"):
        provenance = _json(
            DATA / "visible" / level / "provenance.json"
        )
        source = DATA / "visible" / level / "source_trajectory_e2e.npz"
        assert provenance["source_trajectory_sha256"] == (
            __import__("hashlib").sha256(source.read_bytes()).hexdigest()
        )
        assert provenance["assembly_replayed_policy"] is False


def test_e3_blind_uses_original_v14_actor_hashes():
    expected = {
        "low": "7d6636d9f3df0c9df64b003d5cef5abeddf07a47610218d4a74fa60e4a044a54",
        "medium": "1476ca8edf187b82ba91d225f663ad1b355958be390b7e2507b52a15a95351c4",
        "high": "cfe8f95e08677e73a9e65d98fc1745dc021e6d22c8d10bda355d9e9e456b2b1f",
    }
    for level, expected_hash in expected.items():
        provenance = _json(
            DATA / "blind" / level / "provenance.json"
        )
        assert provenance["source_actor_sha256"] == expected_hash
        assert provenance["assembly_replayed_policy"] is False


def test_e3_figures_exist():
    manifest = _json(DATA / "figure_manifest.json")
    assert len(manifest["figures"]) == 3
    for panel in "abc":
        for suffix in (".pdf", ".svg", ".png", ".tiff"):
            path = (
                DATA
                / "figures"
                / f"e3_a2g_trajectories_v14blind_panel_{panel}{suffix}"
            )
            assert path.is_file()
            assert path.stat().st_size > 100_000


def test_e3_figure_visible_high_uses_all_lookahead_on_e2e_trajectory():
    manifest = _json(DATA / "figure_manifest.json")
    assert "Lookahead-On eval_best at all three levels" in (
        manifest["visible_source"]
    )
    all_on = (
        ROOT
        / "journal_results"
        / "drm-ho-lookahead-on-all-levels-v1"
        / "data"
        / "high"
        / "trajectory.npz"
    )
    with np.load(
        DATA / "source_data" / "e3_a2g_trajectories_v14blind.npz"
    ) as plotted, np.load(all_on) as expected:
        assert np.array_equal(
            plotted["high_aware_positions_m"],
            expected["positions"] * 100.0,
        )
        assert np.array_equal(
            plotted["high_aware_time_s"],
            expected["time_s"],
        )
        assert np.array_equal(
            plotted["high_aware_data_rate_mb_s"],
            expected["data_rate_mb_s"],
        )
