from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = (
    ROOT
    / "journal_results"
    / "e3-v15-a2g-ablation-e2e-matched-v15-blind-v1"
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


def test_e3_blind_records_are_the_v15_experiment_results():
    payload = _json(DATA / "summary.json")
    records = {
        (row["level"], row["arm"]): row
        for row in payload["records"]
    }
    expected = {
        "low": (535.2, 111.0, 646.2, 3.9, 2.712, True),
        "medium": (621.5, 264.5, 886.0, 3.5, 2.652, True),
        "high": (307.3, 175.2, None, 4.3, 2.749, False),
    }
    for level, values in expected.items():
        row = records[(level, "blind")]
        assert row["source_experiment"] == (
            "e3-v15-a2g-blind-ablation-v1"
        )
        assert round(row["task_time_s"], 1) == values[0]
        assert round(row["transmission_delay_s"], 1) == values[1]
        if values[2] is None:
            assert row["T_plus_tau_s"] is None
            assert row["mission_complete"] is False
            assert row["visited_inspection_points"] == 4
            assert round(row["uploaded_mb"], 1) == 481.4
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


def test_e3_blind_uses_v15_actor_hashes():
    expected = {
        "low": "ca6b9e877e80c9d94edc5d269f20f805040e887ca038ec6027003f5ab96c0c8c",
        "medium": "b9e4935e5758083fe4d9623f84fa6bf8169336eb8e514c009fd3fd535ae52425",
        "high": "5d2ba386a182679e662cad9b09207ab4b86659132b5ed1169c64261e6d7332bb",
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
                / f"e3_a2g_trajectories_v15_panel_{panel}{suffix}"
            )
            assert path.is_file()
            assert path.stat().st_size > 100_000
