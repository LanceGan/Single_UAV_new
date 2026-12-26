from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "journal_results" / "drm-ho-lookahead-on-all-levels-v1"


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_all_three_levels_use_lookahead_on_eval_best():
    payload = _json(DATA / "summary.json")
    records = {record["level"]: record for record in payload["records"]}
    assert set(records) == {"low", "medium", "high"}
    for level, record in records.items():
        assert record["lookahead_mode"] == "On"
        assert "Lookahead-On" in record["source_provenance"]["source_method"]
        assert record["mission_complete"] is True
    assert records["low"]["eval_best_episode"] == 750
    assert records["medium"]["eval_best_episode"] == 1150
    assert records["high"]["eval_best_episode"] == 125


def test_metric_values_match_three_selected_eval_best_runs():
    payload = _json(DATA / "summary.json")
    records = {record["level"]: record for record in payload["records"]}
    expected = {
        "low": (542.3, 108.6, 2.4),
        "medium": (653.6, 257.8, 4.2),
        "high": (683.8, 379.0, 4.9),
    }
    for level, values in expected.items():
        record = records[level]
        assert round(record["task_time_s"], 1) == values[0]
        assert round(record["transmission_delay_s"], 1) == values[1]
        assert round(record["max_contiguous_outage_s"], 1) == values[2]


def test_a2g_and_g2a_figures_exist_in_all_formats():
    manifest = _json(DATA / "figure_manifest.json")
    assert {item["background"] for item in manifest["figures"]} == {
        "a2g",
        "g2a",
    }
    for background in ("a2g", "g2a"):
        for suffix in (".pdf", ".svg", ".png", ".tiff"):
            path = (
                DATA
                / "figures"
                / f"e5_trajectory_drm_ho_lookahead_on_{background}{suffix}"
            )
            assert path.is_file()
            assert path.stat().st_size > 100_000
