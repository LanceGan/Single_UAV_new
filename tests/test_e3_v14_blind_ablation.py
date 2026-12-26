from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "journal_results" / "e3-v15-a2g-ablation-v14-blind-replay-v1"


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_e3_summary_uses_v15_protocol_and_archived_v14_blind_models():
    payload = _json(DATA / "summary.json")
    assert payload["evaluation_protocol_version"] == (
        "paper-final-v13-relative-high-exploration-3000ep-seed1"
    )
    assert payload["blind_model"] == (
        "v14 archived 100-episode A2G-blind eval_best"
    )
    assert payload["retraining_performed"] is False
    assert len(payload["records"]) == 6
    assert {
        (record["level"], record["arm"])
        for record in payload["records"]
    } == {
        (level, arm)
        for level in ("low", "medium", "high")
        for arm in ("visible", "blind")
    }


def test_e3_visible_and_blind_share_current_payloads_and_orders():
    payload = _json(DATA / "summary.json")
    expected_orders = {
        "low": [1, 8, 6, 5, 3, 2, 7, 4],
        "medium": [1, 8, 6, 5, 4, 7, 2, 3],
        "high": [1, 8, 6, 5, 4, 7, 2, 3],
    }
    for record in payload["records"]:
        level = record["level"]
        assert record["inspection_order"] == expected_orders[level]
        metrics = _json(
            DATA / record["arm"] / level / "metrics.json"
        )
        assert metrics["evaluation_payloads_mb"] == (
            payload["shared_evaluation"]["payload_profiles_mb"][level]
        )
        assert metrics["evaluation_protocol_version"] == (
            payload["evaluation_protocol_version"]
        )


def test_e3_completed_missions_have_expected_qos_pattern():
    payload = _json(DATA / "summary.json")
    records = {
        (record["level"], record["arm"]): record
        for record in payload["records"]
    }
    assert all(record["mission_complete"] for record in records.values())
    assert all(
        records[(level, "visible")]["qos_feasible"]
        for level in ("low", "medium", "high")
    )
    assert records[("low", "blind")]["qos_feasible"] is True
    assert records[("medium", "blind")]["qos_feasible"] is False
    assert records[("high", "blind")]["qos_feasible"] is False


def test_e3_blind_provenance_matches_known_v14_actor_hashes():
    expected = {
        "low": "7d6636d9f3df0c9df64b003d5cef5abeddf07a47610218d4a74fa60e4a044a54",
        "medium": "1476ca8edf187b82ba91d225f663ad1b355958be390b7e2507b52a15a95351c4",
        "high": "cfe8f95e08677e73a9e65d98fc1745dc021e6d22c8d10bda355d9e9e456b2b1f",
    }
    for level, expected_hash in expected.items():
        provenance = _json(DATA / "blind" / level / "provenance.json")
        assert provenance["source_actor_sha256"] == expected_hash
        assert provenance["retraining_performed"] is False
        actor = Path(provenance["source_actor"])
        assert hashlib.sha256(actor.read_bytes()).hexdigest() == expected_hash


def test_e3_figures_exist_and_are_substantial():
    manifest = _json(DATA / "figure_manifest.json")
    assert manifest["visible_model"] == (
        "v15 DRM-HO Lookahead-On eval_best"
    )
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
