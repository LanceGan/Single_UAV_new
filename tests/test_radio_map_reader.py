from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from journal.radio_map_reader import RadioMapBundle
from journal.radio_map_v6 import Config


ROOT = Path(__file__).resolve().parents[1]
FINAL_MAP_DIR = ROOT / "simulation_final_preview_tilt12_sinr0"


def _digest(config: dict) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _write_pair(directory: Path, *, bad_config: bool = False) -> tuple[Path, Path, Path]:
    config = {
        **Config(grid_m=1000.0, samples=2).__dict__,
    }
    expected_path = directory / "expected.json"
    expected_path.write_text(json.dumps(config), encoding="utf-8")
    stored_config = dict(config)
    if bad_config:
        stored_config["sinr_threshold_db"] = 3.0
    axis = np.array([0.0, 1000.0, 2000.0])
    xx, yy = np.meshgrid(axis, axis, indexing="xy")
    outage = 0.1 + 0.6 * xx / 2000.0 + 0.2 * yy / 2000.0
    mean_snr = 2.0 + xx / 1000.0 + yy / 2000.0
    sector_snr = mean_snr[..., None] - 0.1 * np.arange(12)[None, None, :]
    sector_los = np.zeros_like(sector_snr, dtype=bool)
    sector_los[..., 0] = True
    selected_g2a = np.full(outage.shape, 3, dtype=np.int64)
    sector_outage = np.zeros_like(sector_snr)
    sector_outage[..., 3] = outage
    metadata = {
        "kind": "G2A",
        "version": "test",
        "config": stored_config,
        "geometry_sha256": "geometry",
        "config_sha256": _digest(stored_config),
    }
    metadata_json = np.array(json.dumps(metadata, sort_keys=True))
    g2a_path = directory / "RadioMap_G2A.npz"
    a2g_path = directory / "RadioMap_A2G.npz"
    np.savez_compressed(
        g2a_path,
        outage_probability=outage,
        coverage_probability=1.0 - outage,
        selected_sector=selected_g2a,
        sector_outage_pilot=sector_outage,
        sector_outage_evaluation=sector_outage,
        ideal_instantaneous_best_outage=outage,
        expected_sinr_lower_bound_linear=np.max(sector_snr, axis=2),
        sector_sinr_lower_bound_linear=sector_snr,
        sector_mean_received_power_w=sector_snr,
        sector_los=sector_los,
        x_m=axis,
        y_m=axis,
        metadata_json=metadata_json,
    )
    metadata["kind"] = "A2G"
    np.savez_compressed(
        a2g_path,
        mean_snr_linear=mean_snr,
        mean_snr_db=10.0 * np.log10(mean_snr),
        selected_sector=np.full(outage.shape, 0, dtype=np.int64),
        sector_mean_snr_linear=sector_snr,
        sector_los=sector_los,
        x_m=axis,
        y_m=axis,
        metadata_json=np.array(json.dumps(metadata, sort_keys=True)),
    )
    return g2a_path, a2g_path, expected_path


def test_reader_bilinear_query_and_linear_snr_interpolation(tmp_path):
    paths = _write_pair(tmp_path)
    bundle = RadioMapBundle.load(*paths[:2], expected_config_path=paths[2])

    g2a = bundle.query_g2a(np.array([500.0, 500.0]))
    assert g2a.outage_probability == pytest.approx(0.3)
    assert g2a.coverage_probability == pytest.approx(0.7)
    assert g2a.selected_sector == 3
    assert not g2a.boundary_clipped

    a2g = bundle.query_a2g(np.array([500.0, 500.0, 100.0]))
    assert a2g.mean_snr_linear == pytest.approx(2.75)
    assert a2g.mean_snr_db == pytest.approx(10.0 * np.log10(2.75))
    np.testing.assert_allclose(
        a2g.sector_mean_snr_linear, 2.75 - 0.1 * np.arange(12)
    )
    assert a2g.selected_sector == 0


def test_reader_clips_and_records_out_of_bounds_queries(tmp_path):
    paths = _write_pair(tmp_path)
    bundle = RadioMapBundle.load(*paths[:2], expected_config_path=paths[2])

    query = bundle.query_g2a(np.array([-10.0, 2500.0]))
    assert query.boundary_clipped
    assert (query.x_m, query.y_m) == (0.0, 2000.0)
    assert bundle.boundary_clipped_queries == 1
    assert bundle.last_clipped_query == {
        "requested_m": [-10.0, 2500.0],
        "applied_m": [0.0, 2000.0],
    }


def test_instantaneous_sample_selects_best_realized_sector(tmp_path):
    paths = _write_pair(tmp_path)
    bundle = RadioMapBundle.load(*paths[:2], expected_config_path=paths[2])

    sample = bundle.sample_a2g_instantaneous(
        np.array([1000.0, 1000.0]), np.random.default_rng(7)
    )
    assert sample.selected_sector == int(np.argmax(sample.instantaneous_sector_snr_linear))
    assert sample.instantaneous_snr_linear == pytest.approx(
        sample.instantaneous_sector_snr_linear[sample.selected_sector]
    )
    assert sample.instantaneous_rate_mb_s >= 0.0
    assert bundle.sector_events == 1


def test_reader_rejects_nonfrozen_config(tmp_path):
    paths = _write_pair(tmp_path, bad_config=True)
    with pytest.raises(ValueError, match="frozen config"):
        RadioMapBundle.load(*paths[:2], expected_config_path=paths[2])


@pytest.mark.skipif(
    not (FINAL_MAP_DIR / "RadioMap_G2A.npz").exists(),
    reason="final generated map pair is not present",
)
def test_final_map_pair_matches_frozen_config_and_shapes():
    bundle = RadioMapBundle.load(
        FINAL_MAP_DIR / "RadioMap_G2A.npz",
        FINAL_MAP_DIR / "RadioMap_A2G.npz",
    )
    summary = bundle.summary()
    assert summary["grid_shape"] == [401, 401]
    assert summary["grid_m"] == 5.0
    assert 0.0 <= summary["outage_probability_median"] <= 1.0
    assert summary["a2g_mean_snr_db_range"][1] < 200.0
