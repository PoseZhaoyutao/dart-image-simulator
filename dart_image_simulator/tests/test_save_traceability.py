"""Tests for save logic, run manifest, hash verification, and Gaia query records.

These tests verify that:
- write_run produces a run_manifest.json with all required fields.
- SHA-256 hash verification catches corrupted saves.
- Config hash excludes the deterministic toggle (run-mode, not physics).
- GaiaQueryRecord captures full query provenance.
- Layer hashes computed by services match actual frame data.
- Unique directory naming prevents silent overwrites.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from dart_sim.config import load_config
from dart_sim.gaia import build_gaia_pixel_catalog, GaiaQueryRecord
from dart_sim.io import write_run, _verify_saved_hash
from dart_sim.services import _config_hash, _compute_layer_hashes, _generate_run_id
from dart_sim.simulator import Simulator


def _base_config(**overrides) -> dict:
    cfg = {
        "dimensions": [32, 32],
        "seed": 42,
        "exposure_ms": 50,
        "detector": {
            "gain_e_per_dn": 1.0,
            "read_noise_e": 5.0,
            "dark_current_e_per_s": 2.0,
            "saturation_dn": 65535,
            "bias_dn": 100.0,
            "quantize": True,
        },
        "observability": {
            "sky_e_per_px_s": 10.0,
            "aperture_pixels": 25.0,
            "encircled_energy": 1.0,
        },
        "psf": {"model": "gaussian_integrated", "sigma_px": 1.0},
        "targets": [{
            "name": "t",
            "model": "fixed_pixel",
            "x": 16.0,
            "y": 16.0,
            "signal_electrons": 5000,
        }],
    }
    cfg.update(overrides)
    return cfg


def _run_sim(mapping: dict):
    config = load_config(mapping)
    return Simulator(config).run()


# ---------------------------------------------------------------------------
# Test: manifest is written with all required fields
# ---------------------------------------------------------------------------

def test_manifest_contains_all_required_fields(tmp_path):
    """run_manifest.json must include run_id, config_hash, layer_hashes, etc."""
    result = _run_sim(_base_config())
    run_id = "test_run_001"
    config_hash = "abc123"
    layer_hashes = _compute_layer_hashes(result)

    paths = write_run(
        result,
        tmp_path,
        run_id=run_id,
        config_hash=config_hash,
        layer_hashes=layer_hashes,
        seed=42,
        sky_e_per_px_s=10.0,
    )

    manifest_path = paths["run_manifest"]
    assert manifest_path.is_file(), "run_manifest.json must exist"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    required_keys = {
        "run_id", "created_at_utc", "seed", "config_sha256",
        "sky_e_per_px_s", "frames", "files", "save_verified",
    }
    assert required_keys.issubset(manifest.keys()), (
        f"manifest missing keys: {required_keys - manifest.keys()}"
    )
    assert manifest["run_id"] == run_id
    assert manifest["config_sha256"] == config_hash
    assert manifest["seed"] == 42
    assert manifest["sky_e_per_px_s"] == 10.0
    assert len(manifest["frames"]) == len(result.frames)
    for frame_entry in manifest["frames"]:
        assert "scene_float_sha256" in frame_entry
        assert "detector_float_sha256" in frame_entry
        assert "raw_dn_sha256" in frame_entry


# ---------------------------------------------------------------------------
# Test: hash verification detects corruption
# ---------------------------------------------------------------------------

def test_hash_verification_detects_corruption(tmp_path):
    """_verify_saved_hash returns False when FITS data is tampered."""
    result = _run_sim(_base_config())
    layer_hashes = _compute_layer_hashes(result)
    expected_hash = layer_hashes[0]["scene_float_sha256"]

    paths = write_run(
        result, tmp_path,
        layer_hashes=layer_hashes,
    )

    fits_path = Path(paths["scene_float"][0])
    # Verify before corruption
    assert _verify_saved_hash(fits_path, expected_hash) is True

    # Corrupt the FITS file by overwriting with different data
    from astropy.io import fits
    fake_hdu = fits.PrimaryHDU(np.zeros((32, 32), dtype=np.float32))
    fake_hdu.writeto(fits_path, overwrite=True)

    # Should now fail verification
    assert _verify_saved_hash(fits_path, expected_hash) is False


# ---------------------------------------------------------------------------
# Test: config hash excludes deterministic flag
# ---------------------------------------------------------------------------

def test_config_hash_excludes_deterministic_flag():
    """Two configs with identical physics but different deterministic flags
    must share the same config hash."""
    mapping = _base_config()
    config_normal = load_config(mapping)
    config_det = load_config({**mapping, "deterministic": True})

    hash_normal = _config_hash(config_normal)
    hash_det = _config_hash(config_det)

    assert hash_normal == hash_det, (
        "config hash should exclude the deterministic toggle "
        "(it is a run-mode flag, not a physical parameter)"
    )


# ---------------------------------------------------------------------------
# Test: config hash changes when sky changes
# ---------------------------------------------------------------------------

def test_config_hash_changes_with_sky():
    """Different sky_e_per_px_s must produce different config hashes."""
    config_a = load_config(_base_config(observability={
        "sky_e_per_px_s": 0.0, "aperture_pixels": 25.0, "encircled_energy": 1.0,
    }))
    config_b = load_config(_base_config(observability={
        "sky_e_per_px_s": 50.0, "aperture_pixels": 25.0, "encircled_energy": 1.0,
    }))
    assert _config_hash(config_a) != _config_hash(config_b)


# ---------------------------------------------------------------------------
# Test: layer hashes match actual frame data
# ---------------------------------------------------------------------------

def test_layer_hashes_match_actual_data():
    """_compute_layer_hashes must produce SHA-256 matching frame data."""
    result = _run_sim(_base_config())
    hashes = _compute_layer_hashes(result)

    for i, frame in enumerate(result.frames):
        expected_scene = hashlib.sha256(
            frame.scene_float.tobytes()
        ).hexdigest()
        expected_det = hashlib.sha256(
            frame.detector_float.tobytes()
        ).hexdigest()
        expected_raw = hashlib.sha256(
            frame.raw_dn.tobytes()
        ).hexdigest()

        assert hashes[i]["scene_float_sha256"] == expected_scene
        assert hashes[i]["detector_float_sha256"] == expected_det
        assert hashes[i]["raw_dn_sha256"] == expected_raw


# ---------------------------------------------------------------------------
# Test: run_id is unique
# ---------------------------------------------------------------------------

def test_run_id_is_unique():
    """_generate_run_id must produce unique IDs."""
    ids = {_generate_run_id() for _ in range(100)}
    assert len(ids) == 100, "run_ids must be unique"


# ---------------------------------------------------------------------------
# Test: unique directory prevents silent overwrite
# ---------------------------------------------------------------------------

def test_unique_directory_prevents_overwrite(tmp_path):
    """Two saves to the same parent must land in different directories."""
    result = _run_sim(_base_config())

    dir1 = tmp_path / "run_001"
    dir2 = tmp_path / "run_002"
    write_run(result, dir1)
    write_run(result, dir2)

    assert dir1 != dir2
    assert (dir1 / "run_manifest.json").is_file()
    assert (dir2 / "run_manifest.json").is_file()


# ---------------------------------------------------------------------------
# Test: save_verified is True for correct save
# ---------------------------------------------------------------------------

def test_save_verified_true_for_correct_save(tmp_path):
    """write_run should set save_verified=True when hash matches."""
    result = _run_sim(_base_config())
    layer_hashes = _compute_layer_hashes(result)

    paths = write_run(
        result, tmp_path,
        layer_hashes=layer_hashes,
    )

    manifest = json.loads(
        (tmp_path / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["save_verified"] is True


# ---------------------------------------------------------------------------
# Test: GaiaQueryRecord captures full provenance
# ---------------------------------------------------------------------------

def test_gaia_query_record_captures_provenance():
    """build_gaia_pixel_catalog with return_record=True must return a
    GaiaQueryRecord with all provenance fields populated."""
    from dart_sim.gaia import pixel_scale_rad

    center_ra, center_dec = 307.55, -17.56
    width = height = 1024
    scale = pixel_scale_rad(13.0, 2.6283343)

    fake_stars = [
        (307.55, -17.56, 8.0),
        (307.56, -17.55, 12.0),
        (307.54, -17.57, 16.0),  # mag 16 > 15 limit -> filtered out by fetch
    ]

    def fake_fetch(ra, dec, radius, mag_limit, row_limit):
        return [s for s in fake_stars if s[2] < mag_limit][:row_limit]

    rows, record = build_gaia_pixel_catalog(
        center_ra, center_dec, 0.2, 15.0,
        width, height, scale,
        fetch=fake_fetch,
        return_record=True,
        cache_key=("test", 307.55, -17.56),
        cache_hit=False,
    )

    assert isinstance(record, GaiaQueryRecord)
    assert record.center_ra_deg == 307.55
    assert record.center_dec_deg == -17.56
    assert record.radius_deg == 0.2
    assert record.mag_limit == 15.0
    assert record.raw_row_count == 2  # only 2 stars < 15.0 mag
    assert record.filtered_row_count == len(rows)
    assert len(record.result_hash) == 64  # SHA-256 hex
    assert record.cache_key == ("test", 307.55, -17.56)
    assert record.cache_hit is False


# ---------------------------------------------------------------------------
# Test: GaiaQueryRecord hash is deterministic for same stars
# ---------------------------------------------------------------------------

def test_gaia_query_record_hash_deterministic():
    """Same star list must produce the same result_hash."""
    from dart_sim.gaia import pixel_scale_rad, _stars_hash

    stars = [(307.55, -17.56, 8.0), (307.56, -17.55, 12.0)]
    hash1 = _stars_hash(stars)
    hash2 = _stars_hash(stars)
    assert hash1 == hash2

    different_stars = [(307.55, -17.56, 8.0), (307.56, -17.55, 13.0)]
    hash3 = _stars_hash(different_stars)
    assert hash1 != hash3
