import json
from pathlib import Path

import numpy as np
from astropy.io import fits

from dart_sim.geometry import CameraProjection
from dart_sim.models import DetectorConfig, ObservabilityConfig, OpticsConfig
from dart_sim.tycho2 import (
    build_projected_subset,
    build_tycho2_cache,
    load_tycho2_cache,
    write_projected_subset,
)


def _row(source_id: str, ra: float, dec: float, vt: float) -> str:
    fields = [""] * 32
    fields[0] = source_id
    fields[1] = " "
    fields[2] = f"{ra:.8f}"
    fields[3] = f"{dec:.8f}"
    fields[4] = "0"
    fields[5] = "0"
    fields[17] = f"{vt + 0.5:.3f}"
    fields[19] = f"{vt:.3f}"
    return "|".join(fields)


def test_cache_metadata_and_scientific_hash_are_deterministic(tmp_path: Path):
    source = tmp_path / "tyc2.dat.00"
    source.write_text(
        _row("0001 00001 1", 0.0, 0.0, 8.0)
        + "\n"
        + _row("0001 00002 1", 1.0, 0.0, 9.0)
        + "\n",
        encoding="ascii",
    )
    first_path = tmp_path / "first.sqlite"
    second_path = tmp_path / "second.sqlite"

    first = build_tycho2_cache([source], first_path, created_at="2026-01-01T00:00:00Z")
    second = build_tycho2_cache([source], second_path, created_at="2026-02-01T00:00:00Z")

    assert first["record_count"] == 2
    assert first["source_release"] == "I/259 Tycho-2"
    assert first["parser_schema_version"]
    assert first["magnitude_conversion_version"]
    assert first["source_file_sha256"] == second["source_file_sha256"]
    assert first["scientific_hash"] == second["scientific_hash"]
    assert first["creation_time_utc"] != second["creation_time_utc"]
    records, loaded = load_tycho2_cache(first_path)
    assert len(records) == 2
    assert loaded["scientific_hash"] == first["scientific_hash"]


def test_cache_build_is_atomic_and_skips_malformed_rows_when_requested(tmp_path: Path):
    source = tmp_path / "tyc2.dat.00"
    source.write_text(
        _row("0001 00001 1", 0.0, 0.0, 8.0) + "\nmalformed\n",
        encoding="ascii",
    )
    output = tmp_path / "cache.sqlite"

    metadata = build_tycho2_cache([source], output, on_malformed="skip")

    assert output.exists()
    assert metadata["record_count"] == 1
    assert metadata["rejected_count"] == 1
    assert not list(tmp_path.glob("*.tmp"))


def test_projected_subset_applies_fov_and_shared_snr(tmp_path: Path):
    source = tmp_path / "tyc2.dat.00"
    source.write_text(
        _row("0001 00001 1", 0.0, 0.0, 8.0)
        + "\n"
        + _row("0001 00002 1", 10.0, 0.0, 16.0)
        + "\n",
        encoding="ascii",
    )
    cache = tmp_path / "cache.sqlite"
    build_tycho2_cache([source], cache)
    records, _ = load_tycho2_cache(cache)
    camera = CameraProjection(
        focal_length_m=0.1,
        pixel_pitch_x_m=0.001,
        pixel_pitch_y_m=0.001,
        principal_x=50.0,
        principal_y=50.0,
    )
    camera_to_j2000 = np.array(
        [
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )

    rows = build_projected_subset(
        records,
        epoch=2000.0,
        exposure_s=0.01,
        camera_to_j2000=camera_to_j2000,
        camera=camera,
        image_width=100,
        image_height=100,
        optics=OpticsConfig(),
        detector=DetectorConfig(read_noise_e=5.0),
        observability=ObservabilityConfig(detection_threshold_snr=5.0),
    )

    assert rows[0]["catalog_id"] == "TYC 1-1-1"
    assert rows[0]["in_fov"]
    assert rows[0]["detectable"]
    assert rows[0]["rejection_reason"] == ""
    assert not rows[1]["in_fov"] or not rows[1]["detectable"]
    assert rows[1]["rejection_reason"]


def test_cache_metadata_is_json_serializable(tmp_path: Path):
    source = tmp_path / "tyc2.dat.00"
    source.write_text(_row("0001 00001 1", 0.0, 0.0, 8.0) + "\n", encoding="ascii")
    metadata = build_tycho2_cache([source], tmp_path / "cache.sqlite")

    json.dumps(metadata)


def test_projected_subset_writes_csv_and_fits_tables(tmp_path: Path):
    rows = [
        {
            "catalog_id": "TYC 1-1-1",
            "ra_deg": 1.0,
            "dec_deg": 2.0,
            "epoch_utc": "2000.0",
            "source_magnitude": 8.1,
            "converted_magnitude": 8.0,
            "x": 10.5,
            "y": 11.5,
            "expected_electrons": 100.0,
            "snr": 9.0,
            "snr_valid": True,
            "in_fov": True,
            "detectable": True,
            "saturated": False,
            "rendered": True,
            "rejection_reason": "",
        }
    ]

    outputs = write_projected_subset(
        rows,
        tmp_path / "stars.csv",
        tmp_path / "stars.fits",
    )

    assert outputs["csv"].read_text(encoding="utf-8").startswith(
        "catalog_id,ra_deg,dec_deg,epoch_utc"
    )
    with fits.open(outputs["fits"]) as hdus:
        assert hdus[1].header["EXTNAME"] == "TYCHO2"
        assert hdus[1].data["catalog_id"][0].strip() == "TYC 1-1-1"
