"""RAW folder batch processing: per-file output, originals never modified."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from dart_sim.raw_batch import (
    default_dest,
    discover_raw_inputs,
    process_raw_folder,
)


def _raw_fixture(path: Path, instrument: str = "DRACO") -> None:
    header = fits.Header()
    header["INSTRUME"] = instrument
    header["EXPTIME"] = 0.1
    header["GAIN"] = 15.0
    header["FULLFRAM"] = True
    header["ORIENT"] = "detector_native"
    fits.writeto(path, np.arange(256, dtype=np.uint16).reshape(16, 16), header)


def test_process_folder_writes_per_file_and_keeps_originals(tmp_path):
    for i in range(3):
        _raw_fixture(tmp_path / f"dart_{i:03d}_raw.fits")
    before = {p.name: p.read_bytes() for p in tmp_path.glob("*_raw.fits")}

    report = process_raw_folder(tmp_path)

    assert report.ok
    assert len(report.processed) == 3
    dest = default_dest(tmp_path)
    for i in range(3):
        est = dest / f"dart_{i:03d}_raw" / "estimates" / "denoised_estimate.fits"
        assert est.is_file()
    after = {p.name: p.read_bytes() for p in tmp_path.glob("*_raw.fits")}
    assert before == after  # originals untouched


def test_discover_dedupes_browse_png_against_fits(tmp_path):
    _raw_fixture(tmp_path / "dart_000_raw.fits")
    (tmp_path / "dart_000_raw.png").write_bytes(b"browse-only")
    inputs = discover_raw_inputs(tmp_path)
    assert [p.name for p in inputs] == ["dart_000_raw.fits"]


def test_process_folder_custom_dest(tmp_path):
    _raw_fixture(tmp_path / "dart_000_raw.fits")
    dest = tmp_path / "elsewhere"
    report = process_raw_folder(tmp_path, dest)
    assert report.ok
    assert (dest / "dart_000_raw" / "estimates" / "denoised_estimate.fits").is_file()


def test_process_folder_isolates_failures(tmp_path):
    _raw_fixture(tmp_path / "dart_000_raw.fits")
    # an invalid (3-D) array is rejected by the loader regardless of metadata
    fits.writeto(
        tmp_path / "broken_raw.fits",
        np.zeros((2, 16, 16), dtype=np.uint16),
        fits.Header(),
    )
    report = process_raw_folder(tmp_path)
    assert len(report.processed) == 1
    assert len(report.failed) == 1
    assert not report.ok


def test_process_folder_empty_is_not_ok(tmp_path):
    report = process_raw_folder(tmp_path)
    assert report.outcomes == []
    assert not report.ok
