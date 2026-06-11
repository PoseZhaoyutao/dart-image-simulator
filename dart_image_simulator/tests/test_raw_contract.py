from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from PIL import Image

from dart_sim.errors import DartSimError
from dart_sim.models import TaskCapabilities
from dart_sim.raw_pipeline import load_raw_input, process_real_raw
from dart_sim.raw_pipeline import resolve_authoritative_raw_path


def test_simulation_only_mission_rejects_real_raw(tmp_path: Path):
    path = tmp_path / "raw.fits"
    fits.writeto(path, np.zeros((8, 8), dtype=np.uint16), overwrite=True)

    with pytest.raises(DartSimError, match="RAW-E001"):
        load_raw_input(path, capabilities=TaskCapabilities(real_raw=False))


def test_valid_draco_fits_contract_is_loaded(tmp_path: Path):
    path = tmp_path / "raw.fits"
    header = fits.Header()
    header["INSTRUME"] = "DRACO"
    header["EXPTIME"] = 0.1
    header["GAIN"] = 15.0
    header["FULLFRAM"] = True
    header["ORIENT"] = "detector_native"
    fits.writeto(path, np.arange(64, dtype=np.uint16).reshape(8, 8), header)

    raw = load_raw_input(path, capabilities=TaskCapabilities(real_raw=True))

    assert raw.data.dtype == np.float32
    assert raw.exposure_s == 0.1
    assert raw.gain_e_per_dn == 15.0
    assert raw.window == (0, 0, 8, 8)


def test_preview_png_is_rejected(tmp_path: Path):
    path = tmp_path / "preview.png"
    Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(path)

    with pytest.raises(DartSimError, match="RAW-E002"):
        load_raw_input(
            path,
            capabilities=TaskCapabilities(real_raw=True),
            png_metadata={
                "product_role": "preview",
                "bit_depth": 8,
                "dn_scale": 1.0,
                "exposure_s": 0.1,
                "window": [0, 0, 8, 8],
                "orientation": "detector_native",
                "instrument": "DRACO",
            },
        )


def test_lossless_png_requires_explicit_dn_mapping(tmp_path: Path):
    path = tmp_path / "raw.png"
    Image.fromarray(np.zeros((8, 8), dtype=np.uint16)).save(path)

    with pytest.raises(DartSimError, match="RAW-E002"):
        load_raw_input(
            path,
            capabilities=TaskCapabilities(real_raw=True),
            png_metadata={"instrument": "DRACO"},
        )


def test_raw_restoration_result_is_estimate_not_truth(tmp_path: Path):
    path = tmp_path / "raw.png"
    image = np.full((32, 32), 250, dtype=np.uint16)
    image[:, ::4] += 20
    Image.fromarray(image).save(path)
    raw = load_raw_input(
        path,
        capabilities=TaskCapabilities(real_raw=True),
        png_metadata={
            "product_role": "raw_dn",
            "bit_depth": 16,
            "dn_scale": 1.0,
            "exposure_s": 0.1,
            "window": [0, 0, 32, 32],
            "orientation": "detector_native",
            "instrument": "DRACO",
            "gain_e_per_dn": 15.0,
        },
    )

    result = process_real_raw(raw, preset="standard")

    np.testing.assert_allclose(
        result.residual,
        result.calibrated_raw - result.denoised_estimate,
    )
    assert result.provenance["product_role"] == "estimate"
    assert result.provenance["truth_available"] is False
    assert result.provenance["source_role"] == "real_observation"


def test_browse_png_resolves_to_sibling_scientific_fits(tmp_path: Path):
    png = tmp_path / "dart_example_raw.png"
    scientific_fits = tmp_path / "dart_example_raw.fits"
    Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(png)
    fits.writeto(scientific_fits, np.zeros((8, 8), dtype=np.float32))

    assert resolve_authoritative_raw_path(png) == scientific_fits


def test_dart_pds_float_container_accepts_explicit_raw_mapping(tmp_path: Path):
    path = tmp_path / "raw.fits"
    header = fits.Header()
    header["INSTRUME"] = "DRACO"
    header["EXPTIME"] = 0.090003543
    header["GAIN"] = "30X"
    header["CALIB"] = "OFF"
    header["WINDOWX"] = 0
    header["WINDOWY"] = 0
    header["WINDOWW"] = 8
    header["WINDOWH"] = 8
    fits.writeto(path, np.arange(64, dtype=np.float32).reshape(8, 8), header)

    raw = load_raw_input(
        path,
        capabilities=TaskCapabilities(real_raw=True),
        fits_metadata={
            "product_role": "raw_dn",
            "gain_e_per_dn": 15.0,
            "bit_depth": 16,
            "orientation": "detector_native",
        },
    )

    assert raw.exposure_s == pytest.approx(0.090003543)
    assert raw.gain_e_per_dn == 15.0
    assert raw.bit_depth == 16
