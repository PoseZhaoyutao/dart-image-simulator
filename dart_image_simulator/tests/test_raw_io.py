from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from PIL import Image

from dart_sim.io import write_raw_restoration
from dart_sim.raw_models import RawRestorationResult


def _result():
    calibrated = np.full((8, 8), 250.0, dtype=np.float32)
    denoised = np.full((8, 8), 245.0, dtype=np.float32)
    return RawRestorationResult(
        calibrated_raw=calibrated,
        denoised_estimate=denoised,
        residual=calibrated - denoised,
        valid_mask=np.ones((8, 8), dtype=bool),
        quality_report={"preset": "standard", "noise_dn": 5.0},
        provenance={
            "product_role": "estimate",
            "truth_available": False,
            "source_role": "real_observation",
        },
    )


def test_raw_writer_uses_estimates_directory_and_truth_headers(tmp_path: Path):
    paths = write_raw_restoration(_result(), tmp_path)

    assert paths["denoised_estimate"].parent.name == "estimates"
    header = fits.getheader(paths["denoised_estimate"])
    assert header["HIERARCH PRODUCT_ROLE"] == "estimate"
    assert header["TRUTHAVL"] is False
    assert header["HIERARCH SOURCE_ROLE"] == "real_observation"
    assert paths["quality_report"].is_file()
    assert Image.open(paths["preview"]).mode == "L"


def test_raw_writer_does_not_overwrite_by_default(tmp_path: Path):
    write_raw_restoration(_result(), tmp_path)

    with pytest.raises(FileExistsError):
        write_raw_restoration(_result(), tmp_path)
