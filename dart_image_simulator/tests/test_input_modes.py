import numpy as np
from astropy.io import fits

from dart_sim.input_modes import load_template_metadata


def test_template_mode_inherits_metadata_without_copying_pixels(tmp_path):
    path = tmp_path / "template.fits"
    header = fits.Header()
    header["EXPTIME"] = 0.09
    header["GAIN"] = "30X"
    header["BORERA"] = 310.0
    header["BOREDEC"] = -17.0
    header["DETTEMP1"] = -20.0
    header["PXMRAD"] = 4.95
    header["WINDOWX"] = 2
    header["WINDOWY"] = 3
    header["WINDOWW"] = 20
    header["WINDOWH"] = 16
    header["MISPXVAL"] = -32768
    header["PXOUTWIN"] = 32767
    fits.writeto(path, np.full((24, 32), 999, dtype=np.float32), header, overwrite=True)

    metadata = load_template_metadata(path)

    assert metadata.shape == (24, 32)
    assert metadata.exposure_s == 0.09
    assert metadata.gain_label == "30X"
    assert metadata.window == (2, 3, 20, 16)
    assert metadata.background is None


def test_template_background_transfer_is_explicit(tmp_path):
    path = tmp_path / "template.fits"
    fits.writeto(path, np.full((8, 8), 7, dtype=np.float32), overwrite=True)
    metadata = load_template_metadata(path, transfer_background=True)
    assert metadata.background.mean() == 7
