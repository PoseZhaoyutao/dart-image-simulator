from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from PIL import Image

from dart_sim.measured_psf import (
    interpolate_measured_psfs,
    load_measured_psf,
    render_measured_psf,
)


def test_load_npy_psf_clips_negatives_and_normalizes(tmp_path: Path):
    path = tmp_path / "kernel.npy"
    np.save(path, np.array([[0.0, -1.0], [1.0, 3.0]]))

    model = load_measured_psf(path, negative_policy="clip", origin_xy=(0.25, 1.0))

    assert np.all(model.kernel >= 0)
    assert model.kernel.sum() == pytest.approx(1.0)
    assert model.origin_xy == pytest.approx((0.25, 1.0))


def test_negative_policy_error_rejects_kernel(tmp_path: Path):
    path = tmp_path / "kernel.fits"
    fits.writeto(path, np.array([[1.0, -0.1], [0.0, 1.0]]), overwrite=True)

    with pytest.raises(ValueError, match="negative"):
        load_measured_psf(path, negative_policy="error")


def test_lossless_image_kernel_is_supported(tmp_path: Path):
    path = tmp_path / "kernel.png"
    Image.fromarray(np.array([[0, 1], [2, 4]], dtype=np.uint16)).save(path)

    model = load_measured_psf(path)

    assert model.kernel.sum() == pytest.approx(1.0)


def test_reference_origin_is_distinct_from_flux_centroid(tmp_path: Path):
    path = tmp_path / "kernel.npy"
    np.save(path, np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 3.0], [0.0, 0.0, 0.0]]))
    model = load_measured_psf(path, origin_xy=(1.0, 1.0))

    image = render_measured_psf((21, 21), (10.0, 10.0), 100.0, model)

    assert image.sum() == pytest.approx(100.0)
    assert image[10, 10] == pytest.approx(25.0)
    assert image[10, 11] == pytest.approx(75.0)


def test_pixel_scale_resampling_remains_nonnegative_and_normalized(tmp_path: Path):
    path = tmp_path / "kernel.npy"
    np.save(path, np.ones((3, 3)))

    model = load_measured_psf(
        path,
        source_pixel_scale=2.0,
        target_pixel_scale=1.0,
    )

    assert model.kernel.shape[0] > 3
    assert np.all(model.kernel >= 0)
    assert model.kernel.sum() == pytest.approx(1.0)


def test_spatial_interpolation_is_normalized(tmp_path: Path):
    first_path = tmp_path / "a.npy"
    second_path = tmp_path / "b.npy"
    np.save(first_path, np.eye(3))
    np.save(second_path, np.fliplr(np.eye(3)))
    first = load_measured_psf(first_path)
    second = load_measured_psf(second_path)

    mixed = interpolate_measured_psfs([first, second], [0.25, 0.75])

    assert np.all(mixed.kernel >= 0)
    assert mixed.kernel.sum() == pytest.approx(1.0)
