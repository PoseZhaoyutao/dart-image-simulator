import numpy as np
import pytest

from dart_sim.models import PSFConfig
from dart_sim.psf import render_psf


def _centroid(image):
    yy, xx = np.indices(image.shape, dtype=float)
    total = image.sum()
    return float((image * xx).sum() / total), float((image * yy).sum() / total)


def test_integrated_gaussian_preserves_flux_and_subpixel_center():
    image = render_psf(
        (64, 64),
        (30.35, 20.72),
        1200.0,
        PSFConfig(model="gaussian_integrated", sigma_px=1.15),
    )
    assert image.dtype == np.float64
    assert image.sum() == pytest.approx(1200.0, rel=1e-8)
    assert _centroid(image) == pytest.approx((30.35, 20.72), abs=2e-5)


@pytest.mark.parametrize(
    ("model", "extra"),
    [
        ("gaussian_elliptical", {"sigma_x_px": 1.5, "sigma_y_px": 0.8, "angle_deg": 25}),
        ("moffat", {"alpha_px": 1.2, "beta": 3.5}),
        ("airy", {"wavelength_m": 550e-9}),
        ("motion", {"motion_dx_px": 3.0, "motion_dy_px": -1.0}),
    ],
)
def test_all_psf_models_are_finite_and_flux_normalized(model, extra):
    config = PSFConfig(model=model, sigma_px=1.0, **extra)
    image = render_psf((81, 81), (40.2, 39.7), 500.0, config)
    assert np.isfinite(image).all()
    assert image.sum() == pytest.approx(500.0, rel=2e-4)


def test_psf_rejects_negative_flux():
    with pytest.raises(ValueError, match="flux"):
        render_psf((16, 16), (8, 8), -1.0, PSFConfig())


def test_render_psf_supports_measured_kernel(tmp_path):
    path = tmp_path / "kernel.npy"
    np.save(path, np.array([[0.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 0.0]]))

    image = render_psf(
        (32, 32),
        (15.5, 16.5),
        200.0,
        PSFConfig(
            model="measured",
            measured_path=str(path),
            measured_origin_x=1.0,
            measured_origin_y=1.0,
        ),
    )

    assert image.sum() == pytest.approx(200.0)
    assert np.all(image >= 0)
