"""Flux-normalized point spread functions."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import shift
from scipy.special import erf, j1

from .models import PSFConfig
from .measured_psf import load_measured_psf, render_measured_psf


def _normalize(image: np.ndarray, total_flux: float) -> np.ndarray:
    total = float(image.sum())
    if total <= 0:
        return np.zeros_like(image, dtype=np.float64)
    return np.asarray(image, dtype=np.float64) * (float(total_flux) / total)


def _integrated_gaussian(shape, center_xy, sigma):
    height, width = shape
    x, y = map(float, center_xy)
    inv = 1.0 / (math.sqrt(2.0) * sigma)
    xe = np.arange(width + 1, dtype=float) - 0.5
    ye = np.arange(height + 1, dtype=float) - 0.5
    xp = 0.5 * (erf((xe[1:] - x) * inv) - erf((xe[:-1] - x) * inv))
    yp = 0.5 * (erf((ye[1:] - y) * inv) - erf((ye[:-1] - y) * inv))
    return np.outer(yp, xp)


def _sampled_profile(shape, center_xy, config):
    yy, xx = np.indices(shape, dtype=float)
    dx = xx - float(center_xy[0])
    dy = yy - float(center_xy[1])
    if config.model == "gaussian_elliptical":
        angle = math.radians(config.angle_deg)
        u = dx * math.cos(angle) + dy * math.sin(angle)
        v = -dx * math.sin(angle) + dy * math.cos(angle)
        sx = config.sigma_x_px or config.sigma_px
        sy = config.sigma_y_px or config.sigma_px
        return np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2))
    if config.model == "moffat":
        radius2 = dx**2 + dy**2
        return (1.0 + radius2 / config.alpha_px**2) ** (-config.beta)
    if config.model == "airy":
        radius = np.hypot(dx, dy)
        scale = max(config.sigma_px, 1e-6)
        z = math.pi * radius / scale
        out = np.ones_like(radius)
        mask = z != 0
        out[mask] = (2.0 * j1(z[mask]) / z[mask]) ** 2
        return out
    raise ValueError(f"unsupported sampled PSF: {config.model}")


def render_psf(
    shape: tuple[int, int],
    center_xy: tuple[float, float],
    total_flux: float,
    config: PSFConfig,
) -> np.ndarray:
    """Render one PSF into a full-frame float64 array."""
    if not math.isfinite(total_flux) or total_flux < 0:
        raise ValueError("total flux must be non-negative and finite")
    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError("shape must contain positive height and width")
    if total_flux == 0:
        return np.zeros(shape, dtype=np.float64)
    if config.model == "measured":
        model = load_measured_psf(
            config.measured_path,
            origin_xy=(
                None
                if config.measured_origin_x is None
                or config.measured_origin_y is None
                else (config.measured_origin_x, config.measured_origin_y)
            ),
            source_pixel_scale=config.measured_source_pixel_scale,
            target_pixel_scale=config.measured_target_pixel_scale,
            interpolation=config.measured_interpolation,
            negative_policy=config.measured_negative_policy,
        )
        return render_measured_psf(shape, center_xy, total_flux, model)
    if config.model == "gaussian_integrated":
        profile = _integrated_gaussian(shape, center_xy, config.sigma_px)
    elif config.model == "motion":
        base = _integrated_gaussian(shape, center_xy, config.sigma_px)
        profile = np.zeros(shape, dtype=np.float64)
        for fraction in np.linspace(-0.5, 0.5, config.motion_steps):
            profile += shift(
                base,
                (fraction * config.motion_dy_px, fraction * config.motion_dx_px),
                order=1,
                mode="constant",
                prefilter=False,
            )
    else:
        profile = _sampled_profile(shape, center_xy, config)
    return _normalize(profile, total_flux)
