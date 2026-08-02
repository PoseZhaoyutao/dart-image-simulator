"""Resolved (extended) body rendering for close-range targets.

When a target's angular size exceeds roughly one pixel it is no longer a point
source: near impact the body fills (and overflows) the frame. This module
derives the angular radius from the physical radius and observer range, and
renders a limb-darkened, phase-illuminated disk normalised to the same total
flux the point path would have used. Far targets stay points (handled by the
caller); this is only invoked once the resolved threshold is crossed.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter

# A source is treated as resolved once its angular radius reaches this many
# pixels; below it the point-spread function adequately describes the source.
RESOLVED_THRESHOLD_PX = 0.75


def angular_radius_px(
    radius_km: float | None,
    distance_km: float | None,
    pixel_scale_rad: float,
) -> float:
    """Angular radius of a body of ``radius_km`` at ``distance_km`` in pixels."""

    if (
        radius_km is None
        or distance_km is None
        or float(distance_km) <= 0.0
        or float(pixel_scale_rad) <= 0.0
    ):
        return 0.0
    return (float(radius_km) / float(distance_km)) / float(pixel_scale_rad)


def render_resolved_body(
    shape: tuple[int, int],
    center_xy: tuple[float, float],
    radius_px: float,
    total_flux: float,
    *,
    psf_sigma_px: float = 0.0,
    phase_angle_rad: float = 0.0,
    sun_position_angle_rad: float = 0.0,
    limb_darkening: float = 0.3,
) -> np.ndarray:
    """Render a limb-darkened, phase-illuminated sphere as a float64 image.

    The sphere is viewed along +z (toward the observer); the Sun lies at phase
    angle ``phase_angle_rad`` from the observer with image-plane azimuth
    ``sun_position_angle_rad``. Surface brightness follows a clipped Lambertian
    ``max(0, n·s)`` so the terminator (crescent/gibbous) emerges naturally, and
    the result is normalised so its sum equals ``total_flux`` and softened by the
    PSF width for a realistic limb.
    """

    if float(total_flux) <= 0.0 or float(radius_px) <= 0.0:
        return np.zeros(shape, dtype=np.float64)
    cx, cy = float(center_xy[0]), float(center_xy[1])
    yy, xx = np.indices(shape, dtype=float)
    x = (xx - cx) / float(radius_px)
    y = (yy - cy) / float(radius_px)
    r2 = x * x + y * y
    inside = r2 <= 1.0
    zc = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))  # surface normal z, toward observer

    a = float(phase_angle_rad)
    b = float(sun_position_angle_rad)
    sx, sy, sz = math.sin(a) * math.cos(b), math.sin(a) * math.sin(b), math.cos(a)
    cos_inc = x * sx + y * sy + zc * sz  # n · sun  (Lambertian incidence)
    bright = np.where(inside, np.clip(cos_inc, 0.0, None), 0.0)
    if limb_darkening:
        bright *= 1.0 - limb_darkening + limb_darkening * zc

    total = float(bright.sum())
    if total <= 0.0:
        # Fully unlit geometry (phase ~ pi): fall back to a faint uniform disk.
        bright = np.where(inside, 1.0, 0.0)
        total = float(bright.sum())
        if total <= 0.0:
            return np.zeros(shape, dtype=np.float64)

    disk = bright * (float(total_flux) / total)
    if psf_sigma_px and float(psf_sigma_px) > 0.0:
        disk = gaussian_filter(disk, sigma=float(psf_sigma_px), mode="constant")
    return disk
