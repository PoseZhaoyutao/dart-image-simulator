"""Shared signal-budget calculations used by both the SNR analyser and the
image simulator.

These functions exist so that ``snr.py`` and ``simulator.py`` can never
diverge on how sky electrons, dark electrons, or aperture background
electrons are computed.  Every formula lives here exactly once.
"""

from __future__ import annotations

import math


def sky_electrons_per_px(sky_e_per_px_s: float, exposure_s: float) -> float:
    """Mean sky electrons accumulated in one pixel.

    ``sky_e_per_px_s`` has units of e-/px/s; multiplying by exposure gives
    e-/px.  This is the quantity added to *scene* before Poisson sampling,
    and the same quantity used in the aperture variance by ``snr_budget``.
    """
    return float(sky_e_per_px_s) * float(exposure_s)


def dark_electrons_per_px(dark_current_e_per_s: float, exposure_s: float) -> float:
    """Mean dark-current electrons accumulated in one pixel."""
    return float(dark_current_e_per_s) * float(exposure_s)


def aperture_background_electrons(
    aperture_pixels: float,
    sky_e_per_px_s: float,
    dark_current_e_per_s: float,
    exposure_s: float,
) -> float:
    """Total background electrons inside the photometric aperture.

    = aperture_pixels * (sky_per_px + dark_per_px).
    """
    per_px = sky_electrons_per_px(sky_e_per_px_s, exposure_s) + dark_electrons_per_px(
        dark_current_e_per_s, exposure_s
    )
    return float(aperture_pixels) * per_px


def read_noise_variance_e2_per_px(read_noise_e: float) -> float:
    """Per-pixel read-noise variance in electrons^2."""
    return float(read_noise_e) ** 2


def total_aperture_variance(
    aperture_source_e: float,
    aperture_pixels: float,
    sky_e_per_px_s: float,
    dark_current_e_per_s: float,
    read_noise_e: float,
    exposure_s: float,
    *,
    residual_prnu_variance_e2: float = 0.0,
    quantization_variance_e2: float = 0.0,
) -> float:
    """Total noise variance inside the photometric aperture (electrons^2).

    This mirrors the variance accumulation in ``snr.snr_budget`` so that the
    analytical SNR and the Monte-Carlo SNR use exactly the same expression.
    """
    variance = aperture_source_e  # source shot noise
    variance += aperture_pixels * sky_electrons_per_px(sky_e_per_px_s, exposure_s)
    variance += aperture_pixels * dark_electrons_per_px(dark_current_e_per_s, exposure_s)
    variance += aperture_pixels * read_noise_variance_e2_per_px(read_noise_e)
    variance += residual_prnu_variance_e2
    variance += quantization_variance_e2
    return variance


def analytical_snr(
    total_source_e: float,
    exposure_s: float,
    aperture_pixels: float,
    sky_e_per_px_s: float,
    dark_current_e_per_s: float,
    read_noise_e: float,
    encircled_energy: float = 1.0,
) -> float:
    """Convenience wrapper: aperture SNR for a point source.

    Returns 0.0 when the total variance is zero (no signal, no background).
    """
    aperture_source_e = float(total_source_e) * float(encircled_energy)
    variance = total_aperture_variance(
        aperture_source_e,
        aperture_pixels,
        sky_e_per_px_s,
        dark_current_e_per_s,
        read_noise_e,
        exposure_s,
    )
    if variance <= 0.0:
        return 0.0
    return aperture_source_e / math.sqrt(variance)
