"""Electron-domain source observability and signal-to-noise calculations."""

from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from .models import DetectorConfig, ObservabilityConfig, OpticsConfig
from .photometry import electrons_from_magnitude
from .signal_budget import dark_electrons_per_px, sky_electrons_per_px


@dataclass(frozen=True)
class SNRBudget:
    total_source_e: float
    aperture_source_e: float
    sky_e_per_px: float
    dark_e_per_px: float
    read_variance_e2_per_px: float
    quantization_variance_e2: float
    residual_fpn_variance_e2: float
    aperture_pixels: float
    snr: float | None
    snr_valid: bool
    detectable: bool
    saturated: bool


def snr_budget(
    total_source_e: float,
    exposure_s: float,
    detector: DetectorConfig,
    options: ObservabilityConfig,
) -> SNRBudget:
    """Calculate the expected aperture SNR for the selected scientific product."""

    source_e = float(total_source_e)
    exposure = float(exposure_s)
    if not math.isfinite(source_e) or source_e < 0:
        raise ValueError("total_source_e must be non-negative and finite")
    if not math.isfinite(exposure) or exposure <= 0:
        raise ValueError("exposure_s must be positive and finite")

    aperture_source_e = source_e * options.encircled_energy
    aperture_pixels = float(options.aperture_pixels)
    sky_e_per_px = sky_electrons_per_px(options.sky_e_per_px_s, exposure)
    variance = aperture_source_e + aperture_pixels * sky_e_per_px

    dark_e_per_px = 0.0
    read_variance_e2_per_px = 0.0
    residual_fpn_variance_e2 = 0.0
    quantization_variance_e2 = 0.0

    if options.detection_product in {"detector_float", "raw_dn"}:
        dark_e_per_px = dark_electrons_per_px(detector.dark_current_e_per_s, exposure)
        read_variance_e2_per_px = detector.read_noise_e**2
        residual_fpn_variance_e2 = (
            options.residual_prnu_fraction * aperture_source_e
        ) ** 2 + aperture_pixels * options.residual_fpn_e_rms_per_px**2
        variance += aperture_pixels * (
            dark_e_per_px + read_variance_e2_per_px
        )
        variance += residual_fpn_variance_e2

    if options.detection_product == "raw_dn":
        quantization_variance_e2 = (
            aperture_pixels
            * (options.quantization_step_dn * detector.gain_e_per_dn) ** 2
            / 12.0
        )
        variance += quantization_variance_e2

    saturated = (
        source_e / detector.gain_e_per_dn + detector.bias_dn
        >= detector.saturation_dn
    )
    snr = aperture_source_e / math.sqrt(variance) if variance > 0 else 0.0
    snr_valid = not saturated
    detectable = saturated or snr >= options.detection_threshold_snr

    return SNRBudget(
        total_source_e=source_e,
        aperture_source_e=aperture_source_e,
        sky_e_per_px=sky_e_per_px,
        dark_e_per_px=dark_e_per_px,
        read_variance_e2_per_px=read_variance_e2_per_px,
        quantization_variance_e2=quantization_variance_e2,
        residual_fpn_variance_e2=residual_fpn_variance_e2,
        aperture_pixels=aperture_pixels,
        snr=None if saturated else snr,
        snr_valid=snr_valid,
        detectable=detectable,
        saturated=saturated,
    )


def expected_snr_for_magnitude(
    magnitude: float,
    exposure_s: float,
    optics: OpticsConfig,
    detector: DetectorConfig,
    options: ObservabilityConfig,
) -> tuple[float, SNRBudget]:
    """Convert magnitude to electrons, then evaluate the shared SNR budget."""

    electrons = electrons_from_magnitude(
        magnitude=magnitude,
        exposure_s=exposure_s,
        aperture_m=optics.aperture_m,
        throughput=optics.throughput,
        quantum_efficiency=optics.quantum_efficiency,
        zero_mag_photon_flux_m2_s=optics.zero_mag_photon_flux_m2_s,
    )
    return electrons, snr_budget(electrons, exposure_s, detector, options)


def limiting_magnitude(
    exposure_s: float,
    optics: OpticsConfig,
    detector: DetectorConfig,
    options: ObservabilityConfig,
    *,
    bright_bound: float = -10.0,
    faint_bound: float = 40.0,
    iterations: int = 80,
) -> float:
    """Return the faintest magnitude meeting the configured detection threshold."""

    bright = float(bright_bound)
    faint = float(faint_bound)
    if bright >= faint:
        raise ValueError("bright_bound must be smaller than faint_bound")
    for _ in range(iterations):
        midpoint = (bright + faint) / 2.0
        _, budget = expected_snr_for_magnitude(
            midpoint,
            exposure_s,
            optics,
            detector,
            options,
        )
        if budget.detectable:
            bright = midpoint
        else:
            faint = midpoint
    return (bright + faint) / 2.0


def magnitude_exposure_grid(
    magnitudes: Sequence[float],
    exposures_s: Sequence[float],
    optics: OpticsConfig,
    detector: DetectorConfig,
    options: ObservabilityConfig,
) -> np.ndarray:
    """Return an exposure-by-magnitude grid of expected SNR values."""

    grid = np.empty((len(exposures_s), len(magnitudes)), dtype=np.float64)
    for row, exposure_s in enumerate(exposures_s):
        for column, magnitude in enumerate(magnitudes):
            _, budget = expected_snr_for_magnitude(
                float(magnitude),
                float(exposure_s),
                optics,
                detector,
                options,
            )
            grid[row, column] = np.nan if budget.snr is None else budget.snr
    return grid


def visible_star_counts(
    magnitudes: Iterable[float],
    exposures_s: Sequence[float],
    optics: OpticsConfig,
    detector: DetectorConfig,
    options: ObservabilityConfig,
) -> np.ndarray:
    """Count detectable catalog magnitudes for each exposure."""

    values = tuple(float(value) for value in magnitudes)
    counts = []
    for exposure_s in exposures_s:
        count = 0
        for magnitude in values:
            _, budget = expected_snr_for_magnitude(
                magnitude,
                float(exposure_s),
                optics,
                detector,
                options,
            )
            count += int(budget.detectable)
        counts.append(count)
    return np.asarray(counts, dtype=np.int64)


def detection_decision(
    snr_values: Sequence[float],
    *,
    threshold: float = 5.0,
    mode: str = "deterministic",
    curve_width: float = 1.0,
    seed: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply deterministic thresholding or a seeded logistic detection curve."""

    values = np.asarray(snr_values, dtype=np.float64)
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be positive and finite")
    if not math.isfinite(curve_width) or curve_width <= 0:
        raise ValueError("curve_width must be positive and finite")
    if mode == "deterministic":
        decisions = values >= threshold
        provenance = {
            "mode": mode,
            "threshold_snr": float(threshold),
            "curve": "step",
            "curve_width": None,
            "seed": None,
        }
        return decisions, provenance
    if mode != "probabilistic":
        raise ValueError(f"unsupported detection mode: {mode!r}")

    probabilities = 1.0 / (
        1.0 + np.exp(-np.clip((values - threshold) / curve_width, -700, 700))
    )
    decisions = np.random.default_rng(seed).random(values.shape) < probabilities
    provenance = {
        "mode": mode,
        "threshold_snr": float(threshold),
        "curve": "logistic",
        "curve_width": float(curve_width),
        "seed": seed,
    }
    return decisions, provenance
