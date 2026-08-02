"""Explicit detector stages for ideal, floating-point, and integer products."""

from __future__ import annotations

import numpy as np

from .models import DetectorConfig
from .products import DetectorProducts
from .signal_budget import dark_electrons_per_px


def sample_electron_response(
    scene_electrons: np.ndarray,
    exposure_s: float,
    config: DetectorConfig,
    rng: np.random.Generator,
    *,
    deterministic: bool = False,
) -> np.ndarray:
    """Sample photon, dark-current, and PRNU response in electrons.

    When *deterministic* is True, returns the expected electron count
    (scene + dark) without Poisson sampling or PRNU.  This produces a
    noise-free "mean image" useful for debugging and SNR validation.
    """

    expected = np.clip(np.asarray(scene_electrons, dtype=np.float64), 0, None)
    expected = expected + dark_electrons_per_px(
        config.dark_current_e_per_s, float(exposure_s)
    )
    if deterministic:
        return expected
    electrons = rng.poisson(expected).astype(np.float64)
    if config.prnu_fraction:
        electrons *= 1.0 + rng.normal(0, config.prnu_fraction, electrons.shape)
    return electrons


def electrons_to_detector_dn(
    electrons: np.ndarray,
    config: DetectorConfig,
    rng: np.random.Generator,
    *,
    deterministic: bool = False,
) -> np.ndarray:
    """Convert sampled electrons to floating DN without clipping or quantization.

    When *deterministic* is True, only applies gain and bias — no FPN,
    read noise, or hot pixels — yielding the expected DN value.
    """

    dn = np.asarray(electrons, dtype=np.float64) / config.gain_e_per_dn
    dn += config.bias_dn
    if deterministic:
        return dn
    if config.row_fpn_dn:
        dn += rng.normal(0, config.row_fpn_dn, (dn.shape[0], 1))
    if config.row_half_offset_dn:
        split = dn.shape[0] // 2
        dn[:split] += config.row_half_offset_dn
        dn[split:] -= config.row_half_offset_dn
    if config.column_fpn_dn:
        dn += rng.normal(0, config.column_fpn_dn, (1, dn.shape[1]))
    if config.read_noise_e:
        dn += rng.normal(
            0,
            config.read_noise_e / config.gain_e_per_dn,
            dn.shape,
        )
    if config.hot_pixel_fraction:
        hot = rng.random(dn.shape) < config.hot_pixel_fraction
        dn[hot] = config.saturation_dn
    return dn


def quantize_raw_dn(
    detector_dn: np.ndarray,
    config: DetectorConfig,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Apply saturation, ADC range, quantization, and optional validity mask."""

    adc_max = min(config.saturation_dn, float(2**config.adc_bits - 1))
    clipped = np.clip(np.asarray(detector_dn, dtype=np.float64), 0, adc_max)
    quantized = np.rint(clipped)
    dtype = np.uint16 if config.adc_bits <= 16 else np.uint32
    raw = quantized.astype(dtype)
    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape != raw.shape:
            raise ValueError("valid_mask shape must match detector data")
        raw = raw.copy()
        raw[~mask] = 0
    return raw


def simulate_detector_products(
    scene_electrons: np.ndarray,
    exposure_s: float,
    config: DetectorConfig,
    *,
    seed: int | None = None,
    valid_mask: np.ndarray | None = None,
    deterministic: bool = False,
) -> DetectorProducts:
    """Generate all products from one random detector realization."""

    scene_float = np.asarray(scene_electrons, dtype=np.float32)
    rng = np.random.default_rng(seed)
    electrons = sample_electron_response(
        scene_float, exposure_s, config, rng, deterministic=deterministic
    )
    detector_float = electrons_to_detector_dn(
        electrons, config, rng, deterministic=deterministic
    ).astype(np.float32)
    raw_dn = quantize_raw_dn(detector_float, config, valid_mask)
    return DetectorProducts(scene_float, detector_float, raw_dn)


def apply_detector(
    signal_electrons: np.ndarray,
    exposure_s: float,
    config: DetectorConfig,
    *,
    seed: int | None = None,
    deterministic: bool = False,
) -> np.ndarray:
    """Compatibility wrapper returning clipped floating-point DN."""

    products = simulate_detector_products(
        signal_electrons,
        exposure_s,
        config,
        seed=seed,
        deterministic=deterministic,
    )
    clipped = np.clip(products.detector_float, 0, config.saturation_dn)
    if config.quantize:
        clipped = np.rint(clipped)
    return clipped.astype(np.float32)
