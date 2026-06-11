"""Detector response and noise chain."""

from __future__ import annotations

import numpy as np

from .models import DetectorConfig


def apply_detector(
    signal_electrons: np.ndarray,
    exposure_s: float,
    config: DetectorConfig,
    *,
    seed: int | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    electrons = np.clip(np.asarray(signal_electrons, dtype=np.float64), 0, None)
    dark = config.dark_current_e_per_s * float(exposure_s)
    if dark > 0:
        electrons = electrons + rng.poisson(dark, size=electrons.shape)
    electrons = rng.poisson(np.clip(electrons, 0, None)).astype(np.float64)
    if config.prnu_fraction:
        electrons *= 1.0 + rng.normal(0, config.prnu_fraction, electrons.shape)
    dn = electrons / config.gain_e_per_dn + config.bias_dn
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
    dn = np.clip(dn, 0, config.saturation_dn)
    if config.quantize:
        dn = np.rint(dn)
    return dn.astype(np.float32)
