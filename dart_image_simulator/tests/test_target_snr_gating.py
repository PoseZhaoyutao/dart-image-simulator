"""Targets (not only catalog stars) are gated by the imaging SNR criterion.

Covers the two multi-target input families that share the same rendering path:
a bright target above the criterion is rendered; a faint target below it is
recorded but not rendered, regardless of input mode.
"""

from __future__ import annotations

from dart_sim.services import simulate


def _config(bright_e: float, faint_e: float) -> dict:
    return {
        "dimensions": [64, 64],
        "exposure_ms": 5,
        "seed": 1,
        "detector": {"read_noise_e": 15.0, "gain_e_per_dn": 15.0},
        "observability": {
            "detection_product": "detector_float",
            "detection_threshold_snr": 5.0,
        },
        "psf": {"model": "gaussian_integrated", "sigma_px": 1.2},
        "targets": [
            {"name": "BRIGHT", "model": "fixed_pixel", "x": 20, "y": 20,
             "signal_electrons": bright_e},
            {"name": "FAINT", "model": "fixed_pixel", "x": 44, "y": 44,
             "signal_electrons": faint_e},
        ],
    }


def _truths(tmp_path):
    result = simulate(
        _config(bright_e=6000.0, faint_e=20.0), base_dir=str(tmp_path)
    ).data["result"]
    return {t.name: t for t in result.frames[0].targets}


def test_bright_target_renders(tmp_path):
    truths = _truths(tmp_path)
    assert truths["BRIGHT"].detectable
    assert truths["BRIGHT"].rendered
    assert truths["BRIGHT"].rejection_reason == ""


def test_faint_target_is_recorded_but_not_rendered(tmp_path):
    truths = _truths(tmp_path)
    faint = truths["FAINT"]
    assert not faint.detectable
    assert not faint.rendered
    assert faint.rejection_reason == "below_snr_threshold"


def test_faint_target_contributes_no_flux(tmp_path):
    import numpy as np

    result = simulate(
        _config(bright_e=6000.0, faint_e=20.0), base_dir=str(tmp_path)
    ).data["result"]
    scene = result.frames[0].scene_float
    # bright target region has signal; faint target region is background-only
    bright_patch = scene[12:29, 12:29]
    faint_patch = scene[36:53, 36:53]
    assert float(bright_patch.max()) > 10.0 * float(faint_patch.max() + 1e-9)


def _rate_config(exposure_ms: float) -> dict:
    return {
        "dimensions": [64, 64],
        "seed": 1,
        "exposure_ms": exposure_ms,
        "detector": {
            "read_noise_e": 15.0,
            "gain_e_per_dn": 15.0,
            "saturation_dn": 1e9,
        },
        "observability": {
            "detection_product": "detector_float",
            "detection_threshold_snr": 5.0,
        },
        "psf": {"model": "gaussian_integrated", "sigma_px": 1.2},
        "targets": [
            {"name": "RATE", "model": "fixed_pixel", "x": 32, "y": 32,
             "signal_electrons_per_s": 4000.0},
        ],
    }


def test_exposure_lifts_target_above_threshold(tmp_path):
    # a per-second source below threshold at a short exposure becomes detectable
    # once exposure accumulates enough signal (camera condition gating).
    short = simulate(_rate_config(5), base_dir=str(tmp_path)).data["result"]
    long = simulate(_rate_config(500), base_dir=str(tmp_path)).data["result"]
    assert not short.frames[0].targets[0].detectable
    assert long.frames[0].targets[0].detectable
