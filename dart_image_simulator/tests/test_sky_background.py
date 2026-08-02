"""Regression tests for sky background, deterministic mode, and SNR consistency.

These tests verify the physical correctness of the sky background implementation
and ensure image simulation and analytical SNR use the same physics.
"""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from dart_sim.config import load_config
from dart_sim.services import _config_hash
from dart_sim.signal_budget import analytical_snr
from dart_sim.simulator import Simulator


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _base_config(**overrides) -> dict:
    """Return a minimal config mapping for a 64x64 single-frame simulation."""
    cfg = {
        "dimensions": [64, 64],
        "seed": 42,
        "exposure_ms": 100,
        "detector": {
            "gain_e_per_dn": 1.0,
            "read_noise_e": 0.0,
            "dark_current_e_per_s": 0.0,
            "saturation_dn": 65535,
            "bias_dn": 0.0,
            "quantize": False,
        },
        "observability": {
            "detection_product": "detector_float",
            "detection_threshold_snr": 5.0,
            "sky_e_per_px_s": 0.0,
            "aperture_pixels": 25.0,
            "encircled_energy": 1.0,
        },
        "psf": {"model": "gaussian_integrated", "sigma_px": 1.0},
        "targets": [],
    }
    cfg.update(overrides)
    return cfg


def _run(mapping: dict):
    config = load_config(mapping)
    return Simulator(config).run()


# ---------------------------------------------------------------------------
# Test 1: sky=0 preserves baseline
# ---------------------------------------------------------------------------

def test_sky_zero_preserves_baseline():
    """When sky_e_per_px_s=0, scene_float background must be exactly zero."""
    result = _run(_base_config(
        targets=[{
            "name": "t",
            "model": "fixed_pixel",
            "x": 32.0,
            "y": 32.0,
            "signal_electrons": 1000,
        }],
    ))
    frame = result.frames[0]
    # Mask out the target region (±5 px) and check background is zero
    bg = frame.scene_float.copy()
    bg[27:38, 27:38] = 0  # zero out target area
    assert bg.max() < 1e-4, (
        f"sky=0 should produce ~zero background in scene_float, got max={bg.max()}"
    )


# ---------------------------------------------------------------------------
# Test 2: non-zero sky increases mean by expected amount
# ---------------------------------------------------------------------------

def test_nonzero_sky_increases_mean_by_expected_amount():
    """scene_float median should increase by sky_rate * exposure_s."""
    sky_rate = 10.0  # e/px/s
    exposure_s = 0.1  # 100 ms
    expected_sky_e = sky_rate * exposure_s  # 1.0 e/px

    result = _run(_base_config(
        exposure_ms=100,
        observability={
            "sky_e_per_px_s": sky_rate,
            "aperture_pixels": 25.0,
            "encircled_energy": 1.0,
        },
    ))
    frame = result.frames[0]
    # Use median to be robust against any target contributions
    median_val = float(np.median(frame.scene_float))
    assert median_val == pytest.approx(expected_sky_e, abs=0.01), (
        f"scene_float median {median_val} != expected sky {expected_sky_e}"
    )


# ---------------------------------------------------------------------------
# Test 3: stochastic mode Poisson variance ≈ mean
# ---------------------------------------------------------------------------

def test_stochastic_sky_variance_approximates_mean():
    """In stochastic mode, pure sky background variance should ≈ mean (Poisson)."""
    sky_rate = 100.0  # e/px/s
    exposure_s = 0.1  # 100 ms
    expected_mean = sky_rate * exposure_s  # 10.0 e/px

    # Use a larger image for better statistics
    result = _run(_base_config(
        dimensions=[128, 128],
        exposure_ms=100,
        observability={
            "sky_e_per_px_s": sky_rate,
            "aperture_pixels": 25.0,
            "encircled_energy": 1.0,
        },
        # No read noise, no dark, gain=1, bias=0 so DN == electrons
        detector={
            "gain_e_per_dn": 1.0,
            "read_noise_e": 0.0,
            "dark_current_e_per_s": 0.0,
            "bias_dn": 0.0,
            "saturation_dn": 65535,
            "quantize": False,
        },
    ))
    frame = result.frames[0]
    # detector_float in DN; with gain=1, bias=0: DN = electrons
    data = frame.detector_float.astype(np.float64)
    emp_mean = float(np.mean(data))
    emp_var = float(np.var(data, ddof=1))

    # Mean should match expected sky electrons
    assert emp_mean == pytest.approx(expected_mean, rel=0.05), (
        f"empirical mean {emp_mean} != expected {expected_mean}"
    )
    # Poisson: variance ≈ mean
    assert emp_var == pytest.approx(expected_mean, rel=0.10), (
        f"empirical variance {emp_var} != expected mean {expected_mean} (Poisson)"
    )


# ---------------------------------------------------------------------------
# Test 4: deterministic mode has signal but no Poisson noise
# ---------------------------------------------------------------------------

def test_deterministic_mode_has_signal_no_poisson_noise():
    """Deterministic mode: sky signal present, variance = 0."""
    sky_rate = 100.0
    exposure_s = 0.1
    dark_rate = 5.0
    gain = 2.0
    bias = 50.0
    expected_mean_e = sky_rate * exposure_s + dark_rate * exposure_s  # 10.5
    expected_mean_dn = expected_mean_e / gain + bias  # 5.25 + 50 = 55.25

    result = _run(_base_config(
        exposure_ms=100,
        deterministic=True,
        observability={
            "sky_e_per_px_s": sky_rate,
            "aperture_pixels": 25.0,
            "encircled_energy": 1.0,
        },
        detector={
            "gain_e_per_dn": gain,
            "read_noise_e": 10.0,
            "dark_current_e_per_s": dark_rate,
            "bias_dn": bias,
            "saturation_dn": 65535,
            "quantize": False,
        },
    ))
    frame = result.frames[0]

    # scene_float should have sky + dark in electrons
    scene_median = float(np.median(frame.scene_float))
    expected_scene = sky_rate * exposure_s  # 10.0 (sky only; dark added in detector)
    assert scene_median == pytest.approx(expected_scene, abs=0.01), (
        f"scene_float median {scene_median} != expected sky {expected_scene}"
    )

    # detector_float should have (sky+dark)/gain + bias, with ZERO variance
    det_data = frame.detector_float.astype(np.float64)
    det_median = float(np.median(det_data))
    assert det_median == pytest.approx(expected_mean_dn, abs=0.01), (
        f"detector_float median {det_median} != expected {expected_mean_dn}"
    )
    det_var = float(np.var(det_data))
    assert det_var == 0.0, (
        f"deterministic mode should have zero variance, got {det_var}"
    )


# ---------------------------------------------------------------------------
# Test 5: fixed seed reproducible all layers
# ---------------------------------------------------------------------------

def test_fixed_seed_reproducible_all_layers():
    """Same seed + config must produce byte-identical outputs across runs."""
    mapping = _base_config(
        exposure_ms=100,
        seed=123,
        observability={
            "sky_e_per_px_s": 50.0,
            "aperture_pixels": 25.0,
            "encircled_energy": 1.0,
        },
        detector={
            "gain_e_per_dn": 2.0,
            "read_noise_e": 5.0,
            "dark_current_e_per_s": 3.0,
            "bias_dn": 100.0,
            "saturation_dn": 65535,
            "quantize": True,
        },
        targets=[{
            "name": "t",
            "model": "fixed_pixel",
            "x": 32.0,
            "y": 32.0,
            "signal_electrons": 2000,
        }],
    )
    result_a = _run(mapping)
    result_b = _run(mapping)

    for i in range(len(result_a.frames)):
        fa, fb = result_a.frames[i], result_b.frames[i]
        np.testing.assert_array_equal(fa.scene_float, fb.scene_float)
        np.testing.assert_array_equal(fa.detector_float, fb.detector_float)
        np.testing.assert_array_equal(fa.raw_dn, fb.raw_dn)


# ---------------------------------------------------------------------------
# Test 6: different seed produces different output in stochastic mode
# ---------------------------------------------------------------------------

def test_different_seed_different_output_stochastic():
    """Different seeds must produce different detector_float in stochastic mode."""
    base = _base_config(
        exposure_ms=100,
        observability={
            "sky_e_per_px_s": 50.0,
            "aperture_pixels": 25.0,
            "encircled_energy": 1.0,
        },
        detector={
            "gain_e_per_dn": 1.0,
            "read_noise_e": 5.0,
            "dark_current_e_per_s": 2.0,
            "bias_dn": 0.0,
            "saturation_dn": 65535,
            "quantize": False,
        },
    )
    result_a = _run({**base, "seed": 1})
    result_b = _run({**base, "seed": 999})

    fa, fb = result_a.frames[0], result_b.frames[0]
    # scene_float should be the same (sky is deterministic, target is deterministic)
    np.testing.assert_array_equal(fa.scene_float, fb.scene_float)
    # detector_float should differ (Poisson + read noise depend on seed)
    assert not np.array_equal(fa.detector_float, fb.detector_float), (
        "different seeds should produce different detector_float in stochastic mode"
    )


# ---------------------------------------------------------------------------
# Test 7: Monte Carlo SNR matches analytical SNR
# ---------------------------------------------------------------------------

def test_monte_carlo_snr_matches_analytical():
    """Empirical SNR from Monte Carlo should match analytical SNR within 15%."""
    sky_rate = 20.0
    dark_rate = 2.0
    read_noise = 5.0
    exposure_s = 0.1
    gain = 1.0
    bias = 0.0
    source_e = 5000.0

    mapping = _base_config(
        dimensions=[32, 32],
        exposure_ms=100,
        seed=42,
        observability={
            "sky_e_per_px_s": sky_rate,
            "aperture_pixels": 1.0,
            "encircled_energy": 1.0,
        },
        detector={
            "gain_e_per_dn": gain,
            "read_noise_e": read_noise,
            "dark_current_e_per_s": dark_rate,
            "bias_dn": bias,
            "saturation_dn": 65535,
            "quantize": False,
        },
        psf={"model": "gaussian_integrated", "sigma_px": 0.5},
        targets=[{
            "name": "src",
            "model": "fixed_pixel",
            "x": 16.0,
            "y": 16.0,
            "signal_electrons": source_e,
        }],
    )

    # Run once to measure actual encircled energy in center pixel
    result_ref = _run(mapping)
    frame_ref = result_ref.frames[0]
    sky_per_px = sky_rate * exposure_s
    dark_per_px = dark_rate * exposure_s
    scene_center = float(frame_ref.scene_float[16, 16])
    source_in_pixel = scene_center - sky_per_px
    encircled = max(source_in_pixel / source_e, 1e-10)

    # Analytical SNR using actual encircled energy
    snr_analytical = analytical_snr(
        total_source_e=source_e,
        exposure_s=exposure_s,
        aperture_pixels=1.0,
        sky_e_per_px_s=sky_rate,
        dark_current_e_per_s=dark_rate,
        read_noise_e=read_noise,
        encircled_energy=encircled,
    )

    # Monte Carlo: 200 runs with different seeds
    n_runs = 200
    aperture_values = []
    for i in range(n_runs):
        mapping_i = {**mapping, "seed": 1000 + i}
        result_i = _run(mapping_i)
        frame_i = result_i.frames[0]
        dn = float(frame_i.detector_float[16, 16])
        electrons = (dn - bias) * gain
        aperture_values.append(electrons)

    aperture_values = np.array(aperture_values)
    background = sky_per_px + dark_per_px
    signal = float(np.mean(aperture_values)) - background
    noise = float(np.std(aperture_values, ddof=1))
    snr_empirical = signal / noise if noise > 0 else 0.0

    rel_error = abs(snr_empirical - snr_analytical) / max(snr_analytical, 1e-10)
    assert rel_error < 0.15, (
        f"SNR mismatch: empirical={snr_empirical:.3f}, "
        f"analytical={snr_analytical:.3f}, rel_error={rel_error:.4f}"
    )


# ---------------------------------------------------------------------------
# Test 8: sky change alters config hash and image
# ---------------------------------------------------------------------------

def test_sky_change_alters_config_hash_and_image():
    """Changing sky_e_per_px_s must change config hash and scene_float."""
    mapping_a = _base_config(
        exposure_ms=100,
        observability={
            "sky_e_per_px_s": 0.0,
            "aperture_pixels": 25.0,
            "encircled_energy": 1.0,
        },
    )
    mapping_b = _base_config(
        exposure_ms=100,
        observability={
            "sky_e_per_px_s": 50.0,
            "aperture_pixels": 25.0,
            "encircled_energy": 1.0,
        },
    )
    config_a = load_config(mapping_a)
    config_b = load_config(mapping_b)

    hash_a = _config_hash(config_a)
    hash_b = _config_hash(config_b)
    assert hash_a != hash_b, "config hash should differ when sky changes"

    result_a = _run(mapping_a)
    result_b = _run(mapping_b)
    fa, fb = result_a.frames[0], result_b.frames[0]
    assert not np.array_equal(fa.scene_float, fb.scene_float), (
        "scene_float should differ when sky changes"
    )
