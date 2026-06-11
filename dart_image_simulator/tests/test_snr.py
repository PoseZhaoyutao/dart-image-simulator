import math

import numpy as np
import pytest

from dart_sim.config import load_config
from dart_sim.models import DetectorConfig, ObservabilityConfig, OpticsConfig
from dart_sim.snr import (
    detection_decision,
    expected_snr_for_magnitude,
    limiting_magnitude,
    magnitude_exposure_grid,
    snr_budget,
    visible_star_counts,
)


def test_source_shot_noise_snr_scales_as_sqrt_two():
    detector = DetectorConfig()
    options = ObservabilityConfig(
        detection_product="scene_float",
        aperture_pixels=1.0,
        encircled_energy=1.0,
    )

    short = snr_budget(100.0, 0.01, detector, options)
    long = snr_budget(200.0, 0.02, detector, options)

    assert long.snr / short.snr == pytest.approx(math.sqrt(2.0), rel=1e-6)


def test_detector_budget_applies_encircled_energy_and_per_pixel_noise():
    detector = DetectorConfig(read_noise_e=3.0, dark_current_e_per_s=2.0)
    options = ObservabilityConfig(
        aperture_pixels=4.0,
        encircled_energy=0.8,
        sky_e_per_px_s=5.0,
    )

    budget = snr_budget(100.0, 2.0, detector, options)

    expected_variance = 80.0 + 4.0 * (10.0 + 4.0 + 9.0)
    assert budget.aperture_source_e == pytest.approx(80.0)
    assert budget.sky_e_per_px == pytest.approx(10.0)
    assert budget.dark_e_per_px == pytest.approx(4.0)
    assert budget.read_variance_e2_per_px == pytest.approx(9.0)
    assert budget.snr == pytest.approx(80.0 / math.sqrt(expected_variance))


def test_product_budgets_add_detector_and_raw_terms():
    detector = DetectorConfig(
        gain_e_per_dn=4.0,
        read_noise_e=3.0,
        dark_current_e_per_s=2.0,
    )
    common = dict(
        aperture_pixels=4.0,
        encircled_energy=0.8,
        sky_e_per_px_s=5.0,
        residual_prnu_fraction=0.02,
        residual_fpn_e_rms_per_px=1.5,
        quantization_step_dn=2.0,
    )

    scene = snr_budget(
        100.0,
        2.0,
        detector,
        ObservabilityConfig(detection_product="scene_float", **common),
    )
    detector_float = snr_budget(
        100.0,
        2.0,
        detector,
        ObservabilityConfig(detection_product="detector_float", **common),
    )
    raw = snr_budget(
        100.0,
        2.0,
        detector,
        ObservabilityConfig(detection_product="raw_dn", **common),
    )

    expected_quantization = 4.0 * (2.0 * 4.0) ** 2 / 12.0
    assert scene.dark_e_per_px == 0.0
    assert scene.read_variance_e2_per_px == 0.0
    assert detector_float.residual_fpn_variance_e2 == pytest.approx(
        (0.02 * 80.0) ** 2 + 4.0 * 1.5**2
    )
    assert raw.quantization_variance_e2 == pytest.approx(expected_quantization)
    assert scene.snr > detector_float.snr > raw.snr


def test_saturated_source_is_detectable_but_snr_is_invalid():
    detector = DetectorConfig(gain_e_per_dn=2.0, saturation_dn=100.0)
    options = ObservabilityConfig(
        aperture_pixels=1.0,
        encircled_energy=1.0,
        detection_threshold_snr=50.0,
    )

    budget = snr_budget(250.0, 1.0, detector, options)

    assert budget.saturated
    assert budget.detectable
    assert not budget.snr_valid
    assert budget.snr is None


def test_residual_prnu_scales_with_source_electrons():
    detector = DetectorConfig()
    options = ObservabilityConfig(
        residual_prnu_fraction=0.01,
        residual_fpn_e_rms_per_px=0.0,
    )

    low = snr_budget(100.0, 1.0, detector, options)
    high = snr_budget(200.0, 1.0, detector, options)

    assert high.residual_fpn_variance_e2 / low.residual_fpn_variance_e2 == 4.0


def test_limiting_magnitude_and_grid_use_same_budget():
    optics = OpticsConfig()
    detector = DetectorConfig(read_noise_e=5.0)
    options = ObservabilityConfig(detection_threshold_snr=5.0)

    limit = limiting_magnitude(0.1, optics, detector, options)
    grid = magnitude_exposure_grid(
        [limit],
        [0.1],
        optics,
        detector,
        options,
    )

    assert grid.shape == (1, 1)
    assert grid[0, 0] == pytest.approx(5.0, rel=1e-5)


def test_visible_star_counts_increase_with_exposure():
    magnitudes = np.array([8.0, 10.0, 12.0, 14.0])
    counts = visible_star_counts(
        magnitudes,
        [0.001, 0.01, 0.1],
        OpticsConfig(),
        DetectorConfig(read_noise_e=5.0),
        ObservabilityConfig(detection_threshold_snr=5.0),
    )

    assert list(counts) == sorted(counts)


def test_probability_detection_is_seeded_and_reports_provenance():
    decisions_a, provenance_a = detection_decision(
        [4.5, 5.0, 5.5],
        threshold=5.0,
        mode="probabilistic",
        curve_width=0.4,
        seed=20260611,
    )
    decisions_b, provenance_b = detection_decision(
        [4.5, 5.0, 5.5],
        threshold=5.0,
        mode="probabilistic",
        curve_width=0.4,
        seed=20260611,
    )

    assert np.array_equal(decisions_a, decisions_b)
    assert provenance_a == provenance_b == {
        "mode": "probabilistic",
        "threshold_snr": 5.0,
        "curve": "logistic",
        "curve_width": 0.4,
        "seed": 20260611,
    }


def test_expected_snr_for_magnitude_returns_electrons_and_budget():
    electrons, budget = expected_snr_for_magnitude(
        10.0,
        0.1,
        OpticsConfig(),
        DetectorConfig(),
        ObservabilityConfig(),
    )

    assert electrons > 0
    assert budget.total_source_e == pytest.approx(electrons)


def test_observability_config_loads_from_yaml_mapping():
    config = load_config(
        {
            "observability": {
                "detection_product": "raw_dn",
                "detection_threshold_snr": 7.0,
                "aperture_pixels": 16.0,
                "encircled_energy": 0.75,
            }
        }
    )

    assert config.observability.detection_product == "raw_dn"
    assert config.observability.detection_threshold_snr == 7.0
    assert config.observability.aperture_pixels == 16.0
    assert config.observability.encircled_energy == 0.75
