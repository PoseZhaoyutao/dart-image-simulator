"""Unit tests for shared signal-budget calculations."""

from __future__ import annotations

import math

import pytest

from dart_sim.signal_budget import (
    analytical_snr,
    aperture_background_electrons,
    dark_electrons_per_px,
    read_noise_variance_e2_per_px,
    sky_electrons_per_px,
    total_aperture_variance,
)


class TestSkyElectronsPerPx:
    def test_zero_rate(self):
        assert sky_electrons_per_px(0.0, 0.09) == 0.0

    def test_basic_multiplication(self):
        assert sky_electrons_per_px(10.0, 0.09) == pytest.approx(0.9)

    def test_zero_exposure(self):
        assert sky_electrons_per_px(100.0, 0.0) == 0.0

    def test_large_values(self):
        assert sky_electrons_per_px(1e6, 1.0) == pytest.approx(1e6)


class TestDarkElectronsPerPx:
    def test_zero_rate(self):
        assert dark_electrons_per_px(0.0, 0.09) == 0.0

    def test_basic_multiplication(self):
        assert dark_electrons_per_px(5.0, 0.2) == pytest.approx(1.0)

    def test_zero_exposure(self):
        assert dark_electrons_per_px(50.0, 0.0) == 0.0


class TestApertureBackgroundElectrons:
    def test_zero_aperture(self):
        assert aperture_background_electrons(0, 10.0, 5.0, 0.09) == 0.0

    def test_sky_only(self):
        # 25 px * 10 e/px/s * 0.09 s = 22.5
        result = aperture_background_electrons(25.0, 10.0, 0.0, 0.09)
        assert result == pytest.approx(22.5)

    def test_dark_only(self):
        # 25 px * 5 e/px/s * 0.2 s = 25.0
        result = aperture_background_electrons(25.0, 0.0, 5.0, 0.2)
        assert result == pytest.approx(25.0)

    def test_sky_plus_dark(self):
        # 25 px * (10*0.09 + 5*0.09) = 25 * (0.9 + 0.45) = 33.75
        result = aperture_background_electrons(25.0, 10.0, 5.0, 0.09)
        assert result == pytest.approx(33.75)


class TestReadNoiseVariance:
    def test_zero(self):
        assert read_noise_variance_e2_per_px(0.0) == 0.0

    def test_basic(self):
        assert read_noise_variance_e2_per_px(210.0) == pytest.approx(44100.0)


class TestTotalApertureVariance:
    def test_source_only(self):
        var = total_aperture_variance(
            aperture_source_e=1000.0,
            aperture_pixels=25.0,
            sky_e_per_px_s=0.0,
            dark_current_e_per_s=0.0,
            read_noise_e=0.0,
            exposure_s=0.09,
        )
        assert var == pytest.approx(1000.0)

    def test_all_terms(self):
        source_e = 500.0
        aperture = 25.0
        sky_rate = 10.0
        dark_rate = 5.0
        read_noise = 210.0
        exposure = 0.09

        expected = source_e
        expected += aperture * sky_rate * exposure
        expected += aperture * dark_rate * exposure
        expected += aperture * read_noise**2

        var = total_aperture_variance(
            aperture_source_e=source_e,
            aperture_pixels=aperture,
            sky_e_per_px_s=sky_rate,
            dark_current_e_per_s=dark_rate,
            read_noise_e=read_noise,
            exposure_s=exposure,
        )
        assert var == pytest.approx(expected)

    def test_optional_terms(self):
        var = total_aperture_variance(
            aperture_source_e=100.0,
            aperture_pixels=10.0,
            sky_e_per_px_s=0.0,
            dark_current_e_per_s=0.0,
            read_noise_e=0.0,
            exposure_s=1.0,
            residual_prnu_variance_e2=50.0,
            quantization_variance_e2=10.0,
        )
        assert var == pytest.approx(160.0)


class TestAnalyticalSnr:
    def test_zero_variance_returns_zero(self):
        snr = analytical_snr(
            total_source_e=0.0,
            exposure_s=0.09,
            aperture_pixels=25.0,
            sky_e_per_px_s=0.0,
            dark_current_e_per_s=0.0,
            read_noise_e=0.0,
        )
        assert snr == 0.0

    def test_source_only(self):
        # SNR = source / sqrt(source) = sqrt(source)
        snr = analytical_snr(
            total_source_e=10000.0,
            exposure_s=0.09,
            aperture_pixels=25.0,
            sky_e_per_px_s=0.0,
            dark_current_e_per_s=0.0,
            read_noise_e=0.0,
        )
        assert snr == pytest.approx(100.0)

    def test_encircled_energy(self):
        # With encircled_energy=0.8, aperture_source = 8000
        # variance = 8000, SNR = 8000/sqrt(8000) = sqrt(8000)
        snr = analytical_snr(
            total_source_e=10000.0,
            exposure_s=0.09,
            aperture_pixels=25.0,
            sky_e_per_px_s=0.0,
            dark_current_e_per_s=0.0,
            read_noise_e=0.0,
            encircled_energy=0.8,
        )
        assert snr == pytest.approx(math.sqrt(8000.0))
