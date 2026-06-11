import math

import pytest

from dart_sim.photometry import (
    apparent_magnitude_reflected,
    electrons_from_magnitude,
    phase_factor,
)


def test_magnitude_electrons_scale_linearly_with_exposure():
    short = electrons_from_magnitude(
        magnitude=10,
        exposure_s=0.005,
        aperture_m=0.20828,
        throughput=0.5,
        quantum_efficiency=0.5,
        zero_mag_photon_flux_m2_s=8.8e9,
    )
    long = electrons_from_magnitude(
        magnitude=10,
        exposure_s=0.1,
        aperture_m=0.20828,
        throughput=0.5,
        quantum_efficiency=0.5,
        zero_mag_photon_flux_m2_s=8.8e9,
    )
    assert long / short == pytest.approx(20.0)


def test_magnitude_electrons_match_hand_computed_photon_budget():
    actual = electrons_from_magnitude(
        magnitude=5.0,
        exposure_s=0.2,
        aperture_m=0.1,
        throughput=0.4,
        quantum_efficiency=0.6,
        zero_mag_photon_flux_m2_s=1.0e10,
    )
    expected = (
        1.0e10
        * 10.0 ** (-0.4 * 5.0)
        * math.pi
        * (0.1 / 2.0) ** 2
        * 0.4
        * 0.6
        * 0.2
    )
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize("law", ["linear_mag", "lambert", "hg"])
def test_phase_laws_are_bounded(law):
    value = phase_factor(math.radians(60), law=law)
    assert 0 < value <= 1


def test_reflected_magnitude_gets_brighter_at_shorter_range():
    far = apparent_magnitude_reflected(
        sun_magnitude=-26.74,
        albedo=0.15,
        radius_km=0.39,
        heliocentric_au=1.0,
        observer_distance_km=100_000,
        phase_angle_rad=0.5,
    )
    near = apparent_magnitude_reflected(
        sun_magnitude=-26.74,
        albedo=0.15,
        radius_km=0.39,
        heliocentric_au=1.0,
        observer_distance_km=10_000,
        phase_angle_rad=0.5,
    )
    assert near < far
