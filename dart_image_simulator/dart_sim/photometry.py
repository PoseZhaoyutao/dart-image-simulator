"""Photometric conversion utilities."""

from __future__ import annotations

import math


AU_KM = 149_597_870.7


def electrons_from_magnitude(
    magnitude: float,
    exposure_s: float,
    aperture_m: float,
    throughput: float,
    quantum_efficiency: float,
    zero_mag_photon_flux_m2_s: float,
) -> float:
    area = math.pi * (float(aperture_m) / 2.0) ** 2
    return float(
        zero_mag_photon_flux_m2_s
        * 10.0 ** (-0.4 * float(magnitude))
        * area
        * throughput
        * quantum_efficiency
        * exposure_s
    )


def phase_factor(
    phase_angle_rad: float,
    *,
    law: str = "lambert",
    beta_mag_per_deg: float = 0.03,
    g: float = 0.15,
) -> float:
    alpha = float(phase_angle_rad)
    if not 0 <= alpha <= math.pi:
        raise ValueError("phase angle must be in [0, pi]")
    if law == "linear_mag":
        return 10.0 ** (-0.4 * beta_mag_per_deg * math.degrees(alpha))
    if law == "lambert":
        return (math.sin(alpha) + (math.pi - alpha) * math.cos(alpha)) / math.pi
    if law == "hg":
        t = math.tan(alpha / 2.0)
        return (1 - g) * math.exp(-3.33 * t**0.63) + g * math.exp(-1.87 * t**1.22)
    raise ValueError(f"unsupported phase law: {law}")


def apparent_magnitude_reflected(
    *,
    sun_magnitude: float,
    albedo: float,
    radius_km: float,
    heliocentric_au: float,
    observer_distance_km: float,
    phase_angle_rad: float,
    phase_law: str = "lambert",
) -> float:
    ratio = (
        float(albedo)
        * phase_factor(phase_angle_rad, law=phase_law)
        * (float(radius_km) / float(observer_distance_km)) ** 2
        / float(heliocentric_au) ** 2
    )
    return float(sun_magnitude - 2.5 * math.log10(max(ratio, 1e-300)))
