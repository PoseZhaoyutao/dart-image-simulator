"""Angular-size-driven extended-body rendering.

Near impact the target is resolved and must fill the frame, not appear as a
point. These tests pin the angular-radius math, the disk renderer (flux
conservation, area, phase crescent), and the simulator's automatic switch
between a point PSF (far) and a resolved disk (close).
"""

from __future__ import annotations

import math

import numpy as np

from dart_sim import Simulator, prepare_config
from dart_sim.extended import (
    RESOLVED_THRESHOLD_PX,
    angular_radius_px,
    render_resolved_body,
)

PIXEL_SCALE = 13e-6 / 2.6283343  # DRACO-like rad/pixel


def test_angular_radius_scales_with_range():
    # 0.085 km body (Dimorphos-ish) at 2000 km is several pixels; far is sub-pixel
    near = angular_radius_px(0.085, 2000.0, PIXEL_SCALE)
    far = angular_radius_px(0.085, 200000.0, PIXEL_SCALE)
    assert near > 5.0
    assert far < 0.2
    assert angular_radius_px(None, 2000.0, PIXEL_SCALE) == 0.0
    assert angular_radius_px(0.085, None, PIXEL_SCALE) == 0.0


def test_disk_conserves_flux_and_fills_area():
    img = render_resolved_body((128, 128), (64.0, 64.0), 12.0, 5000.0, psf_sigma_px=1.0)
    assert abs(float(img.sum()) - 5000.0) < 1.0  # flux conserved
    bright = int((img > img.max() * 0.05).sum())
    # a disk of radius ~12 px covers ~pi*12^2 ~ 452 px, far more than a point
    assert bright > 300


def test_full_phase_brighter_than_crescent():
    full = render_resolved_body((96, 96), (48.0, 48.0), 14.0, 1.0, phase_angle_rad=0.0)
    crescent = render_resolved_body(
        (96, 96), (48.0, 48.0), 14.0, 1.0, phase_angle_rad=math.radians(150)
    )
    # both normalised to the same flux, but the crescent concentrates it into
    # far fewer lit pixels
    full_lit = int((full > full.max() * 0.05).sum())
    cres_lit = int((crescent > crescent.max() * 0.05).sum())
    assert full_lit > cres_lit


def _scene(distance_km):
    cfg = prepare_config(
        {
            "dimensions": [128, 128],
            "exposure_ms": 50,
            "seed": 1,
            "camera": {"pixel_pitch_um": 13.0},
            "optics": {
                "focal_length_m": 2.6283343,
                "aperture_m": 0.20828,
                "throughput": 0.5,
                "quantum_efficiency": 0.5,
            },
            "detector": {
                "gain_e_per_dn": 15.0,
                "read_noise_e": 5.0,
                "dark_current_e_per_s": 0.02,
                "bias_dn": 50.0,
                "saturation_dn": 60000.0,
            },
            "psf": {"model": "gaussian_integrated", "sigma_px": 1.2},
            "targets": [
                {
                    "name": "DIM",
                    "model": "fixed_pixel",
                    "x": 64.0,
                    "y": 64.0,
                    "signal_electrons": 2.0e6,
                    "radius_km": 0.085,
                    "distance_km": distance_km,
                }
            ],
        }
    )
    return Simulator(cfg).run().frames[0]


def test_close_target_is_rendered_resolved():
    frame = _scene(2000.0)
    truth = frame.targets[0]
    assert truth.resolved is True
    assert truth.angular_radius_px > RESOLVED_THRESHOLD_PX
    bright = int((frame.scene_float > frame.scene_float.max() * 0.1).sum())
    assert bright > 150  # a disk, not a point


def test_far_target_stays_a_point():
    frame = _scene(200000.0)
    truth = frame.targets[0]
    assert truth.resolved is False
    assert truth.angular_radius_px < RESOLVED_THRESHOLD_PX
    bright = int((frame.scene_float > frame.scene_float.max() * 0.1).sum())
    assert bright < 60  # PSF-sized point


def test_range_rate_grows_and_brightens_target_over_approach():
    # A closing approach: range shrinks each frame, so the body grows and
    # brightens (inverse square). This is why a static manual target shows no
    # change over an hour, but a range-rate makes the approach evolve.
    cfg = prepare_config(
        {
            "dimensions": [128, 128],
            "exposure_ms": 30,
            "seed": 1,
            "camera": {"pixel_pitch_um": 13.0},
            "optics": {"focal_length_m": 2.6283343, "aperture_m": 0.20828,
                       "throughput": 0.5, "quantum_efficiency": 0.5},
            "detector": {"gain_e_per_dn": 15.0, "read_noise_e": 4.0,
                         "dark_current_e_per_s": 0.02, "bias_dn": 40.0,
                         "saturation_dn": 60000.0},
            "psf": {"model": "gaussian_integrated", "sigma_px": 1.1},
            "timeline": {"start_epoch_utc": "2022-09-26T22:00:00Z",
                         "cadence_s": 900.0, "frame_count": 4},
            "targets": [{
                "name": "DID", "model": "fixed_pixel", "x": 64, "y": 64,
                "signal_electrons": 2.0e6, "radius_km": 0.39,
                "distance_km": 30000.0, "range_rate_km_s": -6.1,
                "reference_epoch_utc": "2022-09-26T22:00:00Z",
            }],
        }
    )
    frames = Simulator(cfg).run().frames
    ang = [f.targets[0].angular_radius_px for f in frames]
    flux = [f.targets[0].total_electrons for f in frames]
    assert ang[0] < ang[1] < ang[2] < ang[3]      # grows as it closes
    assert flux[0] < flux[1] < flux[2] < flux[3]   # brightens (inverse square)


def test_static_distance_does_not_change_over_frames():
    cfg = prepare_config(
        {
            "dimensions": [96, 96], "exposure_ms": 30, "seed": 1,
            "camera": {"pixel_pitch_um": 13.0},
            "optics": {"focal_length_m": 2.6283343, "aperture_m": 0.20828,
                       "throughput": 0.5, "quantum_efficiency": 0.5},
            "psf": {"model": "gaussian_integrated", "sigma_px": 1.1},
            "timeline": {"start_epoch_utc": "2022-09-26T22:00:00Z",
                         "cadence_s": 900.0, "frame_count": 3},
            "targets": [{"name": "DID", "model": "fixed_pixel", "x": 48, "y": 48,
                         "signal_electrons": 1.0e6, "radius_km": 0.39,
                         "distance_km": 20000.0}],  # no range_rate
        }
    )
    ang = [round(f.targets[0].angular_radius_px, 4) for f in Simulator(cfg).run().frames]
    assert len(set(ang)) == 1  # frozen without a range-rate


def test_target_without_size_is_always_a_point():
    cfg = prepare_config(
        {
            "dimensions": [64, 64],
            "exposure_ms": 10,
            "targets": [
                {"name": "P", "model": "fixed_pixel", "x": 32, "y": 32,
                 "signal_electrons": 5000.0},
            ],
        }
    )
    truth = Simulator(cfg).run().frames[0].targets[0]
    assert truth.resolved is False
    assert truth.angular_radius_px == 0.0
