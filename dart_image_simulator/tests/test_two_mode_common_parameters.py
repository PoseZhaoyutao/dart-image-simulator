"""The simulator has exactly two spatial-information modes; everything else is
shared. These tests pin that contract: when a geometry-projected target (mode 1,
attitude/ephemeris family -- here the kernel-free ``inertial_direction`` proxy)
and a manually placed pixel target (mode 2, ``fixed_pixel``) land on the SAME
pixel with the SAME common parameters, the rendered scene, the detector noise
realization, the flux, and the SNR/detectability are identical. The two modes
differ ONLY in how the target position is determined.
"""

from __future__ import annotations

import numpy as np

from dart_sim import Simulator, prepare_config

# Common parameters shared by both modes (camera/optics/detector/PSF/exposure/SNR).
COMMON = {
    "dimensions": [64, 64],
    "exposure_ms": 50,
    "seed": 123,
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
        "bias_dn": 100.0,
        "saturation_dn": 4095.0,
        "column_fpn_dn": 1.0,
        "row_half_offset_dn": 3.0,
    },
    "psf": {"model": "gaussian_integrated", "sigma_px": 1.2},
    "observability": {
        "detection_product": "detector_float",
        "detection_threshold_snr": 5.0,
    },
    # identity attitude: direction (0,0,-1) projects to the principal point
    "geometry": {"camera_to_inertial": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
}
CENTER = (64 - 1) / 2.0  # direction (0,0,-1) projects to the principal point

FLUX = 8000.0


def _run(target: dict):
    cfg = prepare_config({**COMMON, "targets": [target]})
    return Simulator(cfg).run().frames[0]


def test_two_modes_share_all_common_parameter_behaviour():
    manual = _run({
        "name": "T", "model": "fixed_pixel",
        "x": CENTER, "y": CENTER, "signal_electrons": FLUX,
    })
    geometry = _run({
        "name": "T", "model": "inertial_direction",
        "direction": [0.0, 0.0, -1.0], "signal_electrons": FLUX,
    })

    tm, tg = manual.targets[0], geometry.targets[0]
    # same pixel (only the position SOURCE differs)
    assert abs(tm.x - tg.x) < 1e-6
    assert abs(tm.y - tg.y) < 1e-6
    # identical flux and SNR verdict from the shared SNR model
    assert abs(tm.total_electrons - tg.total_electrons) < 1e-6
    assert tm.detectable == tg.detectable
    assert tm.rendered == tg.rendered
    # identical float-truth scene (same PSF, same position, same flux)
    assert np.allclose(manual.scene_float, geometry.scene_float, atol=1e-6)
    # identical detector realization (common noise/FPN params + same seed)
    assert np.array_equal(manual.detector_float, geometry.detector_float)


def test_common_parameters_drive_detector_identically_regardless_of_mode():
    # Change a common parameter (read noise / FPN) and both modes must move the
    # SAME way -- the detector stage is mode-independent.
    noisy = {**COMMON, "detector": {**COMMON["detector"], "read_noise_e": 40.0}}

    def sigma(target):
        frame = Simulator(prepare_config({**noisy, "targets": [target]})).run().frames[0]
        img = frame.detector_float.astype(float)
        med = np.median(img)
        return float(1.4826 * np.median(np.abs(img - med)))

    s_manual = sigma({"name": "T", "model": "fixed_pixel",
                      "x": CENTER, "y": CENTER, "signal_electrons": FLUX})
    s_geom = sigma({"name": "T", "model": "inertial_direction",
                    "direction": [0.0, 0.0, -1.0], "signal_electrons": FLUX})
    assert abs(s_manual - s_geom) < 1e-9  # same noise statistics in both modes
