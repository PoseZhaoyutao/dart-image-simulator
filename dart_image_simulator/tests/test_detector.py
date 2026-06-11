import numpy as np

from dart_sim.detector import apply_detector
from dart_sim.models import DetectorConfig


def test_detector_is_deterministic_for_fixed_seed():
    image = np.full((32, 32), 20.0, dtype=float)
    config = DetectorConfig(
        gain_e_per_dn=2.0,
        read_noise_e=3.0,
        dark_current_e_per_s=0.2,
        saturation_dn=4095,
        bias_dn=250,
        row_fpn_dn=4,
        column_fpn_dn=10,
    )
    first = apply_detector(image, 0.09, config, seed=7)
    second = apply_detector(image, 0.09, config, seed=7)
    np.testing.assert_array_equal(first, second)
    assert first.dtype == np.float32


def test_longer_exposure_increases_dark_signal():
    image = np.zeros((256, 256), dtype=float)
    config = DetectorConfig(
        gain_e_per_dn=1,
        read_noise_e=0,
        dark_current_e_per_s=100,
        saturation_dn=4095,
        quantize=False,
    )
    short = apply_detector(image, 0.001, config, seed=2)
    long = apply_detector(image, 0.1, config, seed=2)
    assert long.mean() > short.mean()


def test_detector_can_model_dual_readout_half_frame_offset():
    signal = np.zeros((8, 4), dtype=float)
    config = DetectorConfig(
        gain_e_per_dn=1,
        bias_dn=100,
        row_half_offset_dn=5,
    )

    image = apply_detector(signal, 0.01, config, seed=1)

    assert np.all(image[:4] == 105)
    assert np.all(image[4:] == 95)
