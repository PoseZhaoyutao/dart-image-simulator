import numpy as np

from dart_sim.raw_models import RawInput
from dart_sim.raw_pipeline import calibrate_raw, process_real_raw


def _fixture():
    rng = np.random.default_rng(20260611)
    height = width = 64
    clean = np.full((height, width), 250.0)
    yy, xx = np.indices(clean.shape)
    centers = [(10, 10), (20, 42), (32, 25), (48, 50)]
    for index, (y, x) in enumerate(centers):
        amplitude = 200.0 + index * 100.0
        clean += amplitude * np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / 0.85**2)
    column_bias = rng.normal(0, 10, width)
    noisy = clean + column_bias[None, :] + rng.normal(0, 20, clean.shape)
    mask = np.ones(clean.shape, dtype=bool)
    for y, x in centers:
        mask &= (xx - x) ** 2 + (yy - y) ** 2 > 8**2
    raw = RawInput(
        path=None,
        data=noisy.astype(np.float32),
        exposure_s=0.1,
        gain_e_per_dn=15.0,
        window=(0, 0, width, height),
        orientation="detector_native",
        instrument="DRACO",
        bit_depth=16,
        valid_mask=np.ones(clean.shape, dtype=bool),
        metadata={},
    )
    return raw, clean, mask, centers


def _robust_sigma(values):
    median = np.median(values)
    return 1.4826 * np.median(np.abs(values - median))


def test_calibration_applies_bias_dark_flat_and_bad_pixel_without_mutation():
    source = np.arange(25, dtype=np.float32).reshape(5, 5) + 100
    before = source.copy()
    bad = np.zeros_like(source, dtype=bool)
    bad[2, 2] = True

    calibrated, valid = calibrate_raw(
        source,
        exposure_s=2.0,
        bias=np.full_like(source, 10),
        dark_per_s=np.full_like(source, 2),
        flat=np.full_like(source, 2),
        bad_pixel_mask=bad,
    )

    np.testing.assert_array_equal(source, before)
    assert calibrated[0, 0] == 43.0
    assert not valid[2, 2]
    assert np.isfinite(calibrated[2, 2])


def test_presets_reduce_blank_noise_monotonically_and_keep_star_peaks():
    raw, _, blank, centers = _fixture()
    input_noise = _robust_sigma(raw.data[blank])
    outputs = {
        preset: process_real_raw(raw, preset=preset)
        for preset in ("conservative", "standard", "strong")
    }
    noises = [
        _robust_sigma(outputs[preset].denoised_estimate[blank])
        for preset in ("conservative", "standard", "strong")
    ]

    assert noises[0] <= input_noise * 0.90
    assert noises[1] <= input_noise * 0.80
    assert noises[2] <= input_noise * 0.70
    assert noises[0] >= noises[1] >= noises[2]
    for preset, lower in (("conservative", 0.90), ("standard", 0.80), ("strong", 0.65)):
        result = outputs[preset]
        for y, x in centers:
            assert result.denoised_estimate[y, x] >= raw.data[y, x] * lower


def test_split_readout_column_patterns_are_corrected_per_half():
    height = width = 64
    columns = np.linspace(-30.0, 30.0, width)
    data = np.full((height, width), 250.0, dtype=np.float32)
    data[: height // 2] += columns
    data[height // 2 :] -= columns
    raw = RawInput(
        path=None,
        data=data,
        exposure_s=0.1,
        gain_e_per_dn=15.0,
        window=(0, 0, width, height),
        orientation="detector_native",
        instrument="DRACO",
        bit_depth=16,
        valid_mask=np.ones_like(data, dtype=bool),
        metadata={},
    )

    result = process_real_raw(raw, preset="standard")

    upper = np.median(result.calibrated_raw[: height // 2], axis=0)
    lower = np.median(result.calibrated_raw[height // 2 :], axis=0)
    assert np.std(upper) < 0.1
    assert np.std(lower) < 0.1
