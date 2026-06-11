import numpy as np

from dart_sim.detector import simulate_detector_products
from dart_sim.models import DetectorConfig


def test_products_have_distinct_units_dtypes_and_stage_boundaries():
    scene = np.full((16, 16), 20.0, dtype=np.float64)
    config = DetectorConfig(
        gain_e_per_dn=2.0,
        read_noise_e=3.0,
        dark_current_e_per_s=1.0,
        saturation_dn=100.0,
        bias_dn=10.0,
        row_fpn_dn=2.0,
        quantize=True,
        adc_bits=12,
    )

    products = simulate_detector_products(scene, 0.1, config, seed=7)

    assert products.scene_float.dtype == np.float32
    assert products.detector_float.dtype == np.float32
    assert products.raw_dn.dtype == np.uint16
    np.testing.assert_array_equal(products.scene_float, scene.astype(np.float32))
    assert not np.array_equal(products.scene_float, products.detector_float)
    assert np.all(products.raw_dn >= 0)
    assert np.all(products.raw_dn <= 100)


def test_detector_float_is_not_clipped_but_raw_is():
    scene = np.full((8, 8), 1000.0)
    config = DetectorConfig(
        gain_e_per_dn=1.0,
        saturation_dn=50.0,
        quantize=True,
    )

    products = simulate_detector_products(scene, 0.01, config, seed=3)

    assert products.detector_float.max() > 50
    assert products.raw_dn.max() == 50


def test_fixed_seed_reproduces_all_products_exactly():
    scene = np.full((8, 8), 10.0)
    config = DetectorConfig(read_noise_e=2.0, prnu_fraction=0.01)

    first = simulate_detector_products(scene, 0.02, config, seed=11)
    second = simulate_detector_products(scene, 0.02, config, seed=11)

    np.testing.assert_array_equal(first.scene_float, second.scene_float)
    np.testing.assert_array_equal(first.detector_float, second.detector_float)
    np.testing.assert_array_equal(first.raw_dn, second.raw_dn)
