import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from adsunet.evaluate_raw_centroid import (
    centroid_baselines,
    error_row,
    summarize_rows,
)


def test_centroid_baselines_return_near_peak_for_noisy_patch():
    rng = np.random.default_rng(42)
    patch = rng.normal(0.0, 0.05, size=(31, 31)).astype(np.float32)
    yy, xx = np.mgrid[:31, :31]
    patch += np.exp(-((xx - 15.4) ** 2 + (yy - 14.6) ** 2) / (2 * 1.2 ** 2)).astype(np.float32)

    baselines = centroid_baselines(patch)

    assert {"raw_iwc", "raw_threshold_centroid", "raw_moment", "raw_quadratic_peak"} <= set(baselines)
    for x, y in baselines.values():
        assert abs(x - 15.4) < 2.0
        assert abs(y - 14.6) < 2.0


def test_error_summary_converts_pixel_to_angular_units():
    rows = [
        error_row("a", "method", 10.0, 10.0, 11.0, 10.0, 1.02),
        error_row("b", "method", 10.0, 10.0, 10.0, 12.0, 1.02),
    ]

    summary = summarize_rows(rows)

    assert summary["n"] == 2
    assert np.isclose(summary["err_px_median"], 1.5)
    assert np.isclose(summary["err_arcsec_median"], 1.53)
    assert summary["err_urad_median"] > 7.0
