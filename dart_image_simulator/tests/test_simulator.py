import numpy as np

from dart_sim.config import load_config
from dart_sim.simulator import Simulator


def test_multi_target_exposure_sweep_preserves_float_truth():
    config = load_config(
        {
            "dimensions": [64, 64],
            "exposure": {"sweep_ms": [5, 100]},
            "seed": 9,
            "detector": {
                "gain_e_per_dn": 2,
                "read_noise_e": 0,
                "dark_current_e_per_s": 0,
                "saturation_dn": 4095,
                "quantize": False,
            },
            "targets": [
                {
                    "name": "A",
                    "model": "fixed_pixel",
                    "x": 20.25,
                    "y": 30.75,
                    "signal_electrons_per_s": 1000,
                },
                {
                    "name": "B",
                    "model": "fixed_pixel",
                    "x": 22.0,
                    "y": 31.0,
                    "signal_electrons_per_s": 500,
                    "psf": {"model": "moffat", "alpha_px": 1.2, "beta": 3.5},
                },
            ],
        }
    )
    result = Simulator(config).run()
    assert len(result.frames) == 2
    assert all(frame.image.dtype == np.float32 for frame in result.frames)
    assert [truth.name for truth in result.frames[0].targets] == ["A", "B"]
    assert result.frames[0].targets[0].x == 20.25
    assert result.frames[0].targets[0].blended is True
    assert result.frames[1].image.sum() > result.frames[0].image.sum()


def test_pixel_trajectory_changes_position_by_frame():
    config = load_config(
        {
            "dimensions": [32, 32],
            "exposure": {"sequence_ms": [5, 5]},
            "targets": [
                {
                    "name": "moving",
                    "model": "pixel_trajectory",
                    "trajectory": [[0, 10.5, 11.5], [1, 12.5, 11.0]],
                    "signal_electrons": 100,
                }
            ],
        }
    )
    result = Simulator(config).run()
    assert result.frames[0].targets[0].x == 10.5
    assert result.frames[1].targets[0].x == 12.5
