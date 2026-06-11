from pathlib import Path

import numpy as np
from astropy.io import fits

from dart_sim.scene import prepare_config


def test_prepare_config_adds_random_catalog_stars():
    config = prepare_config(
        {
            "dimensions": [48, 64],
            "catalog": {
                "mode": "random_pixel",
                "count": 4,
                "magnitude_range": [10, 12],
                "seed": 3,
            },
        }
    )

    assert len(config.targets) == 4
    assert all(target.kind == "star" for target in config.targets)


def test_prepare_config_template_mode_inherits_shape_and_exposure(tmp_path: Path):
    template = tmp_path / "template.fits"
    header = fits.Header()
    header["EXPTIME"] = 0.09
    fits.writeto(template, np.zeros((24, 32), dtype=np.float32), header)

    config = prepare_config(
        {"input_mode": "template", "template": {"path": str(template)}}
    )

    assert (config.camera.height, config.camera.width) == (24, 32)
    assert config.exposure.seconds == (0.09,)


def test_prepare_config_projects_inertial_direction():
    config = prepare_config(
        {
            "dimensions": [32, 32],
            "camera": {"pixel_pitch_um": 10},
            "optics": {"focal_length_m": 0.01},
            "geometry": {"camera_to_inertial": np.eye(3).tolist()},
            "targets": [
                {
                    "name": "boresight",
                    "model": "inertial_direction",
                    "direction": [0, 0, -1],
                    "signal_electrons": 100,
                }
            ],
        }
    )

    assert config.targets[0].model == "fixed_pixel"
    assert config.targets[0].x == 15.5
    assert config.targets[0].y == 15.5
