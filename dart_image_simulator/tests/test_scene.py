from pathlib import Path

import numpy as np
from astropy.io import fits
import pytest

from dart_sim.errors import DartSimError
from dart_sim.spice_backend import KernelPreflight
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


def test_prepare_config_random_catalog_mapping_needs_no_base_dir():
    config = prepare_config(
        {
            "dimensions": [24, 24],
            "catalog": {"mode": "random_pixel", "count": 1, "seed": 4},
        }
    )

    assert len(config.targets) == 1


def test_prepare_config_catalog_uses_explicit_base_dir(tmp_path: Path):
    (tmp_path / "stars.csv").write_text(
        "name,x,y,apparent_magnitude\nTYC-BASE,10,11,12\n",
        encoding="utf-8",
    )

    config = prepare_config(
        {
            "dimensions": [24, 24],
            "catalog": {"mode": "csv_pixel", "path": "stars.csv"},
        },
        base_dir=tmp_path,
    )

    assert config.targets[0].name == "TYC-BASE"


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


def test_prepare_config_reports_missing_spice_kernels_in_chinese(tmp_path: Path):
    meta = tmp_path / "dart.tm"
    meta.write_text(
        """KPL/MK
\\begindata
KERNELS_TO_LOAD = ( 'spk/missing.bsp' )
\\begintext
""",
        encoding="ascii",
    )

    with pytest.raises(DartSimError, match=r"SPICE-E002.*缺失") as caught:
        prepare_config(
            {
                "input_mode": "spice",
                "spice": {
                    "meta_kernel": str(meta),
                    "epoch_utc": "2022-09-26T23:14:00",
                },
                "targets": [
                    {
                        "name": "DID",
                        "model": "spice",
                        "target": "920065803",
                    }
                ],
            }
        )

    assert str((tmp_path / "spk" / "missing.bsp").resolve()) in str(caught.value)


def test_prepare_config_preserves_spice_targets_for_timeline_resolution(
    tmp_path: Path, monkeypatch
):
    meta = tmp_path / "dart.tm"
    meta.write_text("KPL/MK", encoding="ascii")
    monkeypatch.setattr(
        "dart_sim.scene.parse_meta_kernel_paths",
        lambda path: KernelPreflight(
            meta_kernel=meta,
            resolved=(),
            missing=(),
            sha256={},
            parse_errors=(),
            kernel_types={},
        ),
    )

    config = prepare_config(
        {
            "input_mode": "spice",
            "spice": {
                "meta_kernel": str(meta),
                "epoch_utc": "2022-09-26T23:14:00Z",
            },
            "targets": [
                {
                    "name": "DID",
                    "model": "spice",
                    "target": "920065803",
                    "signal_electrons": 100,
                }
            ],
        }
    )

    assert config.targets[0].model == "spice"
    assert config.timeline.start_epoch_utc == "2022-09-26T23:14:00Z"
