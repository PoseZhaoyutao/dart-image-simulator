from dataclasses import FrozenInstanceError, is_dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from dart_sim import (
    CameraConfig,
    DetectorConfig,
    ExposureConfig,
    OpticsConfig,
    PSFConfig,
    SimulationConfig,
    TargetConfig,
    load_config,
)


def test_default_configuration_uses_immutable_dataclasses():
    config = load_config({})

    assert isinstance(config, SimulationConfig)
    assert isinstance(config.camera, CameraConfig)
    assert isinstance(config.optics, OpticsConfig)
    assert isinstance(config.detector, DetectorConfig)
    assert isinstance(config.psf, PSFConfig)
    assert isinstance(config.exposure, ExposureConfig)
    assert config.camera.width == 1024
    assert config.camera.height == 1024
    assert config.exposure.seconds == (0.005,)
    assert config.targets == ()

    for model in (
        CameraConfig,
        OpticsConfig,
        DetectorConfig,
        PSFConfig,
        ExposureConfig,
        TargetConfig,
        SimulationConfig,
    ):
        assert is_dataclass(model)

    with pytest.raises(FrozenInstanceError):
        config.camera.width = 512


@pytest.mark.parametrize(
    ("mapping", "expected_mode", "expected_seconds"),
    [
        ({"exposure": 0.01}, "scalar", (0.01,)),
        ({"exposure_ms": 12.5}, "scalar", (0.0125,)),
        (
            {"exposure": {"sequence": [0.001, 0.002, 0.004]}},
            "sequence",
            (0.001, 0.002, 0.004),
        ),
        (
            {
                "exposure": {
                    "sweep": {"start": 0.001, "stop": 0.003, "count": 3}
                }
            },
            "sweep",
            (0.001, 0.002, 0.003),
        ),
    ],
)
def test_exposure_forms_normalize_to_seconds(
    mapping, expected_mode, expected_seconds
):
    exposure = load_config(mapping).exposure

    assert exposure.mode == expected_mode
    assert exposure.seconds == pytest.approx(expected_seconds)


def test_loads_yaml_and_parses_all_target_models():
    with TemporaryDirectory(dir=Path(__file__).parent) as temp_dir:
        path = Path(temp_dir) / "scene.yaml"
        path.write_text(
            """
camera:
  width: 640
  height: 480
exposure_ms: 20
psf:
  model: moffat
targets:
  - name: fixed
    model: fixed_pixel
    x: 10.25
    y: 20.75
  - name: moving
    model: pixel_trajectory
    trajectory:
      - [0, 1.0, 2.0]
      - [1, 3.0, 4.0]
  - name: inertial
    model: inertial_direction
    direction: [0.0, 0.0, 1.0]
  - name: dimorphos
    model: spice
    target: DIMORPHOS
""".strip(),
            encoding="utf-8",
        )

        config = load_config(path)

    assert config.camera.width == 640
    assert config.camera.height == 480
    assert config.exposure.seconds == pytest.approx((0.02,))
    assert config.psf.model == "moffat"
    assert [target.name for target in config.targets] == [
        "fixed",
        "moving",
        "inertial",
        "dimorphos",
    ]
    assert [target.model for target in config.targets] == [
        "fixed_pixel",
        "pixel_trajectory",
        "inertial_direction",
        "spice",
    ]
    assert config.targets[0].x == pytest.approx(10.25)
    assert config.targets[1].trajectory == (
        (0.0, 1.0, 2.0),
        (1.0, 3.0, 4.0),
    )
    assert config.targets[2].direction == (0.0, 0.0, 1.0)
    assert config.targets[3].spice_target == "DIMORPHOS"


def test_target_kind_distinguishes_science_targets_from_catalog_stars():
    config = load_config(
        {
            "targets": [
                {
                    "name": "TYC-1",
                    "kind": "star",
                    "model": "fixed_pixel",
                    "x": 10.5,
                    "y": 11.5,
                    "apparent_magnitude": 12.0,
                }
            ]
        }
    )

    assert config.targets[0].kind == "star"


def test_rejects_duplicate_target_names():
    with pytest.raises(ValueError, match="duplicate target name"):
        load_config(
            {
                "targets": [
                    {"name": "didymos", "model": "fixed_pixel", "x": 1, "y": 2},
                    {"name": "didymos", "model": "fixed_pixel", "x": 3, "y": 4},
                ]
            }
        )


@pytest.mark.parametrize(
    ("mapping", "message"),
    [
        ({"camera": {"width": 0}}, "width"),
        ({"camera": {"height": -1}}, "height"),
        ({"psf": {"model": "triangle"}}, "PSF model"),
        (
            {"targets": [{"name": "bad", "model": "telepathy"}]},
            "target model",
        ),
        ({"exposure": 0}, "exposure"),
        ({"exposure": float("inf")}, "exposure"),
        ({"exposure": {"sequence": [0.01, -0.02]}}, "exposure"),
        (
            {"exposure": {"sweep": {"start": 0.01, "stop": 0.02, "count": 1}}},
            "count",
        ),
    ],
)
def test_rejects_invalid_configuration(mapping, message):
    with pytest.raises((TypeError, ValueError), match=message):
        load_config(mapping)


def test_rejects_missing_model_specific_target_fields():
    invalid_targets = [
        {"name": "fixed", "model": "fixed_pixel", "x": 1},
        {"name": "moving", "model": "pixel_trajectory"},
        {"name": "direction", "model": "inertial_direction"},
        {"name": "spice", "model": "spice"},
    ]

    for target in invalid_targets:
        with pytest.raises(ValueError, match=target["model"]):
            load_config({"targets": [target]})


def test_package_has_no_adsunet_imports():
    package_root = Path(__file__).parents[1] / "dart_sim"
    sources = "\n".join(
        path.read_text(encoding="utf-8")
        for path in package_root.glob("*.py")
    )

    assert "import adsunet" not in sources
    assert "from adsunet" not in sources
