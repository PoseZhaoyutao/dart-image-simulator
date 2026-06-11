from pathlib import Path
import os

import yaml

from dart_sim import TaskCapabilities, load_config
from dart_sim.capabilities import load_layered_mapping


def _write_yaml(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def test_unknown_task_disables_optional_capabilities():
    config = load_config({})

    assert config.capabilities == TaskCapabilities(
        simulation=True,
        spice=False,
        real_raw=False,
    )


def test_layered_configuration_resolves_each_file_before_merge(tmp_path: Path):
    mission = _write_yaml(
        tmp_path / "mission" / "dart.yaml",
        {
            "mission": "dart",
            "project_root": "..",
            "capabilities": {
                "simulation": True,
                "spice": True,
                "real_raw": True,
            },
            "spice": {
                "meta_kernel": "${PROJECT_ROOT}/kernels/dart.tm",
                "observer": "-135",
            },
            "optics": {"throughput": 0.4},
        },
    )
    instrument = _write_yaml(
        tmp_path / "instrument" / "draco.yaml",
        {
            "instrument": "draco",
            "camera": {"pixel_pitch_um": 13.0},
            "optics": {"throughput": 0.5, "quantum_efficiency": 0.6},
        },
    )
    scene = _write_yaml(
        tmp_path / "scene" / "run.yaml",
        {
            "mission_config": os.path.relpath(mission, tmp_path / "scene"),
            "instrument_config": os.path.relpath(instrument, tmp_path / "scene"),
            "optics": {"throughput": 0.7},
            "exposure_ms": 10,
        },
    )

    mapping = load_layered_mapping(
        scene,
        overrides={"optics": {"throughput": 0.8}},
    )
    config = load_config(mapping)

    assert mapping["spice"]["meta_kernel"] == (
        tmp_path / "kernels" / "dart.tm"
    ).resolve()
    assert config.mission == "dart"
    assert config.instrument == "draco"
    assert config.capabilities.spice is True
    assert config.capabilities.real_raw is True
    assert config.optics.throughput == 0.8
    assert config.optics.quantum_efficiency == 0.6


def test_layered_configuration_is_cwd_independent(tmp_path: Path, monkeypatch):
    mission = _write_yaml(
        tmp_path / "missions" / "dart.yaml",
        {
            "mission": "dart",
            "project_root": "..",
            "capabilities": {"simulation": True, "spice": True},
            "spice": {
                "meta_kernel": "${PROJECT_ROOT}/output/spice_kernels/dart_v04.tm"
            },
        },
    )
    instrument = _write_yaml(
        tmp_path / "instruments" / "draco.yaml",
        {"instrument": "draco"},
    )
    scene = _write_yaml(
        tmp_path / "scenes" / "run.yaml",
        {
            "mission_config": os.path.relpath(mission, tmp_path / "scenes"),
            "instrument_config": os.path.relpath(instrument, tmp_path / "scenes"),
        },
    )

    first = load_layered_mapping(scene)
    unrelated = tmp_path / "elsewhere"
    unrelated.mkdir()
    monkeypatch.chdir(unrelated)
    second = load_layered_mapping(scene)

    assert first == second
    assert second["spice"]["meta_kernel"] == (
        tmp_path / "output" / "spice_kernels" / "dart_v04.tm"
    ).resolve()


def test_repository_dart_scene_resolves_workspace_meta_kernel():
    package = Path(__file__).parents[1]
    scene = package / "configs" / "scenes" / "dart_manual_multi_target.yaml"

    mapping = load_layered_mapping(scene)
    config = load_config(mapping)

    assert mapping["spice"]["meta_kernel"] == (
        package.parent / "output" / "spice_kernels" / "dart_v04.tm"
    ).resolve()
    assert config.mission == "dart"
    assert config.instrument == "draco"
    assert config.capabilities == TaskCapabilities(True, True, True)
    assert (config.camera.height, config.camera.width) == (256, 256)
