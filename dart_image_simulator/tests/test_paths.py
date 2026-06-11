from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from dart_sim import ConfigSource, prepare_config
from dart_sim.errors import DartSimError
from dart_sim.paths import normalize_config_paths, read_config_source


def test_config_source_is_frozen(tmp_path: Path):
    source = ConfigSource({}, tmp_path, "test")

    with pytest.raises(FrozenInstanceError):
        source.source_name = "changed"


def test_mapping_relative_path_requires_base_dir():
    with pytest.raises(DartSimError, match=r"CFG-E002.*相对路径") as caught:
        prepare_config(
            {
                "catalog": {
                    "mode": "csv_pixel",
                    "path": "catalogs/stars.csv",
                }
            }
        )
    assert caught.value.context["字段"] == "catalog.path"
    assert "base_dir" in caught.value.suggestion_zh


def test_mapping_with_explicit_base_dir_resolves_all_path_fields(tmp_path: Path):
    source = read_config_source(
        {
            "template": {"path": "templates/frame.fits"},
            "catalog": {"mode": "csv_pixel", "path": "catalogs/stars.csv"},
            "spice": {"meta_kernel": "kernels/dart.tm"},
        },
        base_dir=tmp_path,
    )

    resolved = normalize_config_paths(source).data

    assert resolved["template"]["path"] == (
        tmp_path / "templates" / "frame.fits"
    ).resolve()
    assert resolved["catalog"]["path"] == (
        tmp_path / "catalogs" / "stars.csv"
    ).resolve()
    assert resolved["spice"]["meta_kernel"] == (
        tmp_path / "kernels" / "dart.tm"
    ).resolve()


def test_source_wrapper_supplies_base_dir(tmp_path: Path):
    catalog = tmp_path / "stars.csv"
    catalog.write_text(
        "name,x,y,apparent_magnitude\nTYC-1,12.25,14.75,11.2\n",
        encoding="utf-8",
    )
    source = ConfigSource(
        {
            "dimensions": [32, 32],
            "catalog": {"mode": "csv_pixel", "path": "stars.csv"},
        },
        tmp_path,
        "GUI",
    )

    config = prepare_config(source)

    assert config.targets[0].name == "TYC-1"


def test_yaml_paths_are_independent_of_current_working_directory(
    tmp_path: Path,
    monkeypatch,
):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "stars.csv").write_text(
        "name,x,y,apparent_magnitude\nTYC-1,12.25,14.75,11.2\n",
        encoding="utf-8",
    )
    config_path = config_dir / "scene.yaml"
    config_path.write_text(
        """
dimensions: [32, 32]
catalog:
  mode: csv_pixel
  path: stars.csv
""".strip(),
        encoding="utf-8",
    )
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()

    first = prepare_config(config_path)
    monkeypatch.chdir(unrelated)
    second = prepare_config(config_path)

    assert first == second
    assert first.targets[0].name == "TYC-1"


def test_project_root_expands_relative_to_declaring_yaml(tmp_path: Path):
    config_dir = tmp_path / "configs"
    catalog_dir = tmp_path / "project" / "catalogs"
    config_dir.mkdir()
    catalog_dir.mkdir(parents=True)
    (catalog_dir / "stars.csv").write_text(
        "name,x,y,apparent_magnitude\nTYC-ROOT,10,11,12\n",
        encoding="utf-8",
    )
    config_path = config_dir / "scene.yaml"
    config_path.write_text(
        """
dimensions: [32, 32]
project_root: ../project
catalog:
  mode: csv_pixel
  path: ${PROJECT_ROOT}/catalogs/stars.csv
""".strip(),
        encoding="utf-8",
    )

    config = prepare_config(config_path)

    assert config.targets[0].name == "TYC-ROOT"


def test_project_root_placeholder_requires_explicit_project_root(tmp_path: Path):
    with pytest.raises(DartSimError, match=r"CFG-E003.*PROJECT_ROOT"):
        prepare_config(
            {
                "catalog": {
                    "mode": "csv_pixel",
                    "path": "${PROJECT_ROOT}/stars.csv",
                }
            },
            base_dir=tmp_path,
        )
