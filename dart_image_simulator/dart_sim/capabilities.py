"""Mission/instrument/scene configuration composition."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from .paths import (
    normalize_config_paths,
    read_config_source,
    resolve_config_path,
)


def _merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    merged = deepcopy(dict(base))
    for key, value in overlay.items():
        current = merged.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            merged[key] = _merge(current, value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _load_layer(path: Path) -> dict[str, Any]:
    source = normalize_config_paths(read_config_source(path))
    return dict(source.data)


def load_layered_mapping(
    scene_path: str | Path,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge mission, instrument, scene, and explicit overrides.

    Every file is normalized against its own declaring directory before merge.
    """

    scene_source = read_config_source(scene_path)
    scene = dict(scene_source.data)
    mission_value = scene.pop("mission_config", None)
    instrument_value = scene.pop("instrument_config", None)

    merged: dict[str, Any] = {}
    if mission_value:
        mission_path = resolve_config_path(
            mission_value,
            scene_source,
            field_name="mission_config",
        )
        merged = _merge(merged, _load_layer(mission_path))
    if instrument_value:
        instrument_path = resolve_config_path(
            instrument_value,
            scene_source,
            field_name="instrument_config",
        )
        merged = _merge(merged, _load_layer(instrument_path))

    normalized_scene = normalize_config_paths(
        read_config_source(scene, base_dir=scene_source.base_dir)
    )
    merged = _merge(merged, normalized_scene.data)
    if overrides:
        merged = _merge(merged, overrides)
    return merged
