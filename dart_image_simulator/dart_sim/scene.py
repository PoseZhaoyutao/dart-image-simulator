"""High-level input-mode preparation shared by Python, CLI, and GUI."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .catalogs import load_pixel_catalog, random_pixel_catalog
from .config import ConfigSource, load_config
from .geometry import CameraProjection, project_los
from .input_modes import load_template_metadata
from .models import SimulationConfig
from .photometry import AU_KM, apparent_magnitude_reflected
from .spice_backend import SpicePyProvider, parse_meta_kernel_paths
from .spice_geometry import SpiceScene, target_geometry


def _source_mapping(source: ConfigSource) -> tuple[dict[str, Any], Path]:
    if isinstance(source, SimulationConfig):
        raise TypeError("prepare_config expects a mapping or YAML path")
    if isinstance(source, Mapping):
        return dict(source), Path.cwd()
    path = Path(source).resolve()
    loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, Mapping):
        raise TypeError("YAML configuration root must be a mapping")
    return dict(loaded), path.parent


def _resolved_path(value: str | Path, base: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


def _apply_template(data: dict[str, Any], base: Path) -> None:
    template = dict(data.get("template") or {})
    path = template.get("path")
    if not path:
        raise ValueError("template input mode requires template.path")
    metadata = load_template_metadata(_resolved_path(path, base))
    data["dimensions"] = list(metadata.shape)
    if metadata.exposure_s is not None:
        data["exposure"] = metadata.exposure_s
        data.pop("exposure_ms", None)


def _append_catalog(data: dict[str, Any], base: Path) -> None:
    catalog = dict(data.get("catalog") or {})
    mode = catalog.get("mode", "none")
    if mode in {None, "none"}:
        return
    dimensions = data.get("dimensions", [1024, 1024])
    if isinstance(dimensions, Mapping):
        height, width = int(dimensions["height"]), int(dimensions["width"])
    else:
        height, width = map(int, dimensions)
    if mode == "csv_pixel":
        path = catalog.get("path")
        if not path:
            raise ValueError("csv_pixel catalog requires catalog.path")
        stars = load_pixel_catalog(_resolved_path(path, base))
    elif mode == "random_pixel":
        magnitude_range = tuple(catalog.get("magnitude_range", [10.5, 14.5]))
        stars = random_pixel_catalog(
            int(catalog.get("count", 20)),
            width=width,
            height=height,
            seed=catalog.get("seed", data.get("seed")),
            magnitude_range=magnitude_range,
            margin_px=float(catalog.get("margin_px", 2.0)),
        )
    else:
        raise ValueError(f"unsupported catalog mode: {mode!r}")
    data["targets"] = [*(data.get("targets") or []), *stars]


def _projection(config: SimulationConfig) -> CameraProjection:
    camera = config.camera
    pitch = camera.pixel_pitch_um * 1e-6
    return CameraProjection(
        config.optics.focal_length_m,
        pitch,
        pitch,
        camera.principal_x
        if camera.principal_x is not None
        else (camera.width - 1) / 2,
        camera.principal_y
        if camera.principal_y is not None
        else (camera.height - 1) / 2,
    )


def _resolve_inertial(config: SimulationConfig, data: dict[str, Any]) -> SimulationConfig:
    inertial = [target for target in config.targets if target.model == "inertial_direction"]
    if not inertial:
        return config
    geometry = dict(data.get("geometry") or {})
    matrix = np.asarray(geometry.get("camera_to_inertial"), dtype=float)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError(
            "inertial_direction targets require geometry.camera_to_inertial (3x3)"
        )
    camera = _projection(config)
    targets = []
    for target in config.targets:
        if target.model != "inertial_direction":
            targets.append(target)
            continue
        x, y = project_los(np.asarray(target.direction), matrix, camera)
        targets.append(replace(target, model="fixed_pixel", x=x, y=y))
    return replace(config, targets=tuple(targets))


def _resolve_spice(
    config: SimulationConfig,
    data: dict[str, Any],
    base: Path,
) -> SimulationConfig:
    spice_targets = [target for target in config.targets if target.model == "spice"]
    if not spice_targets:
        return config
    values = dict(data.get("spice") or {})
    meta_value = values.get("meta_kernel")
    if not meta_value:
        raise ValueError("SPICE targets require spice.meta_kernel")
    meta_kernel = _resolved_path(meta_value, base)
    preflight = parse_meta_kernel_paths(meta_kernel)
    if preflight.missing:
        missing = "\n".join(str(path) for path in preflight.missing)
        raise FileNotFoundError(f"SPICE preflight found missing kernels:\n{missing}")
    provider = SpicePyProvider([meta_kernel])
    try:
        epoch = values.get("epoch_utc")
        if epoch is None:
            raise ValueError("SPICE mode requires spice.epoch_utc")
        et = float(provider.spice.str2et(str(epoch)))
        scene = SpiceScene(
            observer=str(values.get("observer", "-135")),
            camera_frame=str(values.get("camera_frame", "DART_DRACO")),
            inertial_frame=str(values.get("inertial_frame", "J2000")),
            aberration=str(values.get("aberration", "LT+S")),
            camera=_projection(config),
        )
        geometry = target_geometry(
            provider,
            scene,
            [str(target.spice_target) for target in spice_targets],
            et=et,
        )
        by_name = {row.name: row for row in geometry}
        targets = []
        for target in config.targets:
            if target.model != "spice":
                targets.append(target)
                continue
            row = by_name[str(target.spice_target)]
            updates: dict[str, Any] = {
                "model": "fixed_pixel",
                "x": row.x,
                "y": row.y,
            }
            if (
                target.apparent_magnitude is None
                and target.signal_electrons is None
                and target.signal_electrons_per_s is None
                and target.radius_km is not None
            ):
                sun_state = np.asarray(
                    provider.state(
                        "SUN",
                        et,
                        scene.inertial_frame,
                        scene.aberration,
                        str(target.spice_target),
                    ),
                    dtype=float,
                )
                target_to_sun = sun_state[:3]
                observer_to_target = np.asarray(row.state_j2000[:3])
                target_to_observer = -observer_to_target
                cosine = float(
                    np.dot(target_to_sun, target_to_observer)
                    / np.linalg.norm(target_to_sun)
                    / np.linalg.norm(target_to_observer)
                )
                phase_angle = float(np.arccos(np.clip(cosine, -1.0, 1.0)))
                updates["apparent_magnitude"] = apparent_magnitude_reflected(
                    sun_magnitude=float(values.get("sun_magnitude", -26.74)),
                    albedo=target.albedo,
                    radius_km=target.radius_km,
                    heliocentric_au=float(np.linalg.norm(target_to_sun) / AU_KM),
                    observer_distance_km=row.range_km,
                    phase_angle_rad=phase_angle,
                    phase_law=str(values.get("phase_law", "lambert")),
                )
            targets.append(replace(target, **updates))
    finally:
        provider.close()
    return replace(config, targets=tuple(targets))


def prepare_config(
    source: ConfigSource,
    *,
    input_mode: str | None = None,
) -> SimulationConfig:
    """Normalize all supported input modes into one simulation configuration."""

    if isinstance(source, SimulationConfig):
        return source
    data, base = _source_mapping(source)
    mode = input_mode or str(data.get("input_mode", "direct"))
    if mode not in {"direct", "physical", "preset", "template", "spice"}:
        raise ValueError(f"unsupported input mode: {mode!r}")
    if mode == "template":
        _apply_template(data, base)
    _append_catalog(data, base)
    config = load_config(data)
    config = _resolve_inertial(config, data)
    if mode == "spice" or any(target.model == "spice" for target in config.targets):
        config = _resolve_spice(config, data, base)
    return config
