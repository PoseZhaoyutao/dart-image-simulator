"""High-level input-mode preparation shared by Python, CLI, and GUI."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from .catalogs import load_pixel_catalog, random_pixel_catalog
from .config import load_config
from .errors import DartSimError
from .geometry import CameraProjection, project_los
from .input_modes import load_template_metadata
from .models import SimulationConfig
from .paths import ConfigInput, normalize_config_paths, read_config_source
from .spice_backend import parse_meta_kernel_paths


def _apply_template(data: dict[str, Any]) -> None:
    template = dict(data.get("template") or {})
    path = template.get("path")
    if not path:
        raise ValueError("template input mode requires template.path")
    metadata = load_template_metadata(Path(path))
    data["dimensions"] = list(metadata.shape)
    if metadata.exposure_s is not None:
        data["exposure"] = metadata.exposure_s
        data.pop("exposure_ms", None)


def _append_catalog(data: dict[str, Any]) -> None:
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
        stars = load_pixel_catalog(Path(path))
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
) -> SimulationConfig:
    spice_targets = [target for target in config.targets if target.model == "spice"]
    if not spice_targets:
        return config
    values = dict(data.get("spice") or {})
    meta_value = values.get("meta_kernel")
    if not meta_value:
        raise ValueError("SPICE targets require spice.meta_kernel")
    meta_kernel = Path(meta_value)
    preflight = parse_meta_kernel_paths(meta_kernel)
    if preflight.parse_errors:
        raise DartSimError(
            code="SPICE-E003",
            message_zh="无法解析 SPICE meta-kernel",
            context={
                "Meta-kernel": str(meta_kernel),
                "错误": "；".join(preflight.parse_errors),
            },
            suggestion_zh="检查 PATH_SYMBOLS、PATH_VALUES 和 KERNELS_TO_LOAD。",
        )
    if preflight.missing:
        raise DartSimError(
            code="SPICE-E002",
            message_zh="SPICE meta-kernel 引用了缺失文件",
            context={
                "Meta-kernel": str(meta_kernel),
                "缺失文件": "\n".join(str(path) for path in preflight.missing),
            },
            suggestion_zh="补齐任务核目录后重新运行预检。",
        )
    return config


def prepare_config(
    source: ConfigInput,
    *,
    input_mode: str | None = None,
    base_dir: str | Path | None = None,
) -> SimulationConfig:
    """Normalize all supported input modes into one simulation configuration."""

    if isinstance(source, SimulationConfig):
        return source
    resolved_source = normalize_config_paths(
        read_config_source(source, base_dir=base_dir)
    )
    data = dict(resolved_source.data)
    mode = input_mode or str(data.get("input_mode", "direct"))
    if mode not in {"direct", "physical", "preset", "template", "spice"}:
        raise ValueError(f"unsupported input mode: {mode!r}")
    if mode == "template":
        _apply_template(data)
    _append_catalog(data)
    config = load_config(data)
    config = _resolve_inertial(config, data)
    if mode == "spice" or any(target.model == "spice" for target in config.targets):
        config = _resolve_spice(config, data)
    return config
