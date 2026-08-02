"""Load and normalize simulator configuration from mappings or YAML."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
from typing import Any

import yaml

from .models import (
    CameraConfig,
    DetectorConfig,
    ExposureConfig,
    ObservabilityConfig,
    OpticsConfig,
    PSFConfig,
    SimulationConfig,
    SpiceConfig,
    TaskCapabilities,
    TargetConfig,
    TimelineConfig,
)
from .paths import ConfigInput, ConfigSource


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return dict(value)


def _load_mapping(source: ConfigInput) -> dict[str, Any]:
    if isinstance(source, SimulationConfig):
        raise TypeError("normalized SimulationConfig does not need mapping conversion")
    if isinstance(source, ConfigSource):
        return dict(source.data)
    if isinstance(source, Mapping):
        return dict(source)
    if not isinstance(source, (str, Path)):
        raise TypeError("config source must be a mapping, YAML path, or SimulationConfig")

    path = Path(source)
    with path.open("r", encoding="utf-8") as stream:
        loaded = yaml.safe_load(stream)
    if loaded is None:
        return {}
    if not isinstance(loaded, Mapping):
        raise TypeError("YAML configuration root must be a mapping")
    return dict(loaded)


def _camera_config(data: Mapping[str, Any]) -> CameraConfig:
    values = _mapping(data.get("camera"), "camera")

    dimensions = data.get("dimensions", data.get("shape"))
    if dimensions is not None:
        if isinstance(dimensions, Mapping):
            values["width"] = dimensions.get("width")
            values["height"] = dimensions.get("height")
        elif (
            isinstance(dimensions, Sequence)
            and not isinstance(dimensions, (str, bytes))
            and len(dimensions) == 2
        ):
            height, width = dimensions
            values["width"] = width
            values["height"] = height
        else:
            raise TypeError("dimensions must be a (height, width) pair or mapping")

    aliases = {
        "width": ("width", "image_width"),
        "height": ("height", "image_height"),
    }
    for destination, candidates in aliases.items():
        for candidate in candidates:
            if candidate in data:
                values.setdefault(destination, data[candidate])
                break

    return CameraConfig(**values)


def _positive_seconds(values: Any, scale: float = 1.0) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        values = [values]
    normalized = tuple(float(value) * scale for value in values)
    for value in normalized:
        if not math.isfinite(value) or value <= 0:
            raise ValueError("exposure values must be positive and finite seconds")
    return normalized


def _sweep_values(sweep: Any, scale: float = 1.0) -> tuple[float, ...]:
    if isinstance(sweep, Sequence) and not isinstance(sweep, (str, bytes)):
        return _positive_seconds(sweep, scale)
    values = _mapping(sweep, "exposure sweep")
    if "values" in values:
        return _positive_seconds(values["values"], scale)

    try:
        start = float(values["start"]) * scale
        stop = float(values["stop"]) * scale
        count = values["count"]
    except KeyError as error:
        raise ValueError(
            "exposure sweep requires values or start, stop, and count"
        ) from error
    if isinstance(count, bool) or not isinstance(count, int) or count < 2:
        raise ValueError("exposure sweep count must be an integer of at least 2")
    step = (stop - start) / (count - 1)
    return _positive_seconds([start + index * step for index in range(count)])


def _exposure_config(data: Mapping[str, Any]) -> ExposureConfig:
    if "exposure_ms" in data:
        if "exposure" in data:
            raise ValueError("specify exposure or exposure_ms, not both")
        return ExposureConfig(_positive_seconds(data["exposure_ms"], 1e-3))

    raw = data.get("exposure", 0.005)
    if isinstance(raw, Mapping):
        values = dict(raw)
        forms = [
            key
            for key in (
                "seconds",
                "exposure_s",
                "exposure_ms",
                "sequence",
                "sequence_ms",
                "sweep",
                "sweep_ms",
            )
            if key in values
        ]
        if len(forms) != 1:
            raise ValueError("exposure mapping must contain exactly one exposure form")
        form = forms[0]
        if form in {"seconds", "exposure_s", "exposure_ms"}:
            scale = 1e-3 if form == "exposure_ms" else 1.0
            return ExposureConfig(_positive_seconds(values[form], scale))
        if form in {"sequence", "sequence_ms"}:
            scale = 1e-3 if form.endswith("_ms") else 1.0
            return ExposureConfig(
                _positive_seconds(values[form], scale),
                mode="sequence",
            )
        scale = 1e-3 if form.endswith("_ms") else 1.0
        return ExposureConfig(_sweep_values(values[form], scale), mode="sweep")

    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return ExposureConfig(_positive_seconds(raw), mode="sequence")
    return ExposureConfig(_positive_seconds(raw))


def _timeline_config(data: Mapping[str, Any]) -> TimelineConfig:
    values = _mapping(data.get("timeline"), "timeline")
    spice = _mapping(data.get("spice"), "spice")
    if "start_epoch_utc" not in values and spice.get("epoch_utc"):
        values["start_epoch_utc"] = spice["epoch_utc"]
    return TimelineConfig(**values)


def _trajectory(value: Any) -> tuple[tuple[float, float, float], ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError("pixel_trajectory target requires trajectory")
    points = []
    for point in value:
        if isinstance(point, Mapping):
            point = (point.get("frame"), point.get("x"), point.get("y"))
        if (
            isinstance(point, (str, bytes))
            or not isinstance(point, Sequence)
            or len(point) != 3
        ):
            raise ValueError(
                "pixel_trajectory points must be (frame, x, y) triples"
            )
        try:
            points.append(tuple(float(component) for component in point))
        except (TypeError, ValueError) as error:
            raise ValueError(
                "pixel_trajectory points must contain numeric values"
            ) from error
    return tuple(points)


def _direction(value: Any) -> tuple[float, float, float]:
    if (
        isinstance(value, (str, bytes))
        or not isinstance(value, Sequence)
        or len(value) != 3
    ):
        raise ValueError(
            "inertial_direction target requires a three-vector direction"
        )
    try:
        return tuple(float(component) for component in value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "inertial_direction target requires a numeric direction"
        ) from error


def _target_config(raw: Any) -> TargetConfig:
    values = _mapping(raw, "target")
    model = values.get("model", values.get("source_mode"))
    name = values.get("name")
    psf_data = values.get("psf")
    psf = PSFConfig(**_mapping(psf_data, "target psf")) if psf_data else None

    trajectory = None
    if model == "pixel_trajectory" and "trajectory" in values:
        trajectory = _trajectory(values["trajectory"])
    direction = None
    if model == "inertial_direction" and "direction" in values:
        direction = _direction(values["direction"])

    return TargetConfig(
        name=name,
        model=model,
        kind=str(values.get("kind", "target")),
        x=float(values["x"]) if values.get("x") is not None else None,
        y=float(values["y"]) if values.get("y") is not None else None,
        trajectory=trajectory,
        direction=direction,
        spice_target=values.get("target", values.get("spice_target")),
        observer=values.get("observer"),
        psf=psf,
        signal_electrons=(
            float(values["signal_electrons"])
            if values.get("signal_electrons") is not None
            else None
        ),
        signal_electrons_per_s=(
            float(values["signal_electrons_per_s"])
            if values.get("signal_electrons_per_s") is not None
            else None
        ),
        apparent_magnitude=(
            float(values["apparent_magnitude"])
            if values.get("apparent_magnitude") is not None
            else None
        ),
        catalog_id=values.get("catalog_id"),
        ra_deg=(
            float(values["ra_deg"]) if values.get("ra_deg") is not None else None
        ),
        dec_deg=(
            float(values["dec_deg"]) if values.get("dec_deg") is not None else None
        ),
        epoch_utc=values.get("epoch_utc"),
        source_magnitude=(
            float(values["source_magnitude"])
            if values.get("source_magnitude") is not None
            else None
        ),
        converted_magnitude=(
            float(values["converted_magnitude"])
            if values.get("converted_magnitude") is not None
            else None
        ),
        radius_km=(
            float(values["radius_km"]) if values.get("radius_km") is not None else None
        ),
        albedo=float(values.get("albedo", 0.15)),
        distance_km=(
            float(values["distance_km"]) if values.get("distance_km") is not None else None
        ),
        range_rate_km_s=float(values.get("range_rate_km_s", 0.0)),
        visibility_start=values.get("visibility_start"),
        visibility_end=values.get("visibility_end"),
        reference_epoch_utc=values.get("reference_epoch_utc"),
        velocity_x_px_s=float(values.get("velocity_x_px_s", 0.0)),
        velocity_y_px_s=float(values.get("velocity_y_px_s", 0.0)),
        acceleration_x_px_s2=float(values.get("acceleration_x_px_s2", 0.0)),
        acceleration_y_px_s2=float(values.get("acceleration_y_px_s2", 0.0)),
        ra_rate_deg_s=float(values.get("ra_rate_deg_s", 0.0)),
        dec_rate_deg_s=float(values.get("dec_rate_deg_s", 0.0)),
        on_error=str(values.get("on_error", "fail_run")),
    )


def load_config(source: ConfigInput) -> SimulationConfig:
    """Return a validated, immutable configuration."""

    if isinstance(source, SimulationConfig):
        return source
    data = _load_mapping(source)
    targets_raw = data.get("targets", ())
    if isinstance(targets_raw, (str, bytes)) or not isinstance(
        targets_raw, Sequence
    ):
        raise TypeError("targets must be a sequence")

    return SimulationConfig(
        camera=_camera_config(data),
        optics=OpticsConfig(**_mapping(data.get("optics"), "optics")),
        detector=DetectorConfig(**_mapping(data.get("detector"), "detector")),
        psf=PSFConfig(**_mapping(data.get("psf"), "psf")),
        exposure=_exposure_config(data),
        timeline=_timeline_config(data),
        observability=ObservabilityConfig(
            **_mapping(data.get("observability"), "observability")
        ),
        targets=tuple(_target_config(target) for target in targets_raw),
        seed=data.get("seed"),
        mission=str(data.get("mission", "custom")),
        instrument=str(data.get("instrument", "custom")),
        capabilities=TaskCapabilities(
            **_mapping(data.get("capabilities"), "capabilities")
        ),
        spice=SpiceConfig(**_mapping(data.get("spice"), "spice")),
        deterministic=bool(data.get("deterministic", False)),
    )
