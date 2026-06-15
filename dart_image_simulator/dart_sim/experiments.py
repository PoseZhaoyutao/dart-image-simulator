"""Backend sequence simulation experiments and parameter sweeps."""

from __future__ import annotations

from collections.abc import Mapping
import copy
from dataclasses import dataclass
import hashlib
from itertools import product
import json
from pathlib import Path
from typing import Any

from .paths import ConfigInput, ConfigSource, normalize_config_paths, read_config_source


GLOBAL_SWEEP_PATHS = frozenset(
    {
        "exposure_ms",
        "exposure.seconds",
        "camera.width",
        "camera.height",
        "camera.pixel_pitch_um",
        "camera.principal_x",
        "camera.principal_y",
        "optics.focal_length_m",
        "optics.aperture_m",
        "optics.throughput",
        "optics.quantum_efficiency",
        "optics.zero_mag_photon_flux_m2_s",
        "detector.gain_e_per_dn",
        "detector.read_noise_e",
        "detector.dark_current_e_per_s",
        "detector.bias_dn",
        "detector.row_fpn_dn",
        "detector.column_fpn_dn",
        "detector.prnu_fraction",
        "detector.saturation_dn",
        "psf.model",
        "psf.sigma_px",
        "psf.sigma_x_px",
        "psf.sigma_y_px",
        "psf.alpha_px",
        "psf.beta",
        "psf.angle_deg",
        "observability.detection_threshold_snr",
        "observability.aperture_pixels",
        "observability.encircled_energy",
        "observability.sky_e_per_px_s",
    }
)

TARGET_SWEEP_PATHS = frozenset(
    {
        "apparent_magnitude",
        "signal_electrons",
        "signal_electrons_per_s",
        "distance_km",
        "range_rate_km_s",
        "velocity_x_px_s",
        "velocity_y_px_s",
        "acceleration_x_px_s2",
        "acceleration_y_px_s2",
        "ra_rate_deg_s",
        "dec_rate_deg_s",
    }
)


@dataclass(frozen=True)
class SweepAxis:
    name: str
    path: str
    values: tuple[Any, ...]
    target: str | None = None


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    base_config: dict[str, Any]
    sweep: tuple[SweepAxis, ...]
    sweep_mode: str = "cartesian"
    case_error_policy: str = "fail_run"


def _load_mapping(
    source: ConfigInput,
    *,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    if isinstance(source, ConfigSource):
        return dict(normalize_config_paths(source).data)
    if isinstance(source, Mapping):
        return copy.deepcopy(dict(source))
    resolved = read_config_source(source, base_dir=base_dir)
    return dict(normalize_config_paths(resolved).data)


def _axis(raw: Mapping[str, Any]) -> SweepAxis:
    values = tuple(raw.get("values") or ())
    return SweepAxis(
        name=str(raw["name"]),
        path=str(raw["path"]),
        values=values,
        target=raw.get("target"),
    )


def _find_target(config: dict[str, Any], name: str) -> dict[str, Any]:
    matches = [
        target for target in config.get("targets", ()) if target.get("name") == name
    ]
    if not matches:
        raise ValueError(f"target not found for sweep axis: {name}")
    if len(matches) > 1:
        raise ValueError(f"target matched more than once for sweep axis: {name}")
    return matches[0]


def _validate_axis(axis: SweepAxis, base_config: dict[str, Any]) -> None:
    if not axis.name.strip():
        raise ValueError("sweep axis name must be non-empty")
    if not axis.values:
        raise ValueError(f"sweep axis {axis.name!r} must contain values")
    if axis.target:
        if axis.path not in TARGET_SWEEP_PATHS:
            raise ValueError(f"unsupported target sweep path: {axis.path}")
        _find_target(base_config, axis.target)
        return
    if axis.path not in GLOBAL_SWEEP_PATHS:
        raise ValueError(f"unsupported sweep path: {axis.path}")


def load_experiment(
    source: ConfigInput,
    *,
    base_dir: str | Path | None = None,
) -> ExperimentSpec:
    """Load and validate a backend simulation experiment specification."""

    data = _load_mapping(source, base_dir=base_dir)
    axes = tuple(_axis(dict(item)) for item in data.get("sweep", ()))
    names = [axis.name for axis in axes]
    if len(names) != len(set(names)):
        raise ValueError("duplicate sweep axis name")
    mode = str(data.get("sweep_mode", "cartesian"))
    if mode != "cartesian":
        raise ValueError(f"unsupported sweep mode: {mode}")
    policy = str(data.get("case_error_policy", "fail_run"))
    if policy not in {"fail_run", "continue"}:
        raise ValueError(f"unsupported case_error_policy: {policy}")
    base_config = copy.deepcopy(dict(data["base_config"]))
    for axis in axes:
        _validate_axis(axis, base_config)
    return ExperimentSpec(
        name=str(data["name"]),
        base_config=base_config,
        sweep=axes,
        sweep_mode=mode,
        case_error_policy=policy,
    )


def _set_path(config: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    cursor = config
    for part in parts[:-1]:
        next_value = cursor.setdefault(part, {})
        if not isinstance(next_value, dict):
            raise ValueError(f"cannot set nested sweep path through non-mapping: {path}")
        cursor = next_value
    cursor[parts[-1]] = value


def _apply_axis(config: dict[str, Any], axis: SweepAxis, value: Any) -> None:
    if axis.target:
        _find_target(config, axis.target)[axis.path] = value
    else:
        _set_path(config, axis.path, value)


def _case_id(index: int, axis_values: dict[str, Any]) -> str:
    payload = json.dumps(axis_values, ensure_ascii=True, sort_keys=True, default=str)
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:8]
    return f"case_{index:04d}_{digest}"


def expand_cases(spec: ExperimentSpec) -> tuple[dict[str, Any], ...]:
    """Expand an experiment spec into deterministic case dictionaries."""

    cases = []
    value_sets = [axis.values for axis in spec.sweep]
    for case_index, values in enumerate(product(*value_sets)):
        config = copy.deepcopy(spec.base_config)
        axis_values = {}
        for axis, value in zip(spec.sweep, values):
            axis_values[axis.name] = value
            _apply_axis(config, axis, value)
        cases.append(
            {
                "case_index": case_index,
                "case_id": _case_id(case_index, axis_values),
                "axis_values": axis_values,
                "config": config,
            }
        )
    return tuple(cases)
