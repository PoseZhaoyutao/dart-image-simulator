"""Backend sequence simulation experiments and parameter sweeps."""

from __future__ import annotations

from collections.abc import Mapping
import copy
import csv
from dataclasses import asdict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
from pathlib import Path
from typing import Any

from .io import write_run
from .paths import ConfigInput, ConfigSource, normalize_config_paths, read_config_source
from .scene import prepare_config
from .simulator import Simulator


PACKAGE_VERSION = "0.1.0"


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


@dataclass(frozen=True)
class ExperimentCaseResult:
    case_index: int
    case_id: str
    config_hash: str
    axis_values: dict[str, Any]
    status: str
    output_dir: Path
    frame_count: int
    target_rows: int
    star_rows: int
    error: str = ""


@dataclass(frozen=True)
class ExperimentResult:
    spec: ExperimentSpec
    cases: tuple[ExperimentCaseResult, ...]
    output_dir: Path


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


SUMMARY_BASE_FIELDS = [
    "case_index",
    "case_id",
    "status",
    "frame_count",
    "target_rows",
    "star_rows",
    "rendered_target_rows",
    "detectable_target_rows",
    "mean_target_snr",
    "min_target_snr",
    "max_target_snr",
    "min_distance_km",
    "max_angular_radius_px",
    "resolved_target_rows",
    "output_dir",
    "error",
]

DIAGNOSTIC_BASE_FIELDS = [
    "case_index",
    "case_id",
    "frame",
    "target_name",
    "kind",
    "x",
    "y",
    "total_electrons",
    "expected_electrons",
    "snr",
    "snr_valid",
    "detectable",
    "rendered",
    "saturated",
    "resolved",
    "angular_radius_px",
    "distance_km",
    "rejection_reason",
]

FAILED_BASE_FIELDS = ["case_index", "case_id", "error"]


def _config_hash(config: Any) -> str:
    payload = json.dumps(
        asdict(config),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def _write_table(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _truth_rows(result, case: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for frame in result.frames:
        for truth in frame.targets:
            row = {
                "case_index": case["case_index"],
                "case_id": case["case_id"],
                "frame": frame.index,
                "target_name": truth.name,
                "kind": truth.kind,
                "x": truth.x,
                "y": truth.y,
                "total_electrons": truth.total_electrons,
                "expected_electrons": truth.expected_electrons,
                "snr": truth.snr,
                "snr_valid": truth.snr_valid,
                "detectable": truth.detectable,
                "rendered": truth.rendered,
                "saturated": truth.saturated,
                "resolved": truth.resolved,
                "angular_radius_px": truth.angular_radius_px,
                "distance_km": truth.distance_km,
                "rejection_reason": truth.rejection_reason,
            }
            row.update(case["axis_values"])
            rows.append(row)
    return rows


def _summary_row(result, case: dict[str, Any], case_dir: Path) -> dict[str, Any]:
    truths = [truth for frame in result.frames for truth in frame.targets]
    targets = [truth for truth in truths if truth.kind != "star"]
    snr_values = [truth.snr for truth in targets if truth.snr is not None]
    distances = [truth.distance_km for truth in targets if truth.distance_km is not None]
    row = {
        "case_index": case["case_index"],
        "case_id": case["case_id"],
        "status": "ok",
        "frame_count": len(result.frames),
        "target_rows": len(targets),
        "star_rows": len(truths) - len(targets),
        "rendered_target_rows": sum(truth.rendered for truth in targets),
        "detectable_target_rows": sum(truth.detectable for truth in targets),
        "mean_target_snr": sum(snr_values) / len(snr_values) if snr_values else "",
        "min_target_snr": min(snr_values) if snr_values else "",
        "max_target_snr": max(snr_values) if snr_values else "",
        "min_distance_km": min(distances) if distances else "",
        "max_angular_radius_px": (
            max((truth.angular_radius_px for truth in targets), default="")
        ),
        "resolved_target_rows": sum(truth.resolved for truth in targets),
        "output_dir": str(case_dir),
        "error": "",
    }
    row.update(case["axis_values"])
    return row


def _write_manifest(
    path: Path,
    spec: ExperimentSpec,
    cases: list[ExperimentCaseResult],
) -> None:
    _write_json(
        path,
        {
            "name": spec.name,
            "package_version": PACKAGE_VERSION,
            "generated_at_utc": datetime.now(timezone.utc)
            .isoformat()
            .replace("+00:00", "Z"),
            "case_count": len(cases),
            "failed_case_count": sum(case.status == "failed" for case in cases),
            "case_error_policy": spec.case_error_policy,
            "spec": asdict(spec),
            "cases": [asdict(case) for case in cases],
            "product_roles": ["scene_float", "detector_float", "raw_dn"],
        },
    )


def run_experiment(
    source: ConfigInput | ExperimentSpec,
    output_dir: str | Path,
    *,
    base_dir: str | Path | None = None,
    input_mode: str | None = None,
) -> ExperimentResult:
    """Run a backend-only sequence simulation experiment."""

    spec = (
        source
        if isinstance(source, ExperimentSpec)
        else load_experiment(source, base_dir=base_dir)
    )
    root = Path(output_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"experiment output directory already exists: {root}")
    cases_root = root / "cases"
    cases_root.mkdir(parents=True, exist_ok=True)

    axis_names = [axis.name for axis in spec.sweep]
    case_results: list[ExperimentCaseResult] = []
    summary_rows: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, Any]] = []
    failed_rows: list[dict[str, Any]] = []

    for case in expand_cases(spec):
        case_dir = cases_root / case["case_id"]
        try:
            config = prepare_config(
                case["config"],
                input_mode=input_mode,
                base_dir=base_dir,
            )
            config_hash = _config_hash(config)
            sim_result = Simulator(config).run()
            case_dir.mkdir(parents=True, exist_ok=False)
            _write_json(case_dir / "normalized_config.json", asdict(config))
            _write_json(
                case_dir / "run_provenance.json",
                {
                    "operation": "run_experiment_case",
                    "experiment": spec.name,
                    "case_index": case["case_index"],
                    "case_id": case["case_id"],
                    "axis_values": case["axis_values"],
                    "config_hash": config_hash,
                },
            )
            write_run(sim_result, case_dir)
            diagnostic_rows.extend(_truth_rows(sim_result, case))
            summary_rows.append(_summary_row(sim_result, case, case_dir))
            truths = [truth for frame in sim_result.frames for truth in frame.targets]
            target_count = sum(truth.kind != "star" for truth in truths)
            case_results.append(
                ExperimentCaseResult(
                    case_index=case["case_index"],
                    case_id=case["case_id"],
                    config_hash=config_hash,
                    axis_values=case["axis_values"],
                    status="ok",
                    output_dir=case_dir,
                    frame_count=len(sim_result.frames),
                    target_rows=target_count,
                    star_rows=len(truths) - target_count,
                )
            )
        except Exception as error:
            if spec.case_error_policy == "fail_run":
                raise
            failed_row = {
                "case_index": case["case_index"],
                "case_id": case["case_id"],
                "error": str(error),
            }
            failed_row.update(case["axis_values"])
            failed_rows.append(failed_row)
            case_results.append(
                ExperimentCaseResult(
                    case_index=case["case_index"],
                    case_id=case["case_id"],
                    config_hash="",
                    axis_values=case["axis_values"],
                    status="failed",
                    output_dir=case_dir,
                    frame_count=0,
                    target_rows=0,
                    star_rows=0,
                    error=str(error),
                )
            )

    _write_table(root / "case_summary.csv", summary_rows, SUMMARY_BASE_FIELDS + axis_names)
    _write_table(
        root / "snr_diagnostics.csv",
        diagnostic_rows,
        DIAGNOSTIC_BASE_FIELDS + axis_names,
    )
    _write_table(root / "failed_cases.csv", failed_rows, FAILED_BASE_FIELDS + axis_names)
    _write_manifest(root / "experiment_manifest.json", spec, case_results)
    return ExperimentResult(spec=spec, cases=tuple(case_results), output_dir=root)
