# Backend Sequence Simulation Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a backend-only sequence simulation and parameter-sweep engine for `dart_sim`.

**Architecture:** Add a focused `dart_sim.experiments` orchestration module that expands sweep configs into `SimulationConfig` cases, delegates rendering to the existing `Simulator`, and writes per-case plus experiment-level diagnostics. Keep low-level physics in existing modules; only extend truth with midpoint `distance_km` so SNR-vs-range summaries are evidence-backed.

**Tech Stack:** Python 3.11 in `dart-adsunet`, dataclasses, PyYAML, NumPy, Astropy FITS, pytest, existing `dart_sim` services/CLI patterns.

---

## Scope Check

The approved spec is one subsystem: backend sequence simulation and parameter sweeps. It does not include frontend, GUI, Streamlit, webplatform, external downloads, or ADSUNet changes.

Spec reference: `docs/superpowers/specs/2026-06-15-backend-sequence-simulation-design.md`

## File Structure

- Create `dart_image_simulator/dart_sim/experiments.py`
  - Owns experiment dataclasses, YAML/mapping loading, sweep validation, Cartesian expansion, config mutation, case execution, and experiment summary writers.
- Modify `dart_image_simulator/dart_sim/simulator.py`
  - Add optional `distance_km` to `TargetTruth`; populate it from the midpoint range already computed during rendering.
- Modify `dart_image_simulator/dart_sim/io.py`
  - Treat `distance_km` as an optional float field for FITS truth output.
- Modify `dart_image_simulator/dart_sim/services.py`
  - Add a service facade for running backend experiments.
- Modify `dart_image_simulator/dart_sim/cli.py`
  - Add `dart-sim experiment run`.
- Modify `dart_image_simulator/dart_sim/__init__.py`
  - Export stable experiment API names only after tests cover them.
- Create `dart_image_simulator/configs/experiments/moving_multi_target_sweep.yaml`
  - Small local backend example.
- Create `dart_image_simulator/configs/experiments/range_magnitude_camera_sweep.yaml`
  - Sweep example for magnitude, range, and camera/detector parameters.
- Create `dart_image_simulator/tests/test_experiments.py`
  - Unit and integration tests for experiment loading, expansion, mutation, running, diagnostics, and failure policy.
- Create `dart_image_simulator/tests/test_experiment_cli.py`
  - CLI smoke tests for `experiment run`.

## Chunk 1: Data Model, Sweep Expansion, and Distance Truth

### Task 1: Add RED tests for experiment loading and Cartesian expansion

**Files:**
- Create: `dart_image_simulator/tests/test_experiments.py`
- Create later: `dart_image_simulator/dart_sim/experiments.py`

- [ ] **Step 1: Write failing tests**

Add these tests to `dart_image_simulator/tests/test_experiments.py`:

```python
from copy import deepcopy

import pytest

from dart_sim.experiments import expand_cases, load_experiment


def _base_config():
    return {
        "input_mode": "direct",
        "dimensions": [32, 32],
        "seed": 20260615,
        "exposure_ms": 5,
        "targets": [
            {
                "name": "primary",
                "model": "fixed_pixel",
                "x": 12.0,
                "y": 16.0,
                "apparent_magnitude": 8.0,
                "distance_km": 100000.0,
                "radius_km": 0.08,
            }
        ],
    }


def test_load_experiment_expands_cartesian_cases():
    spec = load_experiment(
        {
            "name": "cartesian_probe",
            "base_config": _base_config(),
            "sweep": [
                {
                    "name": "primary_mag",
                    "target": "primary",
                    "path": "apparent_magnitude",
                    "values": [8.0, 10.0],
                },
                {
                    "name": "read_noise",
                    "path": "detector.read_noise_e",
                    "values": [5.0, 12.0],
                },
            ],
        }
    )

    cases = expand_cases(spec)

    assert [case["case_index"] for case in cases] == [0, 1, 2, 3]
    assert cases[0]["axis_values"] == {"primary_mag": 8.0, "read_noise": 5.0}
    assert cases[-1]["axis_values"] == {"primary_mag": 10.0, "read_noise": 12.0}
    assert cases[0]["config"]["targets"][0]["apparent_magnitude"] == 8.0
    assert cases[-1]["config"]["targets"][0]["apparent_magnitude"] == 10.0
    assert cases[-1]["config"]["detector"]["read_noise_e"] == 12.0


def test_expand_cases_does_not_mutate_base_config():
    original = _base_config()
    before = deepcopy(original)
    spec = load_experiment(
        {
            "name": "mutation_probe",
            "base_config": original,
            "sweep": [
                {
                    "name": "distance",
                    "target": "primary",
                    "path": "distance_km",
                    "values": [100000.0, 50000.0],
                }
            ],
        }
    )

    expand_cases(spec)

    assert original == before


@pytest.mark.parametrize(
    "bad_spec, match",
    [
        (
            {
                "name": "bad",
                "base_config": _base_config(),
                "sweep": [
                    {"name": "x", "path": "detector.nope", "values": [1]},
                ],
            },
            "unsupported sweep path",
        ),
        (
            {
                "name": "bad",
                "base_config": _base_config(),
                "sweep": [
                    {"name": "dup", "path": "detector.read_noise_e", "values": [1]},
                    {"name": "dup", "path": "detector.gain_e_per_dn", "values": [2]},
                ],
            },
            "duplicate sweep axis",
        ),
        (
            {
                "name": "bad",
                "base_config": _base_config(),
                "sweep": [
                    {
                        "name": "missing_target",
                        "target": "secondary",
                        "path": "apparent_magnitude",
                        "values": [9],
                    }
                ],
            },
            "target not found",
        ),
    ],
)
def test_load_experiment_rejects_invalid_axes(bad_spec, match):
    with pytest.raises(ValueError, match=match):
        load_experiment(bad_spec)
```

- [ ] **Step 2: Run test to verify RED**

Run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet python -m pytest tests/test_experiments.py -q
```

Expected: FAIL during import with `ModuleNotFoundError: No module named 'dart_sim.experiments'`.

### Task 2: Implement experiment dataclasses, validation, mutation, and expansion

**Files:**
- Create: `dart_image_simulator/dart_sim/experiments.py`
- Test: `dart_image_simulator/tests/test_experiments.py`

- [ ] **Step 1: Write minimal implementation**

Create `dart_image_simulator/dart_sim/experiments.py` with:

```python
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import copy
import hashlib
import json
from typing import Any

import yaml

from .paths import ConfigInput, ConfigSource, normalize_config_paths, read_config_source


GLOBAL_SWEEP_PATHS = frozenset({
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
})

TARGET_SWEEP_PATHS = frozenset({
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
})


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


def _load_mapping(source: ConfigInput, *, base_dir: str | Path | None = None) -> dict[str, Any]:
    if isinstance(source, ConfigSource):
        return dict(normalize_config_paths(source).data)
    if isinstance(source, dict):
        return copy.deepcopy(source)
    if isinstance(source, (str, Path)):
        resolved = read_config_source(source, base_dir=base_dir)
        return dict(normalize_config_paths(resolved).data)
    raise TypeError("experiment source must be a mapping or YAML path")


def _axis(raw: dict[str, Any]) -> SweepAxis:
    values = tuple(raw.get("values") or ())
    return SweepAxis(
        name=str(raw["name"]),
        path=str(raw["path"]),
        values=values,
        target=raw.get("target"),
    )


def _find_target(config: dict[str, Any], name: str) -> dict[str, Any]:
    matches = [target for target in config.get("targets", []) if target.get("name") == name]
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
    elif axis.path not in GLOBAL_SWEEP_PATHS:
        raise ValueError(f"unsupported sweep path: {axis.path}")


def load_experiment(source: ConfigInput, *, base_dir: str | Path | None = None) -> ExperimentSpec:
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
```

- [ ] **Step 2: Run tests to verify GREEN**

Run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet python -m pytest tests/test_experiments.py -q
```

Expected: tests in Task 1 pass.

- [ ] **Step 3: Commit**

```powershell
git add dart_image_simulator/dart_sim/experiments.py dart_image_simulator/tests/test_experiments.py
git commit -m "feat: add experiment sweep expansion"
```

### Task 3: Add RED test for midpoint distance truth

**Files:**
- Modify: `dart_image_simulator/tests/test_experiments.py`
- Modify later: `dart_image_simulator/dart_sim/simulator.py`
- Modify later: `dart_image_simulator/dart_sim/io.py`

- [ ] **Step 1: Write failing test**

Append:

```python
from dart_sim import Simulator, prepare_config
from dart_sim.io import write_run


def test_target_truth_records_midpoint_distance(tmp_path):
    cfg = prepare_config(
        {
            "dimensions": [32, 32],
            "exposure_ms": 10,
            "seed": 1,
            "targets": [
                {
                    "name": "approach",
                    "model": "fixed_pixel",
                    "x": 16,
                    "y": 16,
                    "signal_electrons": 5000,
                    "radius_km": 0.08,
                    "distance_km": 1000.0,
                    "range_rate_km_s": -10.0,
                    "reference_epoch_utc": "2000-01-01T12:00:00Z",
                }
            ],
        }
    )

    result = Simulator(cfg).run()
    truth = result.frames[0].targets[0]

    assert truth.distance_km == pytest.approx(999.95)

    paths = write_run(result, tmp_path)
    text = paths["targets"].read_text(encoding="utf-8")
    assert "distance_km" in text
    assert "999.95" in text
```

- [ ] **Step 2: Run test to verify RED**

Run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet python -m pytest tests/test_experiments.py::test_target_truth_records_midpoint_distance -q
```

Expected: FAIL with `AttributeError: 'TargetTruth' object has no attribute 'distance_km'`.

### Task 4: Implement midpoint distance truth

**Files:**
- Modify: `dart_image_simulator/dart_sim/simulator.py`
- Modify: `dart_image_simulator/dart_sim/io.py`
- Test: `dart_image_simulator/tests/test_experiments.py`

- [ ] **Step 1: Add `distance_km` to truth model and writers**

In `TargetTruth`, add:

```python
distance_km: float | None = None
```

In `_invalid_truth`, pass:

```python
distance_km=None,
```

In the `TargetTruth(...)` creation in `_run_frame`, pass:

```python
distance_km=entry["distance_km"],
```

In the `resolved.append({...})` payload, add:

```python
"distance_km": distance_km,
```

In `dart_sim/io.py`, add `"distance_km"` to `_OPTIONAL_FLOAT_FIELDS`.

- [ ] **Step 2: Run test to verify GREEN**

Run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet python -m pytest tests/test_experiments.py::test_target_truth_records_midpoint_distance tests/test_io.py tests/test_extended_body.py -q
```

Expected: all selected tests pass.

- [ ] **Step 3: Commit**

```powershell
git add dart_image_simulator/dart_sim/simulator.py dart_image_simulator/dart_sim/io.py dart_image_simulator/tests/test_experiments.py
git commit -m "feat: record target midpoint distance"
```

## Chunk 2: Experiment Runner and Diagnostics

### Task 5: Add RED integration test for successful experiment outputs

**Files:**
- Modify: `dart_image_simulator/tests/test_experiments.py`
- Modify later: `dart_image_simulator/dart_sim/experiments.py`

- [ ] **Step 1: Write failing test**

Append:

```python
import csv
import json
from pathlib import Path

from dart_sim.experiments import run_experiment


def _experiment_spec():
    return {
        "name": "moving_sweep",
        "base_config": {
            "input_mode": "direct",
            "dimensions": [48, 48],
            "seed": 20260615,
            "exposure_ms": 20,
            "timeline": {
                "start_epoch_utc": "2022-09-26T23:14:00Z",
                "cadence_s": 0.25,
                "frame_count": 3,
                "integration_samples": 3,
            },
            "detector": {"read_noise_e": 5.0, "gain_e_per_dn": 15.0},
            "observability": {"detection_threshold_snr": 5.0},
            "targets": [
                {
                    "name": "primary",
                    "model": "fixed_pixel",
                    "x": 12.0,
                    "y": 24.0,
                    "velocity_x_px_s": 2.0,
                    "reference_epoch_utc": "2022-09-26T23:14:00Z",
                    "apparent_magnitude": 6.0,
                    "radius_km": 0.08,
                    "distance_km": 100000.0,
                },
                {
                    "name": "faint",
                    "model": "fixed_pixel",
                    "x": 34.0,
                    "y": 24.0,
                    "signal_electrons": 1.0,
                },
            ],
        },
        "sweep": [
            {
                "name": "primary_mag",
                "target": "primary",
                "path": "apparent_magnitude",
                "values": [6.0, 10.0],
            }
        ],
    }


def _read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_run_experiment_writes_case_products_and_diagnostics(tmp_path):
    result = run_experiment(_experiment_spec(), tmp_path)

    assert len(result.cases) == 2
    assert (tmp_path / "experiment_manifest.json").exists()
    assert (tmp_path / "case_summary.csv").exists()
    assert (tmp_path / "snr_diagnostics.csv").exists()
    assert (tmp_path / "cases" / result.cases[0].case_id / "sequence_index.csv").exists()
    assert (tmp_path / "cases" / result.cases[0].case_id / "fits" / "detector_float_cube.fits").exists()

    summary = _read_csv(tmp_path / "case_summary.csv")
    diagnostics = _read_csv(tmp_path / "snr_diagnostics.csv")
    manifest = json.loads((tmp_path / "experiment_manifest.json").read_text(encoding="utf-8"))

    assert [row["primary_mag"] for row in summary] == ["6.0", "10.0"]
    assert all(row["status"] == "ok" for row in summary)
    assert any(row["target_name"] == "faint" and row["rendered"] == "False" for row in diagnostics)
    assert manifest["name"] == "moving_sweep"
    assert manifest["case_count"] == 2
```

- [ ] **Step 2: Run test to verify RED**

Run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet python -m pytest tests/test_experiments.py::test_run_experiment_writes_case_products_and_diagnostics -q
```

Expected: FAIL with `ImportError` or `AttributeError` because `run_experiment` does not exist yet.

### Task 6: Implement case runner and summary writers

**Files:**
- Modify: `dart_image_simulator/dart_sim/experiments.py`
- Test: `dart_image_simulator/tests/test_experiments.py`

- [ ] **Step 1: Add result dataclasses and runner**

Add:

```python
from dataclasses import asdict
from datetime import datetime, timezone
import csv

from . import __version__
from .scene import prepare_config
from .simulator import Simulator
from .io import write_run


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
```

Implement helpers:

```python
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
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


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
```

Implement `run_experiment` with this structure:

```python
def run_experiment(
    source: ConfigInput | ExperimentSpec,
    output_dir: str | Path,
    *,
    base_dir: str | Path | None = None,
    input_mode: str | None = None,
) -> ExperimentResult:
    spec = source if isinstance(source, ExperimentSpec) else load_experiment(source, base_dir=base_dir)
    root = Path(output_dir)
    if root.exists():
        raise FileExistsError(f"experiment output directory already exists: {root}")
    cases_root = root / "cases"
    cases_root.mkdir(parents=True)

    case_results: list[ExperimentCaseResult] = []
    summary_rows: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, Any]] = []
    failed_rows: list[dict[str, Any]] = []

    for case in expand_cases(spec):
        case_dir = cases_root / case["case_id"]
        try:
            config = prepare_config(case["config"], input_mode=input_mode, base_dir=base_dir)
            config_hash = _config_hash(config)
            sim_result = Simulator(config).run()
            case_dir.mkdir(parents=True)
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
            case_results.append(
                ExperimentCaseResult(
                    case_index=case["case_index"],
                    case_id=case["case_id"],
                    config_hash=config_hash,
                    axis_values=case["axis_values"],
                    status="ok",
                    output_dir=case_dir,
                    frame_count=len(sim_result.frames),
                    target_rows=sum(t.kind != "star" for f in sim_result.frames for t in f.targets),
                    star_rows=sum(t.kind == "star" for f in sim_result.frames for t in f.targets),
                )
            )
        except Exception as error:
            if spec.case_error_policy == "fail_run":
                raise
            row = {
                "case_index": case["case_index"],
                "case_id": case["case_id"],
                "error": str(error),
                **case["axis_values"],
            }
            failed_rows.append(row)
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

    _write_table(root / "case_summary.csv", summary_rows)
    _write_table(root / "snr_diagnostics.csv", diagnostic_rows)
    _write_table(root / "failed_cases.csv", failed_rows)
    _write_manifest(root / "experiment_manifest.json", spec, case_results)
    return ExperimentResult(spec=spec, cases=tuple(case_results), output_dir=root)
```

Also implement `_summary_row`, `_write_table`, and `_write_manifest` in the same
module. `_write_table` must write a header even when `rows` is empty by using
fixed field lists for `case_summary.csv`, `snr_diagnostics.csv`, and
`failed_cases.csv`.

The runner must:

1. rejects an existing output directory;
2. creates `cases/`;
3. loops through `expand_cases`;
4. validates each case with `prepare_config`;
5. runs `Simulator(config).run()`;
6. writes `normalized_config.json`, `run_provenance.json`, and `write_run` outputs per case;
7. accumulates `case_summary.csv`, `snr_diagnostics.csv`, `failed_cases.csv`, and `experiment_manifest.json`;
8. returns `ExperimentResult`.

- [ ] **Step 2: Run integration test**

Run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet python -m pytest tests/test_experiments.py::test_run_experiment_writes_case_products_and_diagnostics -q
```

Expected: PASS.

- [ ] **Step 3: Run all experiment tests**

Run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet python -m pytest tests/test_experiments.py -q
```

Expected: PASS.

- [ ] **Step 4: Commit**

```powershell
git add dart_image_simulator/dart_sim/experiments.py dart_image_simulator/tests/test_experiments.py
git commit -m "feat: run sequence simulation experiments"
```

### Task 7: Add RED test for `case_error_policy: continue`

**Files:**
- Modify: `dart_image_simulator/tests/test_experiments.py`
- Modify later: `dart_image_simulator/dart_sim/experiments.py`

- [ ] **Step 1: Write failing test**

Append:

```python
def test_run_experiment_continue_records_failed_case(tmp_path):
    spec = _experiment_spec()
    spec["case_error_policy"] = "continue"
    spec["sweep"] = [
        {
            "name": "bad_read_noise",
            "path": "detector.read_noise_e",
            "values": [5.0, -1.0],
        }
    ]

    result = run_experiment(spec, tmp_path)
    failed = _read_csv(tmp_path / "failed_cases.csv")
    summary = _read_csv(tmp_path / "case_summary.csv")

    assert len(result.cases) == 2
    assert [case.status for case in result.cases] == ["ok", "failed"]
    assert len(summary) == 1
    assert len(failed) == 1
    assert failed[0]["case_index"] == "1"
    assert "read_noise_e" in failed[0]["error"]
```

- [ ] **Step 2: Run test to verify RED**

Run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet python -m pytest tests/test_experiments.py::test_run_experiment_continue_records_failed_case -q
```

Expected: FAIL because failed cases are not yet recorded or policy is not honored.

- [ ] **Step 3: Implement continue policy**

In `run_experiment`, catch exceptions per case. If policy is:

- `fail_run`: re-raise after writing no success row for the failed case.
- `continue`: append an `ExperimentCaseResult(status="failed", error=str(error))`, write a `failed_cases.csv` row, and continue to the next case.

- [ ] **Step 4: Verify GREEN**

Run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet python -m pytest tests/test_experiments.py::test_run_experiment_continue_records_failed_case -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add dart_image_simulator/dart_sim/experiments.py dart_image_simulator/tests/test_experiments.py
git commit -m "feat: record failed experiment cases"
```

## Chunk 3: Services, CLI, and Example Configs

### Task 8: Add RED service facade test

**Files:**
- Modify: `dart_image_simulator/tests/test_experiments.py`
- Modify later: `dart_image_simulator/dart_sim/services.py`

- [ ] **Step 1: Write failing test**

Append:

```python
from dart_sim.services import run_experiment_service


def test_run_experiment_service_returns_service_result(tmp_path):
    service = run_experiment_service(_experiment_spec(), tmp_path)

    assert service.operation == "run_experiment"
    assert service.ok
    assert service.data["case_count"] == 2
    assert service.data["result"].output_dir == tmp_path
```

- [ ] **Step 2: Run test to verify RED**

Run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet python -m pytest tests/test_experiments.py::test_run_experiment_service_returns_service_result -q
```

Expected: FAIL because `run_experiment_service` is missing.

- [ ] **Step 3: Implement service facade**

Modify `dart_image_simulator/dart_sim/services.py`:

```python
from .experiments import run_experiment


def run_experiment_service(
    source: ConfigInput,
    output_dir: str | Path,
    *,
    base_dir: str | Path | None = None,
    input_mode: str | None = None,
) -> ServiceResult:
    result = run_experiment(
        source,
        output_dir,
        base_dir=base_dir,
        input_mode=input_mode,
    )
    failed = sum(case.status == "failed" for case in result.cases)
    return ServiceResult(
        operation="run_experiment",
        data={
            "result": result,
            "case_count": len(result.cases),
            "failed_case_count": failed,
            "output_dir": result.output_dir,
        },
        ok=failed == 0,
    )
```

- [ ] **Step 4: Verify GREEN**

Run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet python -m pytest tests/test_experiments.py::test_run_experiment_service_returns_service_result -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add dart_image_simulator/dart_sim/services.py dart_image_simulator/tests/test_experiments.py
git commit -m "feat: expose experiment service facade"
```

### Task 9: Add RED CLI test for `dart-sim experiment run`

**Files:**
- Create: `dart_image_simulator/tests/test_experiment_cli.py`
- Modify later: `dart_image_simulator/dart_sim/cli.py`

- [ ] **Step 1: Write failing CLI test**

Create `dart_image_simulator/tests/test_experiment_cli.py`:

```python
import json

import yaml

from dart_sim.cli import main


def _cli_spec():
    return {
        "name": "cli_probe",
        "base_config": {
            "input_mode": "direct",
            "dimensions": [32, 32],
            "seed": 20260615,
            "exposure_ms": 5,
            "targets": [
                {
                    "name": "primary",
                    "model": "fixed_pixel",
                    "x": 16,
                    "y": 16,
                    "signal_electrons": 5000,
                }
            ],
        },
        "sweep": [
            {
                "name": "read_noise",
                "path": "detector.read_noise_e",
                "values": [5.0, 10.0],
            }
        ],
    }


def test_experiment_run_cli_writes_outputs(tmp_path, capsys):
    config_path = tmp_path / "experiment.yaml"
    output_dir = tmp_path / "out"
    config_path.write_text(yaml.safe_dump(_cli_spec()), encoding="utf-8")

    exit_code = main(
        [
            "experiment",
            "run",
            "--config",
            str(config_path),
            "--output-dir",
            str(output_dir),
        ]
    )

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert exit_code == 0
    assert payload["operation"] == "run_experiment"
    assert payload["case_count"] == 2
    assert (output_dir / "case_summary.csv").exists()
```

- [ ] **Step 2: Run test to verify RED**

Run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet python -m pytest tests/test_experiment_cli.py -q
```

Expected: FAIL because `experiment` command is not recognized.

- [ ] **Step 3: Implement CLI command**

Modify `build_parser()` in `dart_image_simulator/dart_sim/cli.py`:

```python
experiment = sub.add_parser("experiment", help="运行后端序列仿真实验")
experiment_sub = experiment.add_subparsers(dest="experiment_command", required=True)
experiment_run = experiment_sub.add_parser("run", help="运行参数扫描实验")
experiment_run.add_argument("--config", required=True)
experiment_run.add_argument("--output-dir", required=True)
```

Modify `_run(args)`:

```python
if args.command == "experiment" and args.experiment_command == "run":
    service = run_experiment_service(args.config, args.output_dir)
    result = service.data["result"]
    return {
        "operation": "run_experiment",
        "case_count": service.data["case_count"],
        "failed_case_count": service.data["failed_case_count"],
        "output_dir": str(result.output_dir.resolve()),
        "cases": [
            {
                "case_index": case.case_index,
                "case_id": case.case_id,
                "status": case.status,
                "error": case.error,
            }
            for case in result.cases
        ],
    }
```

Import `run_experiment_service` from `dart_sim.services`.

- [ ] **Step 4: Verify GREEN**

Run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet python -m pytest tests/test_experiment_cli.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add dart_image_simulator/dart_sim/cli.py dart_image_simulator/tests/test_experiment_cli.py
git commit -m "feat: add experiment CLI"
```

### Task 10: Add example configs and public exports

**Files:**
- Modify: `dart_image_simulator/dart_sim/__init__.py`
- Create: `dart_image_simulator/configs/experiments/moving_multi_target_sweep.yaml`
- Create: `dart_image_simulator/configs/experiments/range_magnitude_camera_sweep.yaml`
- Modify: `dart_image_simulator/tests/test_experiments.py`

- [ ] **Step 1: Write failing test for example configs**

Append:

```python
from pathlib import Path

from dart_sim import ExperimentSpec, SweepAxis


def test_public_experiment_exports_exist():
    assert ExperimentSpec.__name__ == "ExperimentSpec"
    assert SweepAxis.__name__ == "SweepAxis"


def test_example_experiment_configs_load():
    root = Path(__file__).resolve().parents[1]
    for relative in [
        "configs/experiments/moving_multi_target_sweep.yaml",
        "configs/experiments/range_magnitude_camera_sweep.yaml",
    ]:
        spec = load_experiment(root / relative)
        assert spec.name
        assert spec.sweep
```

- [ ] **Step 2: Run test to verify RED**

Run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet python -m pytest tests/test_experiments.py::test_public_experiment_exports_exist tests/test_experiments.py::test_example_experiment_configs_load -q
```

Expected: FAIL because exports and example files are missing.

- [ ] **Step 3: Export stable API**

Modify `dart_image_simulator/dart_sim/__init__.py`:

```python
from .experiments import ExperimentCaseResult, ExperimentResult, ExperimentSpec, SweepAxis, load_experiment, run_experiment
```

Add these names to `__all__`.

- [ ] **Step 4: Add example YAML files**

Create `moving_multi_target_sweep.yaml`:

```yaml
name: moving_multi_target_sweep
base_config:
  input_mode: direct
  dimensions: [96, 96]
  seed: 20260615
  exposure_ms: 20
  timeline:
    start_epoch_utc: "2022-09-26T23:14:00Z"
    cadence_s: 0.25
    frame_count: 5
    integration_samples: 3
    integration_rule: midpoint
  detector:
    gain_e_per_dn: 15.0
    read_noise_e: 12.0
    saturation_dn: 65535
  observability:
    detection_product: detector_float
    detection_threshold_snr: 5.0
  psf:
    model: gaussian_integrated
    sigma_px: 1.2
  targets:
    - name: primary
      model: fixed_pixel
      x: 32.0
      y: 48.0
      velocity_x_px_s: 1.5
      velocity_y_px_s: -0.2
      reference_epoch_utc: "2022-09-26T23:14:00Z"
      apparent_magnitude: 8.0
      radius_km: 0.08
      distance_km: 100000.0
      range_rate_km_s: -0.2
    - name: companion
      model: fixed_pixel
      x: 66.0
      y: 42.0
      velocity_x_px_s: -0.4
      reference_epoch_utc: "2022-09-26T23:14:00Z"
      signal_electrons_per_s: 6000.0
case_error_policy: fail_run
sweep:
  - name: primary_mag
    target: primary
    path: apparent_magnitude
    values: [6.0, 9.0, 12.0]
  - name: read_noise_e
    path: detector.read_noise_e
    values: [5.0, 12.0]
```

Create `range_magnitude_camera_sweep.yaml` with:

```yaml
name: range_magnitude_camera_sweep
base_config:
  input_mode: direct
  dimensions: [96, 96]
  seed: 20260615
  exposure_ms: 10
  timeline:
    start_epoch_utc: "2022-09-26T23:14:00Z"
    cadence_s: 0.2
    frame_count: 4
    integration_samples: 3
  camera:
    pixel_pitch_um: 13.0
  optics:
    focal_length_m: 2.6283343
    aperture_m: 0.20828
    throughput: 0.5
    quantum_efficiency: 0.5
  detector:
    gain_e_per_dn: 15.0
    read_noise_e: 12.0
  targets:
    - name: target
      model: fixed_pixel
      x: 48.0
      y: 48.0
      apparent_magnitude: 8.0
      radius_km: 0.08
      distance_km: 100000.0
sweep:
  - name: mag
    target: target
    path: apparent_magnitude
    values: [6.0, 9.0, 12.0]
  - name: range_km
    target: target
    path: distance_km
    values: [200000.0, 100000.0, 50000.0]
  - name: read_noise_e
    path: detector.read_noise_e
    values: [5.0, 12.0]
```

- [ ] **Step 5: Verify GREEN**

Run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet python -m pytest tests/test_experiments.py::test_public_experiment_exports_exist tests/test_experiments.py::test_example_experiment_configs_load -q
```

Expected: PASS.

- [ ] **Step 6: Commit**

```powershell
git add dart_image_simulator/dart_sim/__init__.py dart_image_simulator/configs/experiments/moving_multi_target_sweep.yaml dart_image_simulator/configs/experiments/range_magnitude_camera_sweep.yaml dart_image_simulator/tests/test_experiments.py
git commit -m "feat: add experiment examples"
```

## Chunk 4: Final Verification and Cleanup

### Task 11: Focused regression verification

**Files:**
- Verify only; modify implementation only if tests expose a defect.

- [ ] **Step 1: Run focused suite**

Run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet python -m pytest tests/test_experiments.py tests/test_experiment_cli.py tests/test_target_motion.py tests/test_mixed_targets.py tests/test_target_snr_gating.py tests/test_extended_body.py -q --basetemp ..\tmp_pytest_backend_sequence_sim_20260615
```

Expected: all selected tests pass.

- [ ] **Step 2: Fix any focused failures with TDD**

If a failure appears, write or adjust a narrowly targeted failing test first, run it to confirm RED, then make the minimal implementation change and re-run the focused suite.

- [ ] **Step 3: Commit verification fixes if needed**

```powershell
git add <specific changed files>
git commit -m "fix: stabilize experiment backend"
```

### Task 12: CLI smoke run against an example config

**Files:**
- Verify only; output under `dart_image_simulator/output/experiments/`.

- [ ] **Step 1: Run CLI smoke**

Run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet dart-sim experiment run --config configs/experiments/moving_multi_target_sweep.yaml --output-dir output/experiments/moving_multi_target_sweep_smoke_20260615
```

Expected: exit 0 and JSON output with `"operation": "run_experiment"` and a positive `"case_count"`.

- [ ] **Step 2: Inspect produced files**

Run:

```powershell
Get-ChildItem output/experiments/moving_multi_target_sweep_smoke_20260615
```

Expected: `experiment_manifest.json`, `case_summary.csv`, `snr_diagnostics.csv`, `failed_cases.csv`, and `cases/`.

- [ ] **Step 3: Inspect summary head**

Run:

```powershell
Get-Content output/experiments/moving_multi_target_sweep_smoke_20260615/case_summary.csv -TotalCount 5
```

Expected: header includes `case_index`, `case_id`, `status`, `mean_target_snr`, and sweep axis columns.

### Task 13: Full simulator test pass

**Files:**
- Verify only unless failures are caused by this feature.

- [ ] **Step 1: Run full simulator tests**

Run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet python -m pytest tests -q --basetemp ..\tmp_pytest_backend_sequence_sim_full_20260615
```

Expected: all simulator tests pass.

- [ ] **Step 2: Review Git diff**

Run:

```powershell
git diff --stat
git diff -- dart_image_simulator/dart_sim/experiments.py dart_image_simulator/dart_sim/simulator.py dart_image_simulator/dart_sim/io.py dart_image_simulator/dart_sim/services.py dart_image_simulator/dart_sim/cli.py dart_image_simulator/dart_sim/__init__.py dart_image_simulator/tests/test_experiments.py dart_image_simulator/tests/test_experiment_cli.py
```

Expected: diffs match this plan and do not include frontend or unrelated science-module changes.

- [ ] **Step 3: Final commit if uncommitted changes remain**

```powershell
git add dart_image_simulator/dart_sim/experiments.py dart_image_simulator/dart_sim/simulator.py dart_image_simulator/dart_sim/io.py dart_image_simulator/dart_sim/services.py dart_image_simulator/dart_sim/cli.py dart_image_simulator/dart_sim/__init__.py dart_image_simulator/configs/experiments/moving_multi_target_sweep.yaml dart_image_simulator/configs/experiments/range_magnitude_camera_sweep.yaml dart_image_simulator/tests/test_experiments.py dart_image_simulator/tests/test_experiment_cli.py
git commit -m "feat: complete backend sequence experiments"
```

## Handoff Notes

- Use TDD strictly: do not write production code before the corresponding RED test fails for the expected reason.
- Keep output paths inside `dart_image_simulator/output/experiments/` for smoke products.
- Do not touch frontend files, ADSUNet modules, or SPICE download behavior.
- If current workspace changes conflict with these files, inspect and preserve user/Claude changes rather than reverting them.
