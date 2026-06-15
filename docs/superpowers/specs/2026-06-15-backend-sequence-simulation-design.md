# Backend Sequence Simulation Design

Date: 2026-06-15

Status: Approved design direction; ready for implementation planning after spec
review.

## 1. Goal

Add a backend-only experiment layer to `dart_image_simulator/` that turns the
existing `dart_sim` simulator into a repeatable sequence simulation and
parameter-sweep engine.

The deliverable must answer these research questions with files, not frontend
state:

- Can the simulator generate physically consistent image sequences?
- Can it render moving targets and multiple targets in the same sequence?
- Can it quantify how target SNR changes with apparent magnitude, range, and
  camera parameters?
- Can each simulated frame carry auditable truth and diagnostics for small
  target detection, tracking, and centroiding experiments?

The work is limited to backend algorithms, public Python/CLI interfaces,
configuration examples, scientific products, and tests. It does not add or
modify frontend display behavior.

## 2. Current Source of Truth

The implementation must reuse the existing core instead of reimplementing it:

- `dart_sim.simulator.Simulator` renders frames and target truth.
- `dart_sim.timeline.build_timeline` builds frame epochs and exposure
  integration samples.
- `dart_sim.snr` computes electron-domain SNR, limiting magnitude, and
  magnitude/exposure grids.
- `dart_sim.extended` switches close-range bodies from point sources to
  resolved disks.
- `dart_sim.io.write_run` writes FITS products, image previews, target truth,
  star truth, sequence indices, and cubes.
- `dart_sim.services.simulate`, `validate_config`, `analyze_snr`, and
  `write_products` are the current service facade used by Python, CLI, and
  Streamlit entry points.

The following existing tests define non-negotiable behavior for this work:

- `tests/test_target_motion.py`
- `tests/test_mixed_targets.py`
- `tests/test_target_snr_gating.py`
- `tests/test_extended_body.py`
- `tests/test_timeline.py`
- `tests/test_snr.py`
- `tests/test_io.py`

The design was probed with:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet python -m pytest tests/test_target_motion.py tests/test_mixed_targets.py tests/test_target_snr_gating.py tests/test_extended_body.py -q --basetemp ..\tmp_pytest_sim_backend_probe_20260615
```

The probe result was `22 passed`.

## 3. Non-Goals

- No frontend, GUI, Streamlit, webplatform, CSS, or browser display work.
- No change to ADSUNet training or evaluation code.
- No silent SPICE fallback when kernels are missing or incomplete.
- No automatic online download of SPICE kernels or catalogs.
- No new physics engine replacing the existing PSF, detector, timeline, SNR, or
  extended-body code.
- No broad workflow platform. The scope is one backend experiment runner for
  sequence simulation and parameter sweeps.

## 4. Product Charter

| Field | Decision |
| --- | --- |
| Goal | Backend sequence simulation for small-target research experiments. |
| Design direction | Technical, research-grade, reproducible, backend-only. |
| Constraint boundary | Do not touch frontend display; avoid silent geometry fallbacks; reuse existing simulator core. |
| User | Researcher building small target detection, tracking, centroiding, and observability datasets. |
| Deliverable | New backend experiment module, config examples, CLI/API hooks, output tables, tests, and docs. |
| Success checks | Generates multi-frame products, moving-target truth, multi-target truth, SNR diagnostics, and sweep summaries from deterministic test configs. |
| Hard constraints | Preserve existing public simulator behavior; do not modify protected ADSUNet modules; no hidden SPICE substitution. |
| Autonomy boundary | Implementation may choose internal data structures and file layout inside `dart_image_simulator/`. |
| Escalation triggers | External downloads, destructive file operations, frontend scope expansion, or conflicting geometry assumptions. |

## 5. Architecture

Add one new backend module:

```text
dart_image_simulator/dart_sim/
|-- experiments.py        # new experiment and sweep orchestration
|-- services.py           # add run_experiment facade
|-- cli.py                # add experiment run command
```

Add tests and examples:

```text
dart_image_simulator/tests/
|-- test_experiments.py
`-- test_experiment_cli.py

dart_image_simulator/configs/experiments/
|-- moving_multi_target_sweep.yaml
`-- range_magnitude_camera_sweep.yaml
```

The experiment layer is an orchestrator. It creates normalized
`SimulationConfig` cases, runs `Simulator`, writes products with `write_run`,
then writes experiment-level summary tables. It must not duplicate low-level
rendering, photometry, detector, or SNR formulas.

## 6. Data Model

### 6.1 ExperimentSpec

`ExperimentSpec` is a validated immutable dataclass loaded from a mapping or
YAML file. It contains:

- `name`: stable experiment name used in provenance.
- `base_config`: existing direct/physical/template/preset/spice simulator
  config mapping.
- `sweep`: ordered sweep axes.
- `case_error_policy`: `fail_run` or `continue`.

The spec loader must resolve relative paths with the same path discipline as
existing `prepare_config`: paths are relative to the declaring config file or
to an explicit `base_dir`, not to incidental process cwd.

### 6.2 SweepAxis

Each sweep axis has:

- `name`: human-readable axis name, such as `target_mag`,
  `distance_km`, or `read_noise_e`.
- `path`: dotted config path to mutate.
- `values`: concrete values to apply.
- `target`: optional target selector when the path is target-local.

Supported initial paths:

- `exposure_ms` and `exposure.seconds`
- `camera.width`, `camera.height`, `camera.pixel_pitch_um`,
  `camera.principal_x`, `camera.principal_y`
- `optics.focal_length_m`, `optics.aperture_m`, `optics.throughput`,
  `optics.quantum_efficiency`, `optics.zero_mag_photon_flux_m2_s`
- `detector.gain_e_per_dn`, `detector.read_noise_e`,
  `detector.dark_current_e_per_s`, `detector.bias_dn`,
  `detector.row_fpn_dn`, `detector.column_fpn_dn`,
  `detector.prnu_fraction`, `detector.saturation_dn`
- `psf.model`, `psf.sigma_px`, `psf.sigma_x_px`, `psf.sigma_y_px`,
  `psf.alpha_px`, `psf.beta`, `psf.angle_deg`
- `observability.detection_threshold_snr`,
  `observability.aperture_pixels`, `observability.encircled_energy`,
  `observability.sky_e_per_px_s`
- target-local `apparent_magnitude`, `signal_electrons`,
  `signal_electrons_per_s`, `distance_km`, `range_rate_km_s`,
  `velocity_x_px_s`, `velocity_y_px_s`, `acceleration_x_px_s2`,
  `acceleration_y_px_s2`, `ra_rate_deg_s`, and `dec_rate_deg_s`

Invalid paths fail validation before any case is executed.

### 6.3 CaseSpec

The runner expands sweep axes as a Cartesian product by default. Each expanded
case has:

- zero-based `case_index`;
- stable `case_id`, derived from `case_index` and normalized axis values;
- full normalized config;
- axis-value metadata;
- case output directory.

The initial implementation supports Cartesian sweeps only. Correlated or paired
sweeps can be added later as a separate extension if a concrete experiment
needs them.

## 7. Rendering Semantics

The experiment layer preserves the current rendering model.

Frame sequence generation:

1. `build_timeline` creates frame starts, midpoints, ends, sample times, and
   integration weights.
2. `Simulator._sample_position` evaluates each target at every integration
   sample.
3. Manual pixel targets use
   `x(t)=x0+velocity_x_px_s*t+0.5*acceleration_x_px_s2*t^2` and the equivalent
   y equation from the configured reference epoch.
4. `pixel_trajectory` targets use explicit per-frame floating-point positions.
5. `radec` targets use RA/Dec and optional angular rates projected through the
   camera model.
6. SPICE targets use the provider state and camera-frame transform when kernel
   preflight succeeds.

Multi-target rendering:

- Every target is evaluated independently.
- Target-specific PSF overrides remain supported.
- Truth rows include nearest-neighbor separation, blend flags, PSF model,
  rendered state, and rejection reason.
- Blending is a diagnostic; it does not merge truth rows.

SNR and observability:

- Source signal is converted to electrons from explicit electrons, electron
  rate, apparent magnitude, or reflected-body photometry.
- `snr_budget` computes the current aperture SNR with detector and
  observability options.
- A target below the detection threshold is recorded in truth but not rendered.
- Saturated targets remain detectable and carry saturation diagnostics.

Distance behavior:

- If `radius_km` and `distance_km` are known, angular radius is computed from
  target radius, range, focal length, and pixel pitch.
- When angular radius reaches the resolved threshold, the target is rendered as
  an extended body instead of a point source.
- If `range_rate_km_s` is configured, effective distance changes by frame time
  and flux scales with inverse-square range.
- The sweep layer may vary `distance_km` and `range_rate_km_s`, but the
  underlying brightness and resolved-body switch remain in `Simulator`.
- Add a small truth extension: `TargetTruth` should include optional
  `distance_km` for the frame-midpoint range used during rendering. This value
  is already computed inside `Simulator._run_frame`; the experiment layer needs
  it to summarize SNR versus range without re-running geometry.

Motion blur:

- Preferred sequence blur is sampled exposure integration with
  `timeline.integration_samples > 1`.
- The `motion` PSF remains supported for explicit kernel blur.
- A case combining sampled integration and `motion` PSF must keep the existing
  double-count guard.

## 8. Public API

Add to `dart_sim.experiments`:

```python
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
```

Public functions:

```python
def load_experiment(source: ConfigInput, *, base_dir: str | Path | None = None) -> ExperimentSpec:
    ...

def expand_cases(spec: ExperimentSpec) -> tuple[dict[str, Any], ...]:
    ...

def run_experiment(
    source: ConfigInput | ExperimentSpec,
    output_dir: str | Path,
    *,
    base_dir: str | Path | None = None,
    input_mode: str | None = None,
) -> ExperimentResult:
    ...
```

Add to `dart_sim.services`:

```python
def run_experiment_service(
    source: ConfigInput,
    output_dir: str | Path,
    *,
    base_dir: str | Path | None = None,
    input_mode: str | None = None,
) -> ServiceResult:
    ...
```

The package `__init__.py` should export only stable public names after tests
cover them. Internal mutation helpers stay private.

## 9. CLI

Add a backend CLI command:

```powershell
dart-sim experiment run --config configs/experiments/moving_multi_target_sweep.yaml --output-dir output/experiments/moving_multi_target_sweep
```

Expected command behavior:

- validates the experiment spec;
- expands cases deterministically;
- runs each case through the existing simulator;
- writes per-case products under `cases/case_0000_<id>/`;
- writes experiment summaries at the experiment root;
- prints a JSON payload with operation, case count, output paths, and failed
  cases.

The CLI must not render or launch any frontend. Plot creation is not part of
this command.

## 10. Output Contract

For every successful case:

```text
case_dir/
|-- normalized_config.json
|-- run_provenance.json
|-- summary.json
|-- sequence_index.csv
|-- fits/
|   |-- scene_float_cube.fits
|   |-- detector_float_cube.fits
|   |-- raw_dn_cube.fits
|   |-- scene_float/frame_0000_scene_float.fits
|   |-- detector_float/frame_0000_detector_float.fits
|   `-- raw_dn/frame_0000_raw_dn.fits
|-- truth/
|   |-- targets.csv
|   |-- targets.fits
|   |-- stars.csv
|   `-- stars.fits
`-- images/
```

At the experiment root:

```text
experiment_dir/
|-- experiment_manifest.json
|-- case_summary.csv
|-- snr_diagnostics.csv
|-- failed_cases.csv
`-- cases/
```

`case_summary.csv` columns:

- `case_index`
- `case_id`
- each sweep axis name
- `status`
- `frame_count`
- `target_rows`
- `star_rows`
- `rendered_target_rows`
- `detectable_target_rows`
- `mean_target_snr`
- `min_target_snr`
- `max_target_snr`
- `min_distance_km`
- `max_angular_radius_px`
- `resolved_target_rows`
- `output_dir`
- `error`

`snr_diagnostics.csv` columns:

- `case_index`
- `case_id`
- `frame`
- `target_name`
- `kind`
- `x`
- `y`
- `total_electrons`
- `expected_electrons`
- `snr`
- `snr_valid`
- `detectable`
- `rendered`
- `saturated`
- `resolved`
- `angular_radius_px`
- `rejection_reason`
- sweep axis columns

`experiment_manifest.json` contains:

- experiment name;
- normalized spec;
- package version;
- run timestamp in UTC;
- config hashes per case;
- output product roles;
- case error policy;
- command-compatible provenance fields.

## 11. Error Handling

Validation errors:

- invalid sweep path;
- empty axis values;
- duplicate axis names;
- unsupported sweep mode;
- target-local axis without a matching target;
- target-local axis matching more than one target name;
- invalid base config rejected by `prepare_config`.

Runtime case errors:

- With `case_error_policy: fail_run`, the first failed case aborts the whole
  experiment and returns a non-zero CLI exit.
- With `case_error_policy: continue`, failed cases are recorded in
  `failed_cases.csv`, omitted from successful-product summaries, and included
  in the manifest with status `failed`.
- SPICE preflight failures are explicit case failures. The runner must not
  replace SPICE geometry with fixed-pixel geometry.

File errors:

- Existing output directories are rejected. The first implementation does not
  include overwrite support, because the experiment products are scientific
  evidence and accidental replacement is more costly than requiring a new
  output path.

## 12. Example Experiment Config

```yaml
name: moving_multi_target_range_mag_sweep
base_config:
  input_mode: direct
  dimensions: [128, 128]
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
      x: 40.0
      y: 64.0
      velocity_x_px_s: 1.5
      velocity_y_px_s: -0.2
      reference_epoch_utc: "2022-09-26T23:14:00Z"
      apparent_magnitude: 8.0
      radius_km: 0.08
      distance_km: 100000.0
      range_rate_km_s: -0.2
    - name: companion
      model: fixed_pixel
      x: 76.0
      y: 56.0
      velocity_x_px_s: -0.4
      signal_electrons_per_s: 6000.0
case_error_policy: fail_run
sweep:
  - name: primary_mag
    target: primary
    path: apparent_magnitude
    values: [6.0, 8.0, 10.0, 12.0]
  - name: primary_distance_km
    target: primary
    path: distance_km
    values: [200000.0, 100000.0, 50000.0]
  - name: read_noise_e
    path: detector.read_noise_e
    values: [5.0, 12.0, 20.0]
```

## 13. Testing Plan

Unit tests:

- load experiment YAML and mapping sources;
- reject invalid sweep paths and duplicate axis names;
- expand Cartesian sweeps deterministically;
- apply global and target-local mutations without mutating the base mapping;
- preserve existing `prepare_config` validation errors;
- summarize SNR diagnostics from truth rows;
- record failed cases when `case_error_policy` is `continue`.

Integration tests:

- run a small moving-target sequence sweep with two cases and verify output
  directories, FITS cubes, `targets.csv`, `case_summary.csv`, and
  `snr_diagnostics.csv`;
- verify target x positions drift across frames in experiment outputs;
- verify a faint target is present in diagnostics but not rendered;
- verify distance sweep changes angular radius and can trigger resolved-body
  rows;
- verify CLI `experiment run` returns JSON and writes the same products as the
  Python API.

Regression tests:

- keep the existing motion, mixed target, SNR gating, extended body, timeline,
  and IO tests passing.

Recommended focused verification command:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet python -m pytest tests/test_experiments.py tests/test_experiment_cli.py tests/test_target_motion.py tests/test_mixed_targets.py tests/test_target_snr_gating.py tests/test_extended_body.py -q
```

Full simulator verification remains:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet python -m pytest tests -q
```

## 14. Implementation Order

1. Add experiment dataclasses, loader, and sweep expansion in
   `dart_sim/experiments.py`.
2. Add safe config mutation helpers for global and target-local paths.
3. Extend target truth with optional midpoint `distance_km`.
4. Add case runner that calls `prepare_config`, `Simulator.run`, and
   `write_run`.
5. Add summary table generation from frame truth rows.
6. Add service facade in `services.py`.
7. Add `dart-sim experiment run` CLI entry point.
8. Add sample experiment configs.
9. Add tests and run focused verification.

This order keeps every step independently testable and avoids touching
frontend code.
