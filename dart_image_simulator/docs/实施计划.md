# DART Simulator Observability And RAW Pipelines Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend the standalone DART/DRACO simulator with source-aware paths, Chinese SPICE diagnostics, SNR-driven Tycho-2 star visibility, manual/SPICE mixed multi-target sequences, layered scientific products, capability-gated real RAW restoration, unified CLI/GUI access, and a roughly 12-page Chinese manual that incorporates the approved design specification.

**Architecture:** Preserve `SimulationConfig`, `prepare_config`, `Simulator`, and `write_run` as compatibility entry points while splitting new responsibilities into focused modules. Configuration sources are normalized before scientific processing; the forward simulator and real-RAW restorer share task/instrument models, diagnostics, I/O, and visualization but remain separate pipelines. All scientific behavior is implemented once in Python services and consumed by CLI and Streamlit.

**Tech Stack:** Python 3.10-3.13, NumPy, SciPy, Astropy, SpiceyPy, PyYAML, Pillow, Matplotlib, Pandas, Streamlit, pytest, Ruff, mypy, psutil, python-docx, ReportLab, pypdf, Playwright/Edge.

**Approved specification:** `docs/superpowers/specs/2026-06-11-dart-simulator-observability-raw-pipelines-design.md`

**Execution environment:**

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet python ...
```

**Protected files:** Do not modify these files. Verify their SHA-256 after every chunk.

```text
adsunet/dart_raw_simulator.py
  D6CD2EA41D7A586116F0B0F4801114A61BB1F1C17F90CD305542B0D9590344C1
adsunet/tycho2_catalog.py
  7AEB0FA9EB9158DFEFDCEE041AC5533B17C1432725F39FFF2BB01721B2BF7DE4
adsunet/build_sim_candidate_dataset.py
  21062219497AFB162306FE212F179F5B05828A986A6F6DF4977C879091AF0256
```

---

## File Structure

Create or extend these focused units:

```text
dart_image_simulator/
|-- configs/
|   |-- missions/dart.yaml
|   |-- instruments/draco.yaml
|   |-- scenes/dart_manual_multi_target.yaml
|   |-- scenes/dart_spice_sequence.yaml
|   |-- scenes/dart_mixed_sequence.yaml
|   `-- catalogs/dart_tycho2_subset.yaml
|-- dart_sim/
|   |-- errors.py              # stable error codes and Chinese diagnostics
|   |-- paths.py               # ConfigSource and source-aware path normalization
|   |-- capabilities.py        # task/instrument capability configuration
|   |-- timeline.py            # frame epochs, cadence, exposure integration samples
|   |-- snr.py                 # electron-domain expected SNR and limiting magnitude
|   |-- tycho2.py              # Tycho-2 parse/cache/subset/proper-motion support
|   |-- products.py            # scene_float/detector_float/raw_dn product models
|   |-- raw_models.py          # RAW restoration configuration/result models
|   |-- raw_pipeline.py        # DART calibration, stripe removal, star-preserving denoise
|   |-- services.py            # validate/catalog/SNR/simulate/raw service facade
|   `-- existing modules       # config, models, scene, simulator, detector, I/O, CLI...
|-- examples/
|   |-- simulate_manual_sequence.py
|   |-- simulate_mixed_sequence.py
|   |-- build_tycho2_catalog.py
|   |-- plot_snr_observability.py
|   `-- process_dart_raw.py
|-- tests/
|   `-- matching focused test modules
|-- tools/
|   |-- build_manual.py
|   `-- spice_preflight.py
`-- docs/USER_MANUAL_zh.md
```

Do not move existing public modules unless a compatibility import remains.

## Required Execution Order

The physical task numbering preserves related review context, but execution must follow
the approved specification dependency order:

```text
Tasks 1-4
  -> Tasks 7-9 (photometry, SNR, Tycho-2)
  -> Tasks 5-6 (timeline and mixed target geometry)
  -> Tasks 10-25
```

Do not execute Tasks 5-6 before Tasks 7-9. Task 4 provides only file-level SPICE
preflight; the time/object/frame-chain coverage work is completed in Task 6 after the
shared SNR/photometry model exists.

## TDD Protocol For Every Code Task

Every task that changes Python behavior follows this exact cycle even when a later task
lists the commands compactly:

1. add the named failing tests;
2. run the exact focused pytest file/node and confirm failure is caused by the missing
   behavior, not syntax or fixture errors;
3. implement only the behavior required by those tests;
4. rerun the focused tests and require PASS;
5. run all tests in the touched subsystem;
6. commit only the named files.

When a task names a test file but not a narrower node, the RED and GREEN command is:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -m pytest <named-test-file> -q
```

Expected RED: at least one assertion fails for the capability being added.  
Expected GREEN: all tests in the named file pass.

---

## Chunk 1: Configuration Sources, Task Capabilities, And Chinese Diagnostics

### Task 1: Capture the existing baseline and protected hashes

**Files:**
- Modify: `docs/superpowers/plans/2026-06-11-dart-simulator-observability-raw-pipelines.md`
- Test: existing `dart_image_simulator/tests/`

- [ ] **Step 1: Record the current test node list**

Run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -m pytest dart_image_simulator/tests --collect-only -q
```

Expected: all current tests collect without import errors. Save the node list under
`output/dart_image_simulator_validation/baseline_test_nodes.txt`.

- [ ] **Step 2: Run the current package suite**

Run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -m pytest dart_image_simulator/tests -q
```

Expected: the existing suite passes before changes.

- [ ] **Step 3: Verify protected hashes**

Run:

```powershell
Get-FileHash `
  adsunet\dart_raw_simulator.py,`
  adsunet\tycho2_catalog.py,`
  adsunet\build_sim_candidate_dataset.py `
  -Algorithm SHA256
```

Expected: hashes match the plan header.

### Task 2: Add source-aware configuration paths

**Files:**
- Create: `dart_image_simulator/dart_sim/paths.py`
- Modify: `dart_image_simulator/dart_sim/config.py`
- Modify: `dart_image_simulator/dart_sim/scene.py`
- Modify: `dart_image_simulator/dart_sim/__init__.py`
- Test: `dart_image_simulator/tests/test_paths.py`
- Modify test: `dart_image_simulator/tests/test_scene.py`

- [ ] **Step 1: Write failing tests for path provenance**

Add tests equivalent to:

```python
def test_mapping_relative_path_requires_base_dir(tmp_path):
    with pytest.raises(ConfigError, match="CFG-E002"):
        prepare_config({
            "input_mode": "spice",
            "spice": {"meta_kernel": "kernels/dart.tm"},
            "targets": [{"name": "DID", "model": "spice", "target": "920065803"}],
        })

def test_mapping_path_uses_explicit_base_dir(tmp_path):
    source = ConfigSource(data={"catalog": {"mode": "csv_pixel", "path": "stars.csv"}},
                          base_dir=tmp_path, source_name="GUI")
    assert resolve_config_path("stars.csv", source) == tmp_path / "stars.csv"

def test_yaml_path_is_independent_of_current_working_directory(tmp_path, monkeypatch):
    config_path = write_relative_catalog_config(tmp_path)
    monkeypatch.chdir(tmp_path.parent)
    assert prepare_config(config_path).targets[0].name == "TYC-1"

def test_each_config_layer_resolves_paths_before_merge(tmp_path):
    mission, instrument, scene, catalog = write_four_directory_config_fixture(tmp_path)
    merged = load_layered_config(scene)
    assert merged.mission.meta_kernel == (mission.parent / "../kernels/dart.tm").resolve()
    assert merged.instrument.measured_psf == (instrument.parent / "psf.npy").resolve()
    assert merged.catalog.path == (catalog.parent / "stars.csv").resolve()

def test_project_root_and_config_hash_are_cwd_independent(tmp_path, monkeypatch):
    scene = write_project_root_fixture(tmp_path)
    first = normalized_config_hash(scene)
    monkeypatch.chdir(tmp_path / "unrelated")
    second = normalized_config_hash(scene)
    assert first == second
```

- [ ] **Step 2: Run the new tests and confirm the current `Path.cwd()` behavior fails**

Run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -m pytest dart_image_simulator/tests/test_paths.py `
  dart_image_simulator/tests/test_scene.py -q
```

Expected: failures show mappings are currently bound to the process working directory.

- [ ] **Step 3: Implement `ConfigSource` and path normalization**

Use a frozen dataclass:

```python
@dataclass(frozen=True)
class ConfigSource:
    data: Mapping[str, Any]
    base_dir: Path
    source_name: str
```

Implement:

```python
def read_config_source(source, *, base_dir=None) -> ConfigSource
def resolve_config_path(value, source, *, field_name) -> Path
def expand_project_root(data, source) -> dict[str, Any]
```

Rules:

- YAML paths use the YAML parent directory.
- Mappings containing relative path fields require `base_dir`.
- `SimulationConfig` is already normalized.
- `${PROJECT_ROOT}` expands only from an explicit `project_root`.
- Do not search parent directories and do not use `Path.cwd()` as a fallback.

- [ ] **Step 4: Update `prepare_config` without breaking path callers**

New signature:

```python
def prepare_config(source, *, input_mode=None, base_dir=None) -> SimulationConfig:
```

Keep YAML and `SimulationConfig` callers compatible. Update GUI state later to pass
`base_dir=PACKAGE_ROOT`.

- [ ] **Step 5: Run focused and existing configuration tests**

Expected: new path tests pass and existing direct/template tests remain green.

- [ ] **Step 6: Commit**

```powershell
git add dart_image_simulator/dart_sim/paths.py `
  dart_image_simulator/dart_sim/config.py `
  dart_image_simulator/dart_sim/scene.py `
  dart_image_simulator/dart_sim/__init__.py `
  dart_image_simulator/tests/test_paths.py `
  dart_image_simulator/tests/test_scene.py
git commit -m "fix: make simulator paths source aware"
```

### Task 3: Add stable errors, task capabilities, and configuration hierarchy

**Files:**
- Create: `dart_image_simulator/dart_sim/errors.py`
- Create: `dart_image_simulator/dart_sim/capabilities.py`
- Create: `dart_image_simulator/configs/missions/dart.yaml`
- Create: `dart_image_simulator/configs/instruments/draco.yaml`
- Create: `dart_image_simulator/configs/scenes/dart_manual_multi_target.yaml`
- Modify: `dart_image_simulator/dart_sim/config.py`
- Modify: `dart_image_simulator/dart_sim/models.py`
- Test: `dart_image_simulator/tests/test_capabilities.py`
- Test: `dart_image_simulator/tests/test_diagnostics.py`

- [ ] **Step 1: Write failing tests**

Cover:

- mission < instrument < scene < explicit override precedence;
- mission, instrument, scene, and catalog paths resolve against their own source files
  before merge;
- explicit `project_root` resolves against the file that declares it;
- normalized configuration hashes are identical from two working directories;
- `real_raw` capability defaults false for unknown missions;
- DART enables simulation, SPICE, and real RAW;
- error serialization contains code, Chinese message, source value, base directory,
  final path, and suggestion.

- [ ] **Step 2: Implement typed diagnostics**

```python
class DartSimError(Exception):
    code: str
    message_zh: str
    context: Mapping[str, Any]
    suggestion_zh: str | None
```

Add subclasses or factories for `CFG-*`, `SPICE-*`, `CAT-*`, `PHOT-*`,
`PSF-*`, `RAW-*`, and `IO-*`.

- [ ] **Step 3: Implement task and instrument loaders**

Return normalized immutable task capability data. Keep mission-specific SPICE paths
in `missions/dart.yaml` and physical detector defaults in `instruments/draco.yaml`.

- [ ] **Step 4: Test the exact reported failure**

Use a mapping based on the GUI DART preset and assert the final path is:

```text
D:\Project\SmallTargetDetect\output\spice_kernels\dart_v04.tm
```

The test must not require the referenced kernels to exist.

- [ ] **Step 5: Run RED then GREEN**

Run before and after implementation:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -m pytest dart_image_simulator/tests/test_paths.py `
  dart_image_simulator/tests/test_capabilities.py `
  dart_image_simulator/tests/test_diagnostics.py -q
```

Expected RED: missing layered-source/path diagnostics.  
Expected GREEN: all tests pass and both-CWD hashes match.

- [ ] **Step 6: Commit**

```powershell
git add dart_image_simulator/dart_sim/errors.py `
  dart_image_simulator/dart_sim/capabilities.py `
  dart_image_simulator/dart_sim/config.py `
  dart_image_simulator/dart_sim/models.py `
  dart_image_simulator/configs/missions `
  dart_image_simulator/configs/instruments `
  dart_image_simulator/configs/scenes/dart_manual_multi_target.yaml `
  dart_image_simulator/tests/test_capabilities.py `
  dart_image_simulator/tests/test_diagnostics.py
git commit -m "feat: add task capabilities and Chinese diagnostics"
```

### Chunk 1 verification

- [ ] Run path/config/diagnostic tests and the full current suite.
- [ ] Run protected-file hash verification.
- [ ] Confirm `git diff --check`.

---

## Chunk 2: SPICE Preflight, Timeline, And Mixed Multi-Target Geometry

### Task 4: Make meta-kernel parsing independent of working directory

**Files:**
- Modify: `dart_image_simulator/dart_sim/spice_backend.py`
- Modify: `dart_image_simulator/tools/spice_preflight.py`
- Test: `dart_image_simulator/tests/test_spice_backend.py`
- Create: `dart_image_simulator/tests/test_spice_preflight_cli.py`

- [ ] **Step 1: Add failing fixtures for multiple `PATH_SYMBOLS` and `PATH_VALUES`**

Test multi-line arrays, Windows separators, missing symbols, missing meta-kernel,
and kernels referenced outside the meta-kernel directory.

- [ ] **Step 2: Add a failing test for absolute temporary meta-kernel generation**

Expected generated file:

- contains absolute `KERNELS_TO_LOAD`;
- preserves input ordering;
- is written under a temporary directory;
- never modifies the original meta-kernel.

- [ ] **Step 3: Implement a structured `KernelPreflight` report**

Add:

```python
resolved
missing
parse_errors
kernel_types
sha256
temporary_meta_kernel
object_coverage
frame_chain_coverage
time_conversion_status
photometry_geometry_coverage
diagnostics
```

Do not use `chdir`.

- [ ] **Step 4: Translate CLI output**

`tools/spice_preflight.py` must print a Chinese human report by default and JSON with
`--json`. Exit codes:

- 0 complete;
- 1 invalid kernel/frame/coverage;
- 2 missing external files.

File preflight diagnostics use distinct stable codes:

- `SPICE-E001`: meta-kernel missing;
- `SPICE-E002`: referenced kernel missing;
- `SPICE-E003`: meta-kernel parse/symbol error.

- [ ] **Step 5: Regression-test the local DART meta-kernel**

Run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python dart_image_simulator/tools/spice_preflight.py `
  --meta-kernel output/spice_kernels/dart_v04.tm
```

Expected: no bare `FileNotFoundError`; report the meta-kernel as found and list every
missing referenced kernel with final absolute paths.

- [ ] **Step 6: Commit**

```powershell
git add dart_image_simulator/dart_sim/spice_backend.py `
  dart_image_simulator/tools/spice_preflight.py `
  dart_image_simulator/tests/test_spice_backend.py `
  dart_image_simulator/tests/test_spice_preflight_cli.py
git commit -m "fix: make SPICE preflight deterministic and actionable"
```

### Task 5: Implement the unified observation timeline

**Execution gate:** Do not begin this task until Tasks 7-9 pass.

**Files:**
- Create: `dart_image_simulator/dart_sim/timeline.py`
- Modify: `dart_image_simulator/dart_sim/models.py`
- Modify: `dart_image_simulator/dart_sim/config.py`
- Test: `dart_image_simulator/tests/test_timeline.py`

- [ ] **Step 1: Write failing tests for timing equations**

Cover:

```python
start_i = start_0 + i * cadence_s
end_i = start_i + exposure_i
duration_s = max(end_i) - start_0
```

Also test:

- scalar exposure with frame count;
- per-frame exposure sequence;
- exposure sweep repeats the same epoch;
- overlap rejected unless explicitly enabled;
- midpoint samples and trapezoidal weights sum to one;
- inconsistent duration/frame count fails within one microsecond tolerance.
- duration-only mode emits only frames whose complete exposure ends inside duration;
- default integration uses rectangular midpoint samples;
- trapezoidal integration includes endpoints;
- `on_frame_error` accepts only `continue` or `fail_run`.

- [ ] **Step 2: Implement immutable timeline models**

```python
FrameTiming(index, start_utc, midpoint_utc, end_utc, exposure_s, sample_times, weights)
ObservationTimeline(frames, mode, duration_s)
```

Keep `ExposureConfig` compatibility and add a separate timeline configuration rather
than overloading exposure semantics.

- [ ] **Step 3: Add YAML examples**

Create DART manual, SPICE, and mixed sequence scene configurations with explicit
`start_epoch_utc`, `cadence_s`, `duration_s` or `frame_count`, and integration samples.

- [ ] **Step 4: Commit**

```powershell
git add dart_image_simulator/dart_sim/timeline.py `
  dart_image_simulator/dart_sim/models.py `
  dart_image_simulator/dart_sim/config.py `
  dart_image_simulator/configs/scenes `
  dart_image_simulator/tests/test_timeline.py
git commit -m "feat: add reproducible observation timelines"
```

### Task 6: Resolve manual, SPICE, and mixed targets per frame

**Execution gate:** Do not begin this task until Tasks 7-9 pass.

**Files:**
- Modify: `dart_image_simulator/dart_sim/models.py`
- Modify: `dart_image_simulator/dart_sim/scene.py`
- Modify: `dart_image_simulator/dart_sim/spice_backend.py`
- Modify: `dart_image_simulator/dart_sim/spice_geometry.py`
- Modify: `dart_image_simulator/dart_sim/simulator.py`
- Modify: `dart_image_simulator/tools/spice_preflight.py`
- Test: `dart_image_simulator/tests/test_mixed_targets.py`
- Modify test: `dart_image_simulator/tests/test_spice_backend.py`
- Modify test: `dart_image_simulator/tests/test_spice_geometry.py`

- [ ] **Step 1: Write failing provider-injected tests**

Test one frame containing:

- two SPICE targets;
- one manual pixel target with velocity and acceleration;
- one manual RA/Dec target;
- independent per-target PSF;
- `skip_target`, `mark_invalid`, `fail_frame`, and `fail_run`.
- batch `on_frame_error=continue` and `on_frame_error=fail_run`.

- [ ] **Step 2: Add scene-level geometry configuration**

Store observer, inertial frame, camera frame, attitude source, aberration, detector
axis convention, and projection model at scene level.

- [ ] **Step 3: Add manual motion fields**

Support reference epoch, pixel velocity/acceleration, RA/Dec, and angular rates. Resolve
all targets into a per-frame `ResolvedTarget` without mutating the original target config.

- [ ] **Step 4: Integrate SPICE at every exposure sample**

Use injected providers for unit tests. Real SpiceyPy integration must:

- query every target at every integration sample;
- query Sun geometry when reflected photometry needs it;
- validate camera frame transforms;
- preserve target-specific errors and visibility state.

Preflight uses the same injected facade calls as the formal run and tests:

- observer and every target SPK state at every frame/sample;
- Sun state for reflected photometry;
- SCLK/LSK conversion;
- IK availability;
- CK object and complete FK frame chain;
- actual `LT`/`LT+S` corrected state calls, not endpoint-only estimates.

Assert distinct diagnostics:

- `SPICE-E004`: missing object;
- `SPICE-E005`: time coverage gap;
- `SPICE-E006`: missing or invalid frame chain;
- `SPICE-E007`: time conversion failure;
- `SPICE-E008`: missing Sun/photometry geometry.

- [ ] **Step 5: Add marked integration coverage checks**

Use `@pytest.mark.spice_integration`. Skip only when preflight returns missing external
data. Fail when data exists but coverage, frame chain, or object IDs are invalid.

RED/GREEN command:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -m pytest dart_image_simulator/tests/test_mixed_targets.py `
  dart_image_simulator/tests/test_spice_geometry.py `
  dart_image_simulator/tests/test_spice_backend.py -q
```

Expected RED: injected coverage/frame-chain cases lack stable diagnostics.  
Expected GREEN: all fake-provider cases pass without external kernels.

- [ ] **Step 6: Commit**

```powershell
git add dart_image_simulator/dart_sim/models.py `
  dart_image_simulator/dart_sim/scene.py `
  dart_image_simulator/dart_sim/spice_backend.py `
  dart_image_simulator/dart_sim/spice_geometry.py `
  dart_image_simulator/dart_sim/simulator.py `
  dart_image_simulator/tools/spice_preflight.py `
  dart_image_simulator/tests/test_mixed_targets.py `
  dart_image_simulator/tests/test_spice_backend.py `
  dart_image_simulator/tests/test_spice_geometry.py
git commit -m "feat: support mixed manual and SPICE target sequences"
```

### Chunk 2 verification

- [ ] Run timeline, SPICE, and mixed-target tests.
- [ ] Run the local DART preflight and save its report.
- [ ] Verify protected hashes and `git diff --check`.

---

## Chunk 3: SNR-Driven Tycho-2 Catalogs And Observability Products

### Task 7: Implement one electron-domain SNR model

**Files:**
- Create: `dart_image_simulator/dart_sim/snr.py`
- Modify: `dart_image_simulator/dart_sim/photometry.py`
- Modify: `dart_image_simulator/dart_sim/models.py`
- Test: `dart_image_simulator/tests/test_snr.py`
- Modify test: `dart_image_simulator/tests/test_photometry.py`

- [ ] **Step 1: Write formula benchmark tests**

Test:

- magnitude-to-electron conversion against hand-computed values;
- linear signal scaling with exposure;
- source-shot-noise regime gives `sqrt(2)` SNR scaling when exposure doubles;
- aperture encircled energy;
- per-pixel sky/dark/read terms;
- `raw_dn` quantization variance
  `n_ap * (q_dn * gain_e_per_dn) ** 2 / 12`;
- saturated sources are detectable but have `snr_valid=False`.
- `scene_float`, `detector_float`, and `raw_dn` use distinct expected budgets;
- source-dependent residual PRNU scales with source electrons;
- correlated/deterministic FPN is not treated as independent white noise.

- [ ] **Step 2: Implement `SNRBudget`**

```python
@dataclass(frozen=True)
class SNRBudget:
    total_source_e: float
    aperture_source_e: float
    sky_e_per_px: float
    dark_e_per_px: float
    read_variance_e2_per_px: float
    quantization_variance_e2: float
    residual_fpn_variance_e2: float
    aperture_pixels: float
    snr: float | None
    snr_valid: bool
    detectable: bool
    saturated: bool
```

Default `detection_product="detector_float"` and default threshold 5.

- [ ] **Step 3: Add limiting-magnitude and grid functions**

Implement deterministic functions for:

- limiting magnitude at a threshold;
- magnitude/exposure SNR grid;
- visible-star count by exposure.

Add deterministic and probabilistic detection modes. Probabilistic mode receives an
explicit detection curve and RNG seed; the selected mode, curve parameters, and seed
are written into provenance.

- [ ] **Step 4: Run RED then GREEN**

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -m pytest dart_image_simulator/tests/test_snr.py `
  dart_image_simulator/tests/test_photometry.py -q
```

Expected RED: no shared three-product SNR budget exists.  
Expected GREEN: all analytical benchmarks pass.

- [ ] **Step 5: Commit**

```powershell
git add dart_image_simulator/dart_sim/snr.py `
  dart_image_simulator/dart_sim/photometry.py `
  dart_image_simulator/dart_sim/models.py `
  dart_image_simulator/tests/test_snr.py `
  dart_image_simulator/tests/test_photometry.py
git commit -m "feat: unify electron-domain observability calculations"
```

### Task 8: Build and validate Tycho-2 caches

**Files:**
- Create: `dart_image_simulator/dart_sim/tycho2.py`
- Modify: `dart_image_simulator/dart_sim/catalogs.py`
- Create: `dart_image_simulator/examples/build_tycho2_catalog.py`
- Create: `dart_image_simulator/configs/catalogs/dart_tycho2_subset.yaml`
- Test: `dart_image_simulator/tests/test_tycho2.py`
- Test: `dart_image_simulator/tests/test_catalog_cache.py`

- [ ] **Step 1: Write small fixed-width Tycho-2 fixtures**

Tests must cover:

- source ID, RA/Dec, proper motion, BT, VT;
- Johnson V approximation;
- J2000 proper-motion propagation;
- missing photometry;
- malformed rows;
- deterministic cache metadata.

- [ ] **Step 2: Implement parser and atomic cache**

Cache metadata includes:

- source release/version;
- source-file hashes;
- parser schema version;
- magnitude-conversion version;
- record count and creation time.

Write to a temporary file and atomically replace the final cache.

- [ ] **Step 3: Implement projected subset generation**

Given task epoch, boresight/attitude, camera FOV, and instrument config:

1. propagate catalog positions;
2. project into continuous detector coordinates;
3. calculate electrons and SNR;
4. filter by the shared detection product and threshold;
5. save CSV and FITS table with rejection reasons.

- [ ] **Step 4: Decide redistribution from evidence**

Inspect the authoritative Tycho-2 distribution terms. If redistribution is supported,
create the small DART subset plus provenance manifest and SHA-256. Otherwise commit only:

- the builder;
- a synthetic test catalog;
- instructions for local construction.

Do not guess the license.

The provenance manifest test requires:

```text
catalog_release
authoritative_source_url
citation
redistribution_evidence
selection_epoch_utc
fov_rule
magnitude_rule
source_file_sha256
subset_sha256
parser_schema_version
magnitude_conversion_version
```

Creation timestamps are informational and excluded from reproducibility hashes. Stable
catalog hashes cover normalized scientific rows plus schema/provenance versions.

- [ ] **Step 5: Smoke-build from the local dataset**

Input:

```text
E:\Datasets\Tycho2\I_259
```

Expected output inside workspace:

```text
output/dart_image_simulator_catalogs/tycho2_cache/
output/dart_image_simulator_catalogs/dart_subset/
```

Do not modify the source dataset.

RED/GREEN command:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -m pytest dart_image_simulator/tests/test_tycho2.py `
  dart_image_simulator/tests/test_catalog_cache.py -q
```

Expected RED: parser/cache/provenance APIs are absent.  
Expected GREEN: fixtures and atomic cache tests pass without E: data.

- [ ] **Step 6: Commit**

```powershell
git add dart_image_simulator/dart_sim/tycho2.py `
  dart_image_simulator/dart_sim/catalogs.py `
  dart_image_simulator/examples/build_tycho2_catalog.py `
  dart_image_simulator/configs/catalogs `
  dart_image_simulator/tests/test_tycho2.py `
  dart_image_simulator/tests/test_catalog_cache.py
git commit -m "feat: add reproducible Tycho-2 catalog construction"
```

### Task 9: Add observability plots and per-frame catalog truth

**Files:**
- Create: `dart_image_simulator/examples/plot_snr_observability.py`
- Modify: `dart_image_simulator/dart_sim/catalogs.py`
- Modify: `dart_image_simulator/dart_sim/simulator.py`
- Modify: `dart_image_simulator/dart_sim/io.py`
- Test: `dart_image_simulator/tests/test_observability_outputs.py`

- [ ] **Step 1: Write failing output-contract tests**

Assert CSV/FITS star tables contain:

```text
catalog_id, ra_deg, dec_deg, epoch_utc, source_magnitude,
converted_magnitude, x, y, expected_electrons, snr,
snr_valid, in_fov, detectable, rendered, rejection_reason
```

- [ ] **Step 2: Integrate catalog visibility into rendering**

Do not render catalog stars that fail the configured visibility rule. Render saturated
detectable stars and mark them `saturated=True, snr_valid=False`.

- [ ] **Step 3: Generate plots from the shared SNR functions**

Write:

- SNR grid CSV;
- heatmap with 3/5/10 contours;
- limiting-magnitude summary JSON;
- visible-star-count curve;
- star-overlay diagnostic image.

- [ ] **Step 4: Compare against existing project evidence**

Use existing `scripts/plot_draco_snr_mag_exptime_heatmap.py` outputs only as comparison
evidence. Do not import from or modify the existing script. Explain any formula or
parameter differences in the new report.

- [ ] **Step 5: Run RED then GREEN**

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -m pytest dart_image_simulator/tests/test_observability_outputs.py -q
```

Expected RED: per-frame catalog fields and shared observability products are absent.  
Expected GREEN: all output schema and rendering-filter tests pass.

- [ ] **Step 6: Commit**

```powershell
git add dart_image_simulator/examples/plot_snr_observability.py `
  dart_image_simulator/dart_sim/catalogs.py `
  dart_image_simulator/dart_sim/simulator.py `
  dart_image_simulator/dart_sim/io.py `
  dart_image_simulator/tests/test_observability_outputs.py
git commit -m "feat: make catalog visibility SNR driven"
```

### Chunk 3 verification

- [ ] Run SNR, Tycho-2, catalog, and observability tests.
- [ ] Generate the SNR heatmap and inspect the image.
- [ ] Verify catalog provenance and protected hashes.

---

## Chunk 4: PSF Extensions, Exposure Integration, And Scientific Product Layers

### Task 10: Extend PSFs without double-counting motion

**Files:**
- Modify: `dart_image_simulator/dart_sim/models.py`
- Modify: `dart_image_simulator/dart_sim/psf.py`
- Create: `dart_image_simulator/dart_sim/measured_psf.py`
- Modify: `dart_image_simulator/dart_sim/simulator.py`
- Test: `dart_image_simulator/tests/test_measured_psf.py`
- Modify test: `dart_image_simulator/tests/test_psf.py`

- [ ] **Step 1: Write failing numerical tests**

Cover:

- analytic symmetric PSF flux error <= `1e-6`;
- centroid error <= `1e-3 pixel`;
- Gaussian FWHM error <= 0.5%;
- measured-kernel reference origin distinct from flux centroid;
- negative-kernel clip-or-error policy;
- spatial interpolation remains non-negative and normalized;
- sampled-render and trajectory-kernel motion are mutually exclusive;
- 2-pixel uniform trail recovers `2.0 +/- 0.05 pixel` from the specified second moment.
- the first and last integration sample positions differ by exactly 2 pixels.

- [ ] **Step 2: Implement measured and spatially varying PSFs**

Support FITS, NPY, and lossless image kernels with explicit:

- reference origin;
- source pixel scale;
- target detector pixel scale;
- interpolation mode;
- negative-value policy.

- [ ] **Step 3: Implement exposure integration backends**

`sampled_render` renders the static PSF at each timeline sample. `trajectory_kernel`
convolves one static PSF with a normalized path kernel. Reject configs enabling both.

- [ ] **Step 4: Commit**

```powershell
git add dart_image_simulator/dart_sim/models.py `
  dart_image_simulator/dart_sim/psf.py `
  dart_image_simulator/dart_sim/measured_psf.py `
  dart_image_simulator/dart_sim/simulator.py `
  dart_image_simulator/tests/test_measured_psf.py `
  dart_image_simulator/tests/test_psf.py
git commit -m "feat: add measured PSFs and exposure integration"
```

### Task 11: Split ideal scene, detector float, and integer RAW products

**Files:**
- Create: `dart_image_simulator/dart_sim/products.py`
- Modify: `dart_image_simulator/dart_sim/detector.py`
- Modify: `dart_image_simulator/dart_sim/simulator.py`
- Modify: `dart_image_simulator/dart_sim/io.py`
- Test: `dart_image_simulator/tests/test_products.py`
- Modify test: `dart_image_simulator/tests/test_detector.py`
- Modify test: `dart_image_simulator/tests/test_io.py`

- [ ] **Step 1: Write failing stage tests**

Assert:

- `scene_float` is float32 electrons and excludes dark/read/FPN/bias/ADC;
- `detector_float` is float32 DN after detector noise, gain, bias, and FPN but before
  clipping/quantization/sentinels;
- `raw_dn` is integer FITS DN after saturation, ADC, and sentinels;
- each random effect is sampled once;
- PNG/TIFF are display stretches only;
- legacy result attributes issue `DeprecationWarning`.
- old FITS `PRODTYPE=science_float` reads as `detector_float`;
- old FITS `PRODTYPE=raw_like` reads as `raw_dn`;
- new writers never emit old product names;
- target truth preserves floating centroid, nearest-target distance, overlap flag,
  and stable blend-group ID when PSFs overlap.

- [ ] **Step 2: Refactor the detector into explicit stages**

Suggested functions:

```python
sample_electron_response(scene_e, exposure_s, config, rng)
electrons_to_detector_dn(electrons, config, rng)
quantize_raw_dn(detector_dn, config, valid_mask)
```

- [ ] **Step 3: Update simulator result models**

```python
SimulatedFrame(
    scene_float,
    detector_float,
    raw_dn,
    target_mask,
    star_mask,
    valid_mask,
    targets,
    stars,
    timing,
)
```

- [ ] **Step 4: Update FITS product headers**

Write separate files with `PRODTYPE`, `BUNIT`, exposure timing, task, instrument,
random seed, detection product, and provenance. FITS is authoritative.

- [ ] **Step 5: Add FITS Cube and index outputs**

Write product-specific cubes only when shapes match. Add a sequence index CSV containing
frame UTCs, exposure, product paths, status, and target/star counts.

- [ ] **Step 6: Commit**

```powershell
git add dart_image_simulator/dart_sim/products.py `
  dart_image_simulator/dart_sim/detector.py `
  dart_image_simulator/dart_sim/simulator.py `
  dart_image_simulator/dart_sim/io.py `
  dart_image_simulator/tests/test_products.py `
  dart_image_simulator/tests/test_detector.py `
  dart_image_simulator/tests/test_io.py
git commit -m "feat: separate simulator scientific products"
```

Focused RED/GREEN command:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -m pytest dart_image_simulator/tests/test_products.py `
  dart_image_simulator/tests/test_detector.py `
  dart_image_simulator/tests/test_io.py `
  dart_image_simulator/tests/test_simulator.py -q
```

Expected RED: staged products and migration readers are absent.  
Expected GREEN: stage, migration, and target-truth contracts pass.

### Task 12: Add batch examples and viewing examples

**Files:**
- Create: `dart_image_simulator/examples/simulate_manual_sequence.py`
- Create: `dart_image_simulator/examples/simulate_mixed_sequence.py`
- Modify: `dart_image_simulator/examples/view_fits.py`
- Test: `dart_image_simulator/tests/test_examples.py`

- [ ] **Step 1: Add subprocess smoke tests for small images**
- [ ] **Step 2: Make `view_fits.py` show linear, percentile, log, and zscale views**
- [ ] **Step 3: Save example outputs under `output/dart_image_simulator_examples/`**
- [ ] **Step 4: Inspect generated FITS and standard images**
- [ ] **Step 5: Commit**

```powershell
git add dart_image_simulator/examples `
  dart_image_simulator/tests/test_examples.py
git commit -m "docs: add sequence simulation and FITS viewing examples"
```

### Chunk 4 verification

- [ ] Run PSF, detector, products, I/O, simulator, and example tests.
- [ ] Inspect representative FITS headers and rendered previews.
- [ ] Verify protected hashes.

---

## Chunk 5: Capability-Gated DART Real RAW Restoration

### Task 13: Define RAW input and output contracts

**Files:**
- Create: `dart_image_simulator/dart_sim/raw_models.py`
- Create: `dart_image_simulator/dart_sim/raw_pipeline.py`
- Test: `dart_image_simulator/tests/test_raw_contract.py`

- [ ] **Step 1: Write failing input-validation tests**

Accept:

- DART FITS with valid task headers;
- task-declared lossless PNG with explicit DN mapping.

For the DART task, the testable FITS contract requires:

- `INSTRUME` identifies DRACO, or the mission config explicitly maps the file;
- `EXPTIME`;
- image dimensions from the array;
- window from `WINDOWX/WINDOWY/WINDOWW/WINDOWH`, or an explicit full-frame declaration;
- gain from `GAIN`/task calibration;
- integer DN or a documented calibrated-DN mapping;
- orientation from headers or the DART mission config.

PNG uses a required mission sidecar/config for the fields unavailable in PNG metadata.

Reject with `RAW-E002`:

- simulator preview PNG;
- percentile-stretched PNG/TIFF;
- PNG without bit depth, window, orientation, and DN mapping metadata.

- [ ] **Step 2: Define results**

```python
RawRestorationResult(
    calibrated_raw,
    denoised_estimate,
    residual,
    valid_mask,
    quality_report,
    provenance,
)
```

FITS metadata:

```text
HIERARCH PRODUCT_ROLE = 'estimate'
TRUTHAVL               = F
HIERARCH SOURCE_ROLE   = 'real_observation'
```

Save under `estimates/`, never `truth/`.

Dataset export defaults to excluding estimates. Add tests that
`allow_estimate_as_label=False` omits the product and
`allow_estimate_as_label=True` includes it with
`label_role=restoration_estimate` and `truth_available=false`.

Add a capability test:

```python
def test_simulation_only_mission_rejects_real_raw():
    with pytest.raises(CapabilityError, match="RAW-E001"):
        process_real_raw(..., mission=simulation_only_mission)
```

- [ ] **Step 3: Run RED then GREEN**

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -m pytest dart_image_simulator/tests/test_raw_contract.py -q
```

Expected RED: raw contracts and capability rejection do not exist.  
Expected GREEN: valid DART inputs pass and preview/unsupported tasks are rejected.

- [ ] **Step 4: Commit**

```powershell
git add dart_image_simulator/dart_sim/raw_models.py `
  dart_image_simulator/dart_sim/raw_pipeline.py `
  dart_image_simulator/tests/test_raw_contract.py
git commit -m "feat: define real RAW restoration contracts"
```

### Task 14: Implement calibration, stripe correction, and star-preserving denoise

**Files:**
- Modify: `dart_image_simulator/dart_sim/raw_pipeline.py`
- Create: `dart_image_simulator/tests/test_raw_pipeline.py`
- Create: `dart_image_simulator/tests/fixtures/raw_restoration.py`

- [ ] **Step 1: Build the deterministic 64x64 fixture**

Use seed `20260611`, background 250 DN, read noise 20 DN, column bias RMS 10 DN,
and eight FWHM=2 pixel stars with SNR 10 to 50. Exclude four FWHM around stars when
measuring blank-background noise.

- [ ] **Step 2: Write failing calibration tests**

Cover bias, dark, flat, bad pixels, row/column offsets, split readout, low-frequency
background, and no mutation of source arrays.

- [ ] **Step 3: Implement three distinct presets**

Require:

| Preset | Noise reduction | Flux retention | Centroid shift | Residual peak |
|---|---:|---:|---:|---:|
| Conservative | >=10% | 0.95-1.05 | <=0.05 px | <=10% |
| Standard | >=20% | 0.90-1.10 | <=0.10 px | <=20% |
| Strong | >=30% | 0.80-1.20 | <=0.20 px | <=35% |

Use established SciPy/Astropy filters and robust estimators; do not train a new model.

- [ ] **Step 4: Add real DART smoke test**

Use the supplied image:

```text
E:\Datasets\DART\data_dracoraw\approach\2022\240\
dart_0399345229_14197_02_raw.png
```

Mark the test `dart_real_data`. Save before/after/residual and quality report under
`output/dart_image_simulator_raw/`. Do not assert unavailable clean truth.

- [ ] **Step 5: Run RED then GREEN**

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -m pytest dart_image_simulator/tests/test_raw_pipeline.py -q
```

Expected RED: calibration and presets are absent.  
Expected GREEN: all deterministic fixture thresholds pass.

- [ ] **Step 6: Commit**

```powershell
git add dart_image_simulator/dart_sim/raw_pipeline.py `
  dart_image_simulator/tests/test_raw_pipeline.py `
  dart_image_simulator/tests/fixtures/raw_restoration.py
git commit -m "feat: add DART star-preserving RAW restoration"
```

### Task 15: Add RAW I/O and one-click example

**Files:**
- Modify: `dart_image_simulator/dart_sim/io.py`
- Create: `dart_image_simulator/examples/process_dart_raw.py`
- Test: `dart_image_simulator/tests/test_raw_io.py`

- [ ] Write failing tests for estimate directory, FITS headers, residual definition,
  quality JSON, no overwrite by default, and exclusion from truth labels.
- [ ] Run `python -m pytest dart_image_simulator/tests/test_raw_io.py -q` and require
  RED due to missing estimate writers.
- [ ] Implement writers and the example script.
- [ ] Rerun the same test and require GREEN.
- [ ] Run the example against the supplied DART PNG:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python dart_image_simulator/examples/process_dart_raw.py `
  --mission dart `
  --input E:\Datasets\DART\data_dracoraw\approach\2022\240\dart_0399345229_14197_02_raw.png `
  --preset standard `
  --output-dir output/dart_image_simulator_raw/reference_2022_240
```

- [ ] Inspect products visually and verify the source file hash is unchanged.
- [ ] Commit the named source and test files.

### Chunk 5 verification

- [ ] Run all RAW tests plus the marked real-data smoke test when available.
- [ ] Inspect calibrated, denoised, and residual images.
- [ ] Verify capability false prevents processing for a simulation-only task.
- [ ] Verify all three protected ADSUNet hashes.

---

## Chunk 6: Unified Services, CLI, And Chinese Streamlit Workbench

### Task 16: Add the shared service facade

**Files:**
- Create: `dart_image_simulator/dart_sim/services.py`
- Modify: `dart_image_simulator/dart_sim/__init__.py`
- Test: `dart_image_simulator/tests/test_services.py`

- [ ] Write failing tests for structured results from:

```python
validate_config(...)
build_catalog(...)
analyze_snr(...)
simulate(...)
process_real_raw(...)
write_products(...)
```

- [ ] Implement services by calling existing scientific modules.
- [ ] Keep `SimulationConfig`, `Simulator.run()`, `prepare_config()`,
  `load_config(path)`, and `load_config(mapping, base_dir=...)` compatible.
- [ ] Return diagnostics as structured data, not parsed terminal text.
- [ ] Run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -m pytest dart_image_simulator/tests/test_services.py `
  dart_image_simulator/tests/test_config.py -q
```

Expected RED before implementation and GREEN after implementation.
- [ ] Commit.

### Task 17: Expand the CLI

**Files:**
- Modify: `dart_image_simulator/dart_sim/cli.py`
- Modify: `dart_image_simulator/pyproject.toml`
- Test: `dart_image_simulator/tests/test_cli.py`

- [ ] **Step 1: Write failing parser and subprocess tests**

Required commands:

```text
validate-config
catalog build
catalog subset
snr plot
simulate
raw process
inspect
gui
```

- [ ] **Step 2: Implement Chinese diagnostics and exit codes**

- 0 success;
- 1 validation/science error;
- 2 missing external data;
- 3 I/O failure;
- 4 SPICE/numerical runtime failure.

- [ ] **Step 3: Ensure CLI writes normalized configuration and provenance**
- [ ] **Step 4: Verify both entry forms are equivalent**

Install the working tree as editable before this test:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -m pip install -e "dart_image_simulator[gui,spice]"
```

Run the same 32x32 fixture through `python -m dart_sim.cli` and installed `dart-sim`.
Assert equal normalized-config hashes, product hashes, exit codes, and JSON summaries.

- [ ] **Step 5: Run RED then GREEN**

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -m pytest dart_image_simulator/tests/test_cli.py -q
```

- [ ] **Step 6: Commit**

### Task 18: Refactor Streamlit around task capabilities and shared services

**Files:**
- Modify: `dart_image_simulator/app.py`
- Modify: `dart_image_simulator/dart_sim/gui_state.py`
- Create: `dart_image_simulator/tools/run_gui_smoke.ps1`
- Test: `dart_image_simulator/tests/test_gui_state.py`
- Modify test: `dart_image_simulator/tests/test_streamlit_app.py`
- Modify: `dart_image_simulator/tools/gui_smoke.cjs`

- [ ] **Step 1: Write failing GUI state tests**

Cover:

- source-aware mapping uses `PACKAGE_ROOT`;
- all labels and diagnostics are Chinese;
- manual and SPICE targets coexist in the target table;
- time-sequence controls serialize correctly;
- SNR threshold and detection product round-trip;
- real RAW page is shown only when `real_raw=true`;
- exported YAML loads from a different directory with the same normalized hash.
- cancellation sets `status=cancelled`, stops before the next frame, preserves completed
  frame products, writes no partial FITS file, and returns the UI to an idle state.

- [ ] **Step 2: Organize the workbench into functional views**

Use restrained scientific UI:

1. 任务与模式
2. 相机与光学
3. 多目标与时序
4. 星表与 SNR
5. SPICE 预检
6. 仿真与结果
7. 真实 RAW, capability-gated

Do not duplicate calculations in Streamlit.

- [ ] **Step 3: Add progress, cancellation, and result tabs**

Show scene float, detector float, RAW DN, masks, overlays, sequence index, SNR plots,
and RAW restoration comparison.

- [ ] **Step 4: Add YAML export strategies**

- standard export writes normalized absolute paths;
- portable export copies allowed small inputs and rewrites relative paths;
- large kernels/catalogs become explicit data-root placeholders and manifests.

- [ ] **Step 5: Run AppTest and browser smoke**

Start on an available port. Use Playwright/Edge to capture desktop and mobile screenshots,
verify no overlap, and confirm scientific images are nonblank.

`run_gui_smoke.ps1` must:

1. fail with a Chinese message if the requested port is occupied;
2. launch Streamlit using `Start-Process -WindowStyle Hidden -PassThru`;
3. poll `http://127.0.0.1:<port>/_stcore/health` for at most 30 seconds;
4. run the Node browser smoke;
5. stop the exact child process in `finally`, including browser-smoke failures.

Command:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -m pytest dart_image_simulator/tests/test_gui_state.py `
  dart_image_simulator/tests/test_streamlit_app.py -q

powershell -ExecutionPolicy Bypass -File `
  dart_image_simulator/tools/run_gui_smoke.ps1 `
  -Port 8517 `
  -OutputDir output/dart_image_simulator_examples/gui_validation
```

Expected:

- no Streamlit exception block;
- desktop and mobile screenshots exist and are nonblank;
- result image contains at least 1% non-background pixels after a small run;
- no horizontal overflow at 390 px;
- RAW view absent for a simulation-only task and present for DART.

- [ ] **Step 6: Commit**

```powershell
git add dart_image_simulator/app.py `
  dart_image_simulator/dart_sim/gui_state.py `
  dart_image_simulator/tools/gui_smoke.cjs `
  dart_image_simulator/tools/run_gui_smoke.ps1 `
  dart_image_simulator/tests/test_gui_state.py `
  dart_image_simulator/tests/test_streamlit_app.py
git commit -m "feat: expose all simulator pipelines in Chinese GUI"
```

### Chunk 6 verification

- [ ] Run service, CLI, GUI state, and Streamlit tests.
- [ ] Run browser smoke at desktop and mobile sizes.
- [ ] Confirm a GUI-exported YAML reproduces through CLI.
- [ ] Verify all three protected ADSUNet hashes.

---

## Chunk 7: Manual, Design Specification Integration, And Open-Source Release

### Task 19: Rewrite the Markdown manual around the implemented interface

**Files:**
- Modify: `dart_image_simulator/docs/USER_MANUAL_zh.md`
- Modify: `dart_image_simulator/README.md`
- Modify: `dart_image_simulator/CONTRIBUTING.md`
- Test: `dart_image_simulator/tests/test_documentation_examples.py`

- [ ] **Step 1: Add executable documentation tests**

Extract or explicitly register commands/config snippets for:

- all five input modes: direct, physical, preset, template, and SPICE;
- manual multi-target frame;
- manual motion sequence;
- SPICE multi-target sequence;
- mixed target scene;
- calibrated 5 ms and 90 ms examples with stated acceptance statistics;
- SNR plot;
- FITS viewing;
- DART RAW processing;
- missing-kernel diagnostic.
- ADSUNet-compatible training manifest guidance that maps scientific FITS, target truth,
  star truth, masks, product roles, and restoration-estimate exclusions without importing
  or modifying ADSUNet.

RED/GREEN command:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -m pytest dart_image_simulator/tests/test_documentation_examples.py -q
```

Expected RED: new snippets/config paths are absent.  
Expected GREEN: every non-external snippet runs; external snippets return the documented
missing-data status rather than crashing.

- [ ] **Step 2: Rewrite the manual**

Target 9-12 rendered pages, aiming for 12:

1. software scope, install, and quick start;
2. approved shared-core/dual-pipeline design;
3. input modes, task/instrument/scene configuration, and path semantics;
4. camera, optics, electron model, SNR, and limiting magnitude;
5. PSF models, exposure integration, and detector stages;
6. star catalog construction and visible-star filtering;
7. SPICE, epochs, frames, and mixed multi-target sequences;
8. product contract: scene float, detector float, RAW DN, masks, and tables;
9. Python, CLI, and Chinese GUI examples;
10. capability-gated DART real RAW restoration;
11. design specification summary: architecture, errors, provenance, and open-source data;
12. verification and acceptance contract, troubleshooting, and reproducibility.

The last two pages must incorporate the approved design specification content, not merely
link to it. Link to the full spec as the normative engineering source.

Documentation tests assert every input mode heading exists, both calibrated exposure
examples include their numerical acceptance ranges, and the ADSUNet-compatible manifest
section explicitly rejects `preview` and default restoration estimates as labels.

- [ ] **Step 3: Correct outdated statements**

Remove statements that:

- FITS is always one float32 image;
- quantized RAW is stored as float32;
- random star count represents camera visibility;
- all PNG files are valid RAW inputs;
- SPICE uses only one epoch for all frames.

- [ ] **Step 4: Update README and contributing guidance**

Document the new commands, products, capabilities, external-data policy, Tycho-2 provenance,
and required tests for new missions/PSFs/RAW processors.

- [ ] **Step 5: Commit**

```powershell
git add dart_image_simulator/docs/USER_MANUAL_zh.md `
  dart_image_simulator/README.md `
  dart_image_simulator/CONTRIBUTING.md `
  dart_image_simulator/tests/test_documentation_examples.py
git commit -m "docs: publish dual-pipeline simulator manual"
```

### Task 20: Rebuild the DOCX and PDF manual

**Files:**
- Modify: `dart_image_simulator/tools/build_manual.py`
- Create or update outputs:
  `output/doc/dart_image_simulator/dart_image_simulator_manual_zh.docx`
- Create or update outputs:
  `output/pdf/dart_image_simulator/dart_image_simulator_manual_zh.pdf`
- Test: `dart_image_simulator/tests/test_manual_build.py`

- [ ] **Step 1: Make Markdown the content source**

Refactor the builder so the manual structure is not independently hard-coded in `PAGES`.
Use a structured content model derived from the maintained Markdown or a single adjacent
data source consumed by Markdown/DOCX/PDF generation.

- [ ] **Step 2: Add build tests**

Assert:

- DOCX and PDF are nonempty;
- PDF has 9-12 pages;
- required Chinese section titles exist in extracted text;
- “共享核心 + 双管线”, `scene_float`, `detector_float`, `raw_dn`,
  `detection_product`, and `PRODUCT_ROLE=estimate` appear;
- no mojibake replacement characters are present.

- [ ] **Step 3: Build the documents**

Run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python dart_image_simulator/tools/build_manual.py
```

- [ ] **Step 4: Render and inspect every page**

Use the workspace document/PDF rendering tools. Save page PNGs and a contact sheet under:

```text
output/pdf/dart_image_simulator/rendered_pages/
```

Check:

- no clipped tables/code;
- no orphan headings;
- readable Chinese fonts;
- images are not stretched;
- page count remains roughly 10 pages;
- design-spec pages are legible.
- DOCX and PDF contain the same 12 section headings and the same figure captions.

Resolve the canonical environment interpreter once and use it for every rendering step:

```powershell
$python = (& E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -c "import sys; print(sys.executable)").Trim()
& $python C:\Users\admin\.codex\skills\doc\scripts\render_docx.py `
  output\doc\dart_image_simulator\dart_image_simulator_manual_zh.docx `
  --output_dir output\doc\dart_image_simulator\rendered_pages

$pdftoppm = (Get-Command pdftoppm -ErrorAction Stop).Source
& $pdftoppm -png -r 150 `
  output\pdf\dart_image_simulator\dart_image_simulator_manual_zh.pdf `
  output\pdf\dart_image_simulator\rendered_pages\page
```

If either command is unavailable, stop Task 20 and install/repair LibreOffice or Poppler;
visual rendering is a required acceptance step and has no text-only fallback.

- [ ] **Step 5: Iterate until visual QA passes**
- [ ] **Step 6: Commit the builder, tests, and Markdown source**

Generated DOCX/PDF and rendered page PNGs remain under `output/` as user deliverables and
are not committed unless the repository already tracks those exact artifact paths.

### Task 21: Complete open-source metadata

**Files:**
- Create: `dart_image_simulator/CITATION.cff`
- Create: `dart_image_simulator/CHANGELOG.md`
- Modify: `dart_image_simulator/LICENSE`
- Create: `.github/workflows/dart-image-simulator-ci.yml`
- Delete after migration: `dart_image_simulator/.github/workflows/ci.yml`
- Create: `dart_image_simulator/configs/scenes/ci_smoke.yaml`
- Modify: `dart_image_simulator/pyproject.toml`
- Test: package build and standalone-install smoke

- [ ] **Step 1: Write release-contract tests**

Create `dart_image_simulator/tests/test_release_metadata.py` and assert:

- `LICENSE` contains BSD-3-Clause text;
- `CITATION.cff` parses and includes title, version, license, and authors;
- `pyproject.toml` contains Python 3.10-3.13 classifiers and test markers;
- the dev/test dependencies include `psutil` for subprocess RSS acceptance measurement;
- the repository-level workflow contains the required matrix and quality jobs.

- [ ] **Step 2: Run RED**

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -m pytest dart_image_simulator/tests/test_release_metadata.py -q
```

Expected: FAIL because release metadata/workflow is incomplete.

- [ ] **Step 3: Implement release metadata**

CI matrix:

- `windows-latest` and `ubuntu-latest`;
- Python 3.10, 3.11, 3.12, 3.13;
- core tests on every matrix cell.

Python 3.11 quality job:

```powershell
ruff check dart_image_simulator
mypy --ignore-missing-imports dart_image_simulator/dart_sim
pytest dart_image_simulator/tests `
  -m "not spice_integration and not external_catalog and not dart_real_data" `
  --cov=dart_image_simulator/dart_sim --cov-fail-under=85
python -m build dart_image_simulator
```

Optional SPICE tests may skip only when preflight reports missing local test data.

The Python 3.11 workflow also:

1. builds wheel and sdist;
2. creates a clean virtual environment;
3. installs the built wheel with `[spice]`;
4. runs `dart-sim --help`;
5. runs `configs/scenes/ci_smoke.yaml`;
6. inspects the generated `raw_dn` FITS;
7. runs provider-injected SPICE tests and the optional preflight-based SPICE integration
   test.

- [ ] **Step 4: Run GREEN**

Rerun release metadata tests, Ruff, mypy, coverage, and build locally.

- [ ] **Step 5: Standalone wheel smoke**

Create the fixed 32x32 `configs/scenes/ci_smoke.yaml`, then run:

```powershell
$runId = Get-Date -Format yyyyMMdd_HHmmss
$venv = "tmp\dart_sim_release_venv_$runId"
$smokeOut = "tmp\dart_sim_release_output_$runId"
$python = (& E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -c "import sys; print(sys.executable)").Trim()
& $python -m venv $venv
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -m build dart_image_simulator
$distributionName = "dart-sim"
$wheel = Get-ChildItem dart_image_simulator\dist\dart_sim-*.whl |
  Sort-Object LastWriteTime | Select-Object -Last 1
$wheelSpec = "$($wheel.FullName)[spice]"
& "$venv\Scripts\python.exe" -m pip install $wheelSpec
& "$venv\Scripts\dart-sim.exe" --help
& "$venv\Scripts\dart-sim.exe" simulate `
  --config dart_image_simulator\configs\scenes\ci_smoke.yaml `
  --output-dir $smokeOut
$summary = Get-Content "$smokeOut\summary.json" -Raw | ConvertFrom-Json
$rawFits = $summary.products.raw_dn[0]
& "$venv\Scripts\dart-sim.exe" inspect $rawFits
& "$venv\Scripts\python.exe" -c `
  "import dart_sim; print(dart_sim.__version__)"
```

`pyproject.toml` fixes the distribution name as `dart-sim`; the normalized wheel stem is
therefore `dart_sim`. Task 11 fixes `summary.json.products.raw_dn` as the authoritative
way to discover generated file names, which include task/time/exposure metadata.

Inspect wheel contents and require no `adsunet` import or module.

- [ ] **Step 6: Commit**

Commit the repository workflow, metadata, smoke config, and release tests. Do not commit
`tmp/`, `dist/`, or virtual environments.

### Chunk 7 verification

- [ ] Run documentation example tests and manual build tests.
- [ ] Visually inspect all DOCX/PDF pages.
- [ ] Build and install release artifacts.
- [ ] Verify protected hashes.

---

## Chunk 8: Final Scientific And End-To-End Acceptance

### Task 22: Run the complete automated suite

**Files:**
- No source changes unless a failure reveals a documented defect.

- [ ] Run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -m pytest dart_image_simulator/tests `
  -m "not spice_integration and not external_catalog and not dart_real_data" -q
```

Expected: all non-external tests pass.

- [ ] Run available marked tests:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -m pytest dart_image_simulator/tests `
  -m "spice_integration or external_catalog or dart_real_data" -q
```

Expected: available data tests pass; unavailable data tests skip with explicit paths.

- [ ] Compare collected test nodes with the saved baseline and confirm no baseline node regressed.

### Task 23: Run representative workflows

**Files:**
- Create: `dart_image_simulator/tools/run_acceptance.py`
- Create: `dart_image_simulator/tests/test_acceptance_runner.py`

`run_acceptance.py` owns the full commands, output directories, metric extraction, and
summary JSON for this table. It creates its template FITS fixture under its output
directory. Tasks 3 and 5 create the mission/instrument/manual/SPICE/mixed configs; the
existing `short_exposure.yaml` and `long_exposure_90ms.yaml` are retained and validated
by Tasks 1, 11, and 19.

Run and record these acceptance workflows:

| Workflow | Command/config | Required result |
|---|---|---|
| direct | `simulate_manual_sequence.py --frames 1` | two manual targets and separate truth rows |
| physical | `short_exposure.yaml`, 5 ms | <=10 catalog stars with analytical SNR>=5; bias-subtracted robust noise 0.2-8 DN; <0.1% active pixels above median+10 sigma |
| preset | `long_exposure_90ms.yaml`, seed 20260610 | median 225-275 DN; robust noise 14-28 DN; column variation 7-18 DN; row variation 3-15 DN; bright count 5-200 |
| template | template metadata fixture | shape, exposure, gain, window, orientation inherited; template pixels not copied |
| SPICE | `dart_spice_sequence.yaml` | complete kernels run, otherwise exit 2 with every missing path |
| mixed targets | `dart_mixed_sequence.yaml` | manual and SPICE rows share frame epochs and remain independently identified |
| exposure sweep | 1/5/10/50/100 ms | expected electrons monotonic; visible-star count nondecreasing for fixed geometry |
| Tycho-2 | `build_tycho2_catalog.py` | cache/subset/provenance hashes written |
| real RAW | `process_dart_raw.py --preset standard` | estimate headers, residual, quality report, no truth claim |
| GUI/CLI | exported GUI YAML through CLI | equal normalized-config hash and product hash |

- [ ] Run all five base input modes: direct, physical, preset, template, and SPICE.
- [ ] Run manual velocity/acceleration and mixed-target sequences.
- [ ] Run the observability sweep and Tycho-2 build.
- [ ] Run DART RAW standard restoration.
- [ ] Run CLI-to-GUI and GUI-to-CLI equivalence.

- [ ] Write `test_acceptance_runner.py`, then run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -m pytest dart_image_simulator/tests/test_acceptance_runner.py -q
```

Expected RED: runner is absent.

- [ ] Implement and run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python dart_image_simulator/tools/run_acceptance.py `
  --output-dir output/dart_image_simulator_acceptance `
  --tycho-root E:\Datasets\Tycho2\I_259 `
  --dart-raw E:\Datasets\DART\data_dracoraw\approach\2022\240\dart_0399345229_14197_02_raw.png `
  --dart-reference-fits E:\Datasets\DART\data_dracoraw\approach\2022\240\dart_0399345229_14197_02_raw.fits `
  --dart-reference-sha256 86EB5EED4FA9B887C95139BFD12087D264F03580A96E2CF6A4DEED89B588ECBC `
  --spice-meta-kernel output\spice_kernels\dart_v04.tm
```

Expected: exit 0 when required local data are available; otherwise exit 2 only for
external-data workflows while all non-external workflows pass. The summary records
`pass`, `skip_missing_external_data`, or `fail` for every row and includes the exact
subcommand and output path.

For the 90 ms workflow the runner must:

- verify the reference FITS SHA-256 before reading it;
- calculate reference and simulation median, robust noise, row/column median variation,
  and bright count using the same formulas;
- write `reference_vs_simulation_metrics.json` and CSV;
- save a side-by-side reference/simulation preview and difference-statistics panel;
- fail if the reference hash differs or the simulation misses the Task 23 thresholds.

- [ ] Rerun `test_acceptance_runner.py` and require GREEN.

Save commands, normalized configs, outputs, and summaries under:

```text
output/dart_image_simulator_acceptance/
```

### Task 24: Perform final visual and numerical checks

**Files:**
- Create: `dart_image_simulator/tools/validate_acceptance.py`
- Create: `dart_image_simulator/tests/test_validate_acceptance.py`

`validate_acceptance.py` consumes the Task 23 output directory, validates numerical
products, generates contact sheets, measures a ten-frame full-frame subprocess with
`psutil`, and writes `visual_qa.json` plus `performance.json`. Any required numerical or
automated visual check failure returns exit 1. Missing external workflows already marked
by Task 23 remain documented skips and do not hide failures in available workflows.

- [ ] Validate Task 23 JSON/CSV metrics against every numerical threshold in the table.
- [ ] Assert every rendered star has `detectable=true`; every non-rendered catalog row has
  a rejection reason.
- [ ] Confirm visible-star count at 100 ms is not lower than at 1 ms for fixed geometry.
- [ ] Compare scene/detector/RAW products and assert they are numerically distinct when
  detector effects and quantization are enabled.
- [ ] Assert target/star masks contain listed sources and overlays place markers within
  0.5 pixel of truth coordinates.
- [ ] Assert RAW standard-preset metrics satisfy Task 14 thresholds.
- [ ] Inspect Streamlit screenshots with the pixel/non-overflow checks from Task 18.
- [ ] Inspect every DOCX/PDF page and record PASS/FAIL in
  `output/dart_image_simulator_acceptance/visual_qa.json`.
- [ ] Run a 1024x1024 ten-frame smoke test with peak process memory <=4 GiB and wall time
  <=5 minutes on the current workstation; record measured values without claiming a
  cross-machine performance guarantee.

- [ ] Write the validator tests and run RED:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -m pytest dart_image_simulator/tests/test_validate_acceptance.py -q
```

- [ ] Implement and run:

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python dart_image_simulator/tools/validate_acceptance.py `
  --root output/dart_image_simulator_acceptance `
  --performance-config dart_image_simulator/configs/long_exposure_90ms.yaml `
  --performance-frames 10 `
  --max-memory-gib 4 `
  --max-wall-seconds 300
```

Expected: exit 0; `visual_qa.json` and `performance.json` contain `status: pass`.

- [ ] Rerun `test_validate_acceptance.py` and require GREEN.
- [ ] Open the generated contact sheets with `view_image` and record the human page/image
  review decision in `visual_qa.json`; automated checks do not replace visual inspection.

### Task 25: Verify repository boundaries and update shared memory

**Files:**
- Modify: `CLAUDE.md`

- [ ] Verify protected SHA-256 values.
- [ ] Search `dart_image_simulator` for forbidden `adsunet` imports.
- [ ] Run `git diff --check`.
- [ ] Summarize implemented APIs, commands, test count, known external-data gaps,
  manual paths, and output examples in the newest `CLAUDE.md` memory section.
- [ ] Commit only relevant files.

### Final acceptance

The work is complete only when:

1. the original `D:\Project\output\...dart_v04.tm` error is replaced by correct
   source-aware resolution and structured Chinese preflight;
2. missing DART mission kernels remain explicitly reported;
3. manual, SPICE, and mixed multi-target sequences run through the same timeline;
4. Tycho-2 visibility uses the shared camera/optics/exposure/SNR model;
5. output products distinguish ideal truth, detector float, integer RAW, display images,
   masks, and restoration estimates;
6. real RAW controls appear only for capable tasks;
7. CLI, GUI, and Python API produce equivalent normalized configurations;
8. the Chinese Markdown, DOCX, and PDF manual includes the approved design specification
   summary and executable examples;
9. all available tests and visual checks pass;
10. protected ADSUNet files remain byte-identical.
