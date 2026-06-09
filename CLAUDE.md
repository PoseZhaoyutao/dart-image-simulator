# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A research platform for **weak/small-target detection, tracking, and relative navigation** built around the NASA **DART/DRACO** asteroid-impact imagery (Didymos/Dimorphos). It contains several mature, independent Python science modules plus a FastAPI **web platform** (`webplatform/`) that orchestrates them.

## Latest shared memory (2026-06-09)

- Use the `dart-adsunet` conda environment for DART/DRACO simulation, ADSUNet training/evaluation, SPICE geometry work, Tycho/Gaia catalog projection, and astronomy tooling. Do not silently fall back to base `E:\Anaconda3\python.exe`.
- Canonical invocation from PowerShell: `E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet python ...`. The environment Python is `C:\Users\admin\.conda\envs\dart-adsunet\python.exe` (Python 3.11.15).
- Astronomy/SPICE packages installed in `dart-adsunet`: `spiceypy 8.1.0` with `CSPICE_N0067`, `astropy 7.2.0`, `astroquery 0.4.11`, `photutils 3.0.0`, `reproject 0.19.0`, `skyfield 1.54`, and `jplephem 2.24`.
- DART official PDS/NAIF SPICE archive provides CK attitude kernels; local `E:\Datasets\DART\spice_aux` currently has FK/IK/SCLK/SPK/LSK/PCK but not `.bc` CK files. Next SPICE step: download/organize the full DART `spice_kernels` tree, load the meta-kernel, and replace header boresight + roll fallback projection with CK-derived `DART_DRACO` attitude projection.
- Current Tycho2/DART manuscript notes were updated to state that CK exists officially and that the current roll=0 projection is only a local prototype fallback.

## Previous shared memory (2026-06-08)

- ADSUNet work has moved from clean single-target response crops to noisy raw star-field patches. Do not train/evaluate only on `point_response` or one isolated bright blob; the user's target experiment is candidate-box detection plus precise centroiding in realistic raw patches.
- Current raw-patch dataset: `output/adsunet_raw_patch_full`, 4,500 point-source GT samples generated from DART/DRACO terminal raw frames with patch-level bias/dark/flat/bad-pixel correction. Split is time-blocked with a 50-frame gap: train 3,220, val 690, test 590, zero stem overlap.
- Labels use GT/header-derived `gt_x/gt_y` only for supervision/scoring. Inference inputs are raw patch pixels plus the candidate box implicit in the crop origin; do not feed GT into the network.
- Important distribution finding: train candidate error median is 0.42 px, but test candidate error median is 11.64 px. This means a model trained without candidate-offset augmentation mostly learns the crop-center prior.
- Added candidate-offset augmentation: `adsunet.train --shift-augment-px 16`. Best current test result is `output/adsunet_raw_patch_full/eval_adsunet_raw_sigma1_shift16_e40`: `network_weighted` median 7.835 px / 38.745 microrad, RMSE 7.934 px / 39.233 microrad, p95 9.540 px / 47.178 microrad. This is better than raw PSF/IWC/quadratic under the shifted test candidate boxes, but still not subpixel precision.
- Key new/updated files: `adsunet/raw_preprocess.py`, `adsunet/build_raw_patch_dataset.py`, `adsunet/dataset.py`, `adsunet/train.py`, `adsunet/evaluate_raw_centroid.py`, `adsunet/compare_raw_centroid_results.py`, `tests/test_adsunet_raw_patch_dataset.py`, `tests/test_adsunet_raw_centroid_eval.py`.
- Figures and source tables are under `output/adsunet_raw_patch_full/figures/`, including `raw_centroid_candidate_shift_comparison.png` and `raw_patch_contact_sheet.png`.
- Next research direction: train with a candidate-error-balanced dataset or larger/temporal patches, and add an explicit candidate/GT disambiguation mechanism; the current shift16 model mainly corrects coarse-box bias, not final high-precision centroiding.
- Stage filtering audit: current ADSUNet train/val/test manifests contain only `point_source` rows. Non-point rows are excluded from the point-target experiment and routed in `output/adsunet_raw_patch_full/stage_filter_audit/`: `extended_source` requires extended-body navigation such as limb/ellipse/silhouette fitting, photocenter, or shape-template registration; `texture_visible` requires texture/terrain-relative methods such as feature matching, optical flow, template registration, or keypoint tracking.
- Calibrated PNG window dataset: `adsunet/build_cal_png_window_dataset.py` builds `output/adsunet_cal_png_did_window` from `E:\Datasets\DART\data_dracocal\terminal\2022\269`. It uses only the first two-thirds of sorted PNGs, crops the FITS-header large window (`WINDOWX/WINDOWY/WINDOWW/WINDOWH`), and supervises the point target from `DIX/DIY` with fallback to `DID_X/DID_Y`. Built split: train 5,705, val 1,222, test 1,123, zero overlap and 50-frame gaps. `adsunet/dataset.py` and `adsunet/evaluate_raw_centroid.py` now support PNG inputs in addition to FITS.

## Critical execution convention (updated from AGENTS.md and user instruction on 2026-06-09)

- PowerShell may be used for ordinary commands, tool installation, checks, and project helper operations.
- Formal experiment runs, experiment product generation, product copying, and product validation should use clear, reproducible commands and state the command intent before execution.
- Use `E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet python ...` for Python work unless the user explicitly requests another environment.
- File modifications should be made with Codex `apply_patch`.
- Track task status with `update_plan`.
- Experiment outputs must be saved inside the visible project workspace, and success should be verified by inspecting produced artifacts, not only by exit code.

## Architecture (big picture)

### Science modules — independent, chained by fixed filesystem paths
Each module group hardcodes its I/O in a `config.py` and **chains to the next through canonical paths** rather than function calls. Treat these as **black boxes with stable CLIs — do not modify them** ("preserve existing interfaces"); adapt around them instead.

| Module | Entry point | Reads | Writes |
|---|---|---|---|
| `space_target_detection/` (package `space_sim`) | `python space_target_detection/scripts/run_simulation.py --config <yaml>` | `configs/*.yaml` | `data/simulated/`, `outputs/figures/` |
| `dart_e2e/` | `python -m dart_e2e.run [--limit N]` / `run_full` | `E:\Datasets\DART\...` + `calib/` | `dart_e2e/outputs/` (cal, detect, track, centroid) |
| `navigation/` | `python -m navigation.run` | `dart_e2e/outputs/metrics/per_frame_results_full.csv` + SPICE | `navigation/outputs/` (nav, od, crlb) |
| `tracking/` | `python -m tracking.run_all` | DART terminal data | `tracking/outputs/` (frames, videos, metrics) |
| top-level scripts | `python eval_compare.py`, `draco_calibrate*.py`, `dimorphos_*.py` | DART data | workspace CSVs/FITS |

Key consequence: cross-module "data passing" already happens via known paths (e.g. `navigation` consumes `dart_e2e`'s metrics CSV). Modules read raw DART data from `E:\Datasets\DART` (read-only); that drive must be mounted for real runs.

Important invocation gotcha: run package modules with `python -m <pkg>.<mod>` (so PROJECT_ROOT is on `sys.path`), **not** `python <pkg>/<mod>.py` — the bare-script form breaks intra-package imports (this is why `tracking` is launched as `-m tracking.run_all`).

### `webplatform/` — FastAPI orchestration + UI layer over the modules
A thin layer that wraps the unmodified module CLIs. Flow: a **single-worker job queue** runs each workflow stage as a **subprocess** against the modules' canonical paths; on success it **snapshots declared output globs** into a per-experiment store and registers them in SQLite; a REST + WebSocket API and a **no-build ES-module frontend** drive it.

- `webplatform/adapters/*.py` — one declarative `Adapter` per stage (`build_argv`, `cwd_rel`, `output_globs`, `expects_inputs`, optional `config_writer`, optional in-process `run_internal`). `fake_echo` is a test-only adapter used so the whole platform can be tested **without running heavy science**. The built-in pipelines live in `pipelines.py`.
- `webplatform/runner.py` — `execute_stage` / `run_experiment` / `Worker` (background daemon thread, serialized).
- `webplatform/snapshot.py` — copies stage outputs into `webplatform/store/<exp_id>/<stage>/` (bulk globs skipped unless `WEBPLATFORM_SNAPSHOT_BULK=1`).
- `webplatform/db.py` + `registry.py` + `models.py` — SQLite (`webplatform/platform.db`): tables `dataset, pipeline, experiment, stage_run, artifact`. API handlers use a **per-request connection** (`get_conn` dependency); the worker uses its own connection.
- `webplatform/api/*.py` — REST (`/api/datasets|pipelines|stages|experiments|artifacts`, plus `/api/artifacts/{id}/data` = CSV→JSON) and WebSocket `/ws/experiments/{id}/logs` (fed by `logbus.py`, a per-app `LogBus`).
- `webplatform/static/` — `index.html` + `css/style.css` + `js/` ES modules (`main.js` router, `api.js`, `components/` lightbox/csvtable/chart/compare/statuspanel, `views/` dashboard/datasets/run/results/logs). Libraries are **vendored** under `static/vendor/` (Plotly, panzoom, marked) — no bundler/toolchain.

## Common commands

```bash
# Run the web platform (then open http://localhost:8077)
python -m uvicorn "webplatform.app:create_app" --factory --port 8077

# Platform tests (fast; uses the fake_echo adapter, no heavy science)
python -m pytest tests/webplatform/ -q
python -m pytest tests/webplatform/test_runner.py::test_run_experiment_with_fake_echo -v   # single test

# Science-module unit tests
python -m pytest space_target_detection/tests/ -q

# Run individual workflow stages directly (real DART data on E: required for the DART ones)
python -m dart_e2e.run --limit 12                 # calibrate→detect→track→centroid (quick smoke)
python -m navigation.run                          # relative nav + IOD/short/long-arc OD
python -m tracking.run_all                        # multi-algorithm tracking study
python space_target_detection/scripts/run_simulation.py --config space_target_detection/configs/default.yaml

# Install platform deps
python -m pip install -r webplatform/requirements.txt
```

There is **no repo-root build system** — each module is standalone; `space_target_detection/` has its own `pyproject.toml`/`requirements.txt`. The interpreter in use is Anaconda Python 3.13 (`python` on PATH).

## Working conventions

- **Never modify the science modules** to make the platform work — fix the `webplatform/` adapter instead (e.g. a stage that fails standalone is almost always an adapter argv/cwd or generated-config issue, not a module bug). The simulation adapter, for instance, must base its per-run YAML on the module's complete `configs/default.yaml` because `run_simulation.py` eagerly evaluates nested-config defaults.
- TDD is the norm for platform code; the `fake_echo` adapter lets you exercise the full queue→runner→snapshot→registry→API→WS path without DART data.
- Design specs and implementation plans live under `docs/superpowers/specs/` and `docs/superpowers/plans/`.
- `git add` specific paths only — the workspace contains multi-GB data files and a backup zip that must stay untracked (see `.gitignore`).
- Real end-to-end validation against `E:\Datasets\DART` is the deferred acceptance step and should be launched via the Node REPL MCP path described above.
