# Web Platform Integration — Design Spec

**Date:** 2026-06-05
**Status:** Approved (brainstorming) → ready for implementation planning
**Scope:** MVP vertical slice of a unified, web-based research platform that integrates
the existing Small-Target-Detection modules.

---

## 1. Goal & context

Five mature, self-contained Python module groups already exist and each has its own
CLI/programmatic entry point and its own `outputs/` tree:

| Module group | Package / entry | Role |
|---|---|---|
| `space_target_detection` (`space_sim`) | `scripts/run_simulation.py` | Simulation, preprocessing, detection, centroid |
| `tracking` | `tracking/run_all.py` | Multi-algorithm detection/tracking study |
| `navigation` | `python -m navigation.run` | Relative nav + IOD/short/long-arc OD + CRLB |
| `dart_e2e` | `python -m dart_e2e.run` / `run_full` | Existing end-to-end calibrate→detect→track→centroid→relnav orchestrator |
| top-level scripts | `draco_calibrate*.py`, `dimorphos_*.py`, `eval_compare.py` | Calibration + detection/centroid + eval on real DART data |

The task is to add a **web platform layer** that wraps these existing interfaces:
job/orchestration backend, per-experiment artifact registry, and a dashboard UI.
**The science modules are never modified.**

### Decisive constraints discovered in the code

- **Fixed paths, not parameters.** Each package hardcodes I/O in its `config.py`:
  inputs read from `E:\Datasets\DART\…` (read-only NASA data), outputs written to
  that package's own `outputs/` tree, with a guardrail forbidding writes outside the
  workspace.
- **Modules already chain through canonical paths.** e.g. `navigation/config.py` reads
  `dart_e2e/outputs/metrics/per_frame_results_full.csv`. Cross-module "auto-passing"
  is already wired via known filesystem locations.
- **Limited CLI params.** `dart_e2e.run --limit`; `run_full --stride/--limit`;
  `run_simulation` reads a config YAML; `navigation` reads constants in `config.py`
  (no CLI).

Therefore "preserve existing interfaces" = call the entry points exactly as they are.
The platform's job is **orchestration + per-experiment artifact snapshotting + UI**,
not re-plumbing the science.

### Decisions locked during brainstorming

- **Architecture:** FastAPI + light (no-build) JS frontend.
- **Module execution:** subprocess, calling the existing CLI entry points.
- **Scope:** MVP vertical slice first; expand in later specs.

---

## 2. Architecture

### Code location
- New top-level package `webplatform/` (name `platform` avoided — shadows stdlib).
- Existing module packages are **never modified**.
- Per-experiment artifact store: `webplatform/store/<experiment_id>/<stage_key>/…`.
- Registry DB: `webplatform/platform.db` (SQLite).

### Stack
- Backend: **FastAPI + uvicorn**.
- Registry: **SQLite** (`sqlite3` or SQLModel).
- Module execution: `asyncio.create_subprocess_exec`.
- Live logs: **WebSocket** streaming stdout/stderr.
- Frontend: **no-build** — vanilla JS + `fetch` + WebSocket + one CSS file, served as
  static files by FastAPI. No Node toolchain.

### Execution & isolation model (chosen: serialized + post-stage snapshot)
Because modules write to *fixed, shared* `outputs/` dirs, two concurrent experiments
would clobber each other. Chosen approach:

- **Single-worker job queue** — one experiment runs at a time (sufficient for a
  single-researcher tool).
- Each stage's subprocess runs against the modules' **canonical paths**; on exit 0 the
  runner **copies the stage's declared output globs** into
  `store/<exp_id>/<stage_key>/` and registers them as artifacts with provenance.
- Snapshot policy: always copy figures / metrics / reports / summaries; large raw
  frame dumps copied optionally (configurable) to bound disk use.
- Snapshot writes are staged to a temp dir then renamed (atomic-ish).

Rejected alternatives: per-run workspace copies / env output overrides (would require
editing modules); symlink/hardlink (fragile Windows perms, murky provenance once
canonical outputs are overwritten by the next run).

---

## 3. Backend data model & adapters

### SQLite schema
- `dataset(id, name, kind, root_path, readonly, manifest_path, meta_json, created_at)`
- `pipeline(id, name, description, spec_json, builtin)` — `spec_json` = ordered list of
  stage keys.
- `experiment(id, name, dataset_id, pipeline_id, params_json, status, created_at,
  started_at, finished_at)` — status ∈ {queued, running, done, failed, stopped}.
- `stage_run(id, experiment_id, stage_key, argv, cwd, status, exit_code, started_at,
  finished_at, log_path)`.
- `artifact(id, experiment_id, stage_run_id, type, rel_path, store_path, mime,
  meta_json, created_at)` — `type ∈ {image, figure, table, report, data, log}`.

### Module-adapter pattern (the integration seam)
One declarative adapter per stage:
```
key, title, stage_no
build_argv(params, dataset) -> [argv]      # only params the CLI/config actually supports
cwd, env                                   # e.g. PROJECT_ROOT, PYTHONPATH
config_writer(params) -> path | None       # for YAML-driven modules (sim, draco)
output_globs: [(glob, artifact_type)]      # snapshotted from the package outputs/ on exit 0
expects_inputs: [canonical paths]          # validated before run; fail-fast w/ clear error
```

### MVP adapters (wrapping existing entry points verbatim)
| Stage key | Wraps | Params exposed (MVP) |
|---|---|---|
| `data_index` | platform-internal (no subprocess) | dataset root, sample size |
| `simulation` | `scripts/run_simulation.py` (+ `dart_sim_vs_real.py`) | sim config YAML (generated) |
| `e2e_core` | `python -m dart_e2e.run` | `--limit` |
| `tracking` | `python tracking/run_all.py` | (built-in sweeps) |
| `nav_od` | `python -m navigation.run` | (reads `config.py`; none in MVP) |
| `evaluation` | `eval_compare.py` + small aggregator | inputs from upstream |

Built-in pipeline **"Full E2E (DART terminal)"** = `[data_index → e2e_core → nav_od →
evaluation]`. Each stage is **also runnable independently** from the same Run screen.

**Caveat (honest limitation):** `dart_e2e`'s CLI is monolithic — one command does
cal→detect→track→centroid. MVP cannot expose those as four *separately parameterized*
sub-stages without modifying the module; splitting it is a later enhancement. The
platform still records each as a distinct artifact group.

### REST + WebSocket API
```
GET  /api/datasets                 POST /api/datasets:reindex
GET  /api/pipelines                GET  /api/stages            (adapter catalog)
POST /api/experiments              (create + enqueue)
GET  /api/experiments[/{id}]       POST /api/experiments/{id}:stop
GET  /api/experiments/{id}/artifacts
GET  /api/artifacts/{id}           (serve file: png/csv/json/md)
WS   /ws/experiments/{id}/logs
```

---

## 4. Frontend (left-rail shell)

No-build static frontend, left-rail navigation shell. **MVP pages:**

1. **Datasets** — table (kind, root, frame count, read-only flag) + "Reindex" button;
   click → metadata panel (manifest preview, sample thumbnails from
   `output/term269_sample100/`).
2. **Run / Experiments** — the Run & Monitor screen: pick dataset + pipeline (or a
   single stage) + params → Run → live stage chips, docked WebSocket log console,
   artifacts appearing live. Plus a list of past experiments with status.
3. **Experiment detail / Results browser** — per-stage artifact gallery: images,
   figures, CSV tables (sortable HTML), Markdown reports, JSON summaries, download
   buttons, provenance (argv that produced each).
4. **Logs** — full scrollback for a selected experiment/stage (persisted `log_path`).

### MVP visualizations
Science modules already emit publication-quality PNGs/CSVs, so MVP mostly **displays
and arranges** them rather than re-plotting:
- **Image comparison view** — side-by-side raw / official / processed / simulated with
  a slider. *(The one bespoke viz we build now — no module produces it.)*
- **Detection/tracking overlays** — display module-generated annotated frames + frame
  stepper.
- **Plot gallery** — residuals, error curves, SNR/SSIM, runtime, OD error: served as
  module PNGs, grouped by stage.
- **Summary stat tables** — module metric CSVs rendered as sortable on-page tables.

Native interactive charting (Plotly re-render from raw CSVs) is **deferred** to a later
spec.

---

## 5. Scope boundary

**In scope (MVP):**
- `webplatform/` FastAPI backend: dataset registry, pipeline/adapter catalog,
  single-worker job queue, subprocess runner with post-stage snapshot, SQLite registry,
  WebSocket log streaming, artifact serving.
- 6 adapters + "Full E2E (DART terminal)" pipeline; every stage independently runnable.
- 4 frontend pages + image-comparison slider.
- Auto artifact passing (modules chain via canonical paths; platform snapshots per
  experiment).

**Out of scope (later specs):**
- Native interactive Plotly charts.
- Splitting `dart_e2e` into separately-parameterized sub-stages.
- Full per-module parameter studios / simulation "scene studio".
- Auth / multi-user / parallel runs.
- Generated PDF technical report (MVP collects existing `.md`/`.docx`/`.tex` reports as
  artifacts).

---

## 6. Error handling

- A stage subprocess exiting non-zero → mark that `stage_run` failed, **halt** the
  pipeline, surface the captured stderr tail in the UI, leave prior artifacts intact
  (re-runnable / resumable).
- Missing expected inputs (e.g. `E:\Datasets\DART` not mounted) → **fail fast** with a
  clear message before spawning the subprocess.
- Snapshot copies staged to a temp dir then renamed.

---

## 7. Testing & verification

**Testing (pytest):**
- A **fake "echo" adapter** (trivial script writing known files) exercises the full
  queue → runner → snapshot → registry → API → WebSocket path **without running the
  heavy science**.
- Adapter `build_argv` / `config_writer` tested in isolation.
- Lightweight frontend smoke check.

**Verification constraint (flagged):** `AGENTS.md` forbids running experiments via
PowerShell and mandates the `node_repl` MCP → `cmd.exe /d /c` path; that MCP is not
exposed in this session. So during build, verification targets the **platform** (tests
+ launching FastAPI + driving the API with the fake adapter), which does not require
running the real DART science. Triggering a *real* end-to-end run against
`E:\Datasets\DART` for final validation needs either that MCP or explicit user
go-ahead — to be surfaced at the verification step, not run silently.

---

## 8. Open / deferred items
- Git is **not** initialized in this workspace; committing the spec/design is skipped
  unless the user initializes a repo.
- Disk-budget tuning for raw-frame snapshotting (default: skip large raw dumps, keep
  figures/metrics/reports) — confirm during implementation.
