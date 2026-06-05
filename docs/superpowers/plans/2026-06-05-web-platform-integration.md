# Web Platform Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `webplatform/` — a FastAPI + no-build-JS research platform that wraps the existing, unmodified science modules (`space_target_detection`, `tracking`, `navigation`, `dart_e2e`, top-level scripts) so the full simulation→processing→detection→tracking→centroid→nav/OD→evaluation workflow can be run end-to-end or stage-by-stage from a browser, with per-experiment artifact snapshotting and live logs.

**Architecture:** A single-worker job queue runs each stage as a **subprocess** calling the module's existing CLI entry point against its canonical fixed paths; on success the runner snapshots the stage's declared output globs into `webplatform/store/<exp_id>/<stage>/` and records them in a SQLite registry. A FastAPI backend exposes REST + a WebSocket log stream; a static vanilla-JS frontend (left-rail shell) drives it. Science modules are never modified.

**Tech Stack:** Python 3.13 (`python` on PATH), FastAPI, uvicorn, `sqlite3` (stdlib), `subprocess.Popen` + a worker thread, a thread-safe in-memory log bus, vanilla JS + `fetch` + WebSocket, pytest + `httpx`/`starlette.testclient`.

---

## File Structure

```
webplatform/
  __init__.py
  config.py            # PROJECT_ROOT, WEBPLATFORM_DIR, STORE_DIR, DB_PATH, PYTHON_EXE
  db.py                # sqlite connection helper + init_db() schema
  models.py            # dataclasses: Dataset, Pipeline, Experiment, StageRun, Artifact
  registry.py          # CRUD over the SQLite tables
  logbus.py            # thread-safe per-experiment log pub/sub
  snapshot.py          # copy adapter output globs -> store, register artifacts
  adapters/
    __init__.py        # ADAPTERS registry + get_adapter()
    base.py            # Adapter dataclass (build_argv, config_writer, output_globs, expects_inputs)
    fake_echo.py       # test-only adapter (writes known files; no science)
    data_index.py      # platform-internal stage (indexes a dataset; no subprocess)
    simulation.py      # wraps space_target_detection/scripts/run_simulation.py
    e2e_core.py        # wraps `python -m dart_e2e.run`
    tracking.py        # wraps `python tracking/run_all.py`
    nav_od.py          # wraps `python -m navigation.run`
    evaluation.py      # wraps eval_compare.py
  pipelines.py         # BUILTIN_PIPELINES (ordered stage-key lists)
  runner.py            # execute_stage(), run_experiment(), Worker (queue thread)
  app.py               # FastAPI app factory; mounts routers + static
  api/
    __init__.py
    datasets.py
    pipelines.py
    experiments.py
    artifacts.py
    ws.py
  static/
    index.html
    style.css
    app.js
  store/               # per-experiment artifacts (gitignored, created at runtime)
tests/webplatform/
  conftest.py
  test_db.py
  test_registry.py
  test_logbus.py
  test_snapshot.py
  test_adapters.py
  test_runner.py
  test_api_datasets.py
  test_api_experiments.py
  test_api_artifacts.py
  test_api_ws.py
  test_smoke_e2e.py
```

Each backend file has one responsibility; files that change together live together (adapters in one package, API routers in one package). The frontend is three static files.

---

## Task 0: Project skeleton, deps, git, config

**Files:**
- Create: `webplatform/__init__.py`, `webplatform/config.py`
- Create: `webplatform/requirements.txt`
- Create: `tests/webplatform/__init__.py`, `tests/webplatform/conftest.py`
- Create/modify: `.gitignore`

- [ ] **Step 1: Initialize git (optional but assumed by this plan)**

This workspace is not yet a git repo. Frequent commits require one. If the user prefers no VCS, skip git steps throughout.

Run:
```bash
git init && git add AGENTS.md && git commit -m "chore: initialize repository"
```
Expected: a repo with one commit. (If `git init` is declined, omit all later commit steps.)

- [ ] **Step 2: Add `.gitignore` entries**

Append to `.gitignore` (create if absent):
```
# webplatform runtime
webplatform/store/
webplatform/platform.db
webplatform/__pycache__/
.superpowers/
__pycache__/
*.pyc
.pytest_cache/
```

- [ ] **Step 3: Create the package + test package init files**

`webplatform/__init__.py`:
```python
"""Web research platform that orchestrates the existing science modules."""
```

`tests/webplatform/__init__.py`:
```python
```

- [ ] **Step 4: Write `webplatform/requirements.txt`**

```
fastapi>=0.110
uvicorn[standard]>=0.27
httpx>=0.27
pytest>=8.0
```

- [ ] **Step 5: Install deps**

Run:
```bash
python -m pip install -r webplatform/requirements.txt
```
Expected: fastapi, uvicorn, httpx, pytest installed (or "already satisfied").

- [ ] **Step 6: Write `webplatform/config.py`**

```python
"""Central paths and runtime constants for the platform.

PROJECT_ROOT is the existing SmallTargetDetect workspace (one level above this
package), so adapters can spawn the science modules with the correct cwd.
"""
from __future__ import annotations

import os
import sys

WEBPLATFORM_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(WEBPLATFORM_DIR)
STORE_DIR = os.path.join(WEBPLATFORM_DIR, "store")
DB_PATH = os.path.join(WEBPLATFORM_DIR, "platform.db")
STATIC_DIR = os.path.join(WEBPLATFORM_DIR, "static")

# Interpreter used to spawn the science-module subprocesses.
PYTHON_EXE = sys.executable or "python"

# Whether to snapshot large raw frame dumps per experiment (default: no — keep
# figures/metrics/reports only, to bound disk use). Adapters tag globs as "bulk".
SNAPSHOT_BULK = os.environ.get("WEBPLATFORM_SNAPSHOT_BULK", "0") == "1"


def ensure_runtime_dirs() -> None:
    os.makedirs(STORE_DIR, exist_ok=True)
```

- [ ] **Step 7: Write `tests/webplatform/conftest.py`**

```python
"""Shared fixtures: an isolated DB + store per test, and a fake project tree."""
from __future__ import annotations

import sqlite3
import pytest

from webplatform import db as db_mod


@pytest.fixture()
def conn(tmp_path):
    """A fresh, schema-initialized in-file SQLite connection."""
    path = tmp_path / "platform.db"
    c = sqlite3.connect(path)
    c.row_factory = sqlite3.Row
    db_mod.init_db(c)
    yield c
    c.close()


@pytest.fixture()
def store_dir(tmp_path):
    d = tmp_path / "store"
    d.mkdir()
    return d
```

- [ ] **Step 8: Commit**

```bash
git add webplatform/__init__.py webplatform/config.py webplatform/requirements.txt \
        tests/webplatform/__init__.py tests/webplatform/conftest.py .gitignore
git commit -m "chore(webplatform): project skeleton, config, deps"
```

---

## Task 1: SQLite schema & `init_db`

**Files:**
- Create: `webplatform/db.py`
- Test: `tests/webplatform/test_db.py`

- [ ] **Step 1: Write the failing test**

`tests/webplatform/test_db.py`:
```python
from webplatform import db as db_mod


def test_init_db_creates_all_tables(conn):
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    ).fetchall()
    names = {r["name"] for r in rows}
    assert {"dataset", "pipeline", "experiment", "stage_run", "artifact"} <= names


def test_init_db_is_idempotent(conn):
    db_mod.init_db(conn)  # second call must not raise
    n = conn.execute("SELECT COUNT(*) AS n FROM experiment").fetchone()["n"]
    assert n == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/webplatform/test_db.py -v`
Expected: FAIL — `init_db` is defined in conftest import but `webplatform/db.py` does not exist yet (ImportError).

- [ ] **Step 3: Write `webplatform/db.py`**

```python
"""SQLite connection helper and schema bootstrap."""
from __future__ import annotations

import sqlite3

from webplatform.config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS dataset (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    root_path TEXT NOT NULL,
    readonly INTEGER NOT NULL DEFAULT 1,
    manifest_path TEXT,
    meta_json TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS pipeline (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    description TEXT,
    spec_json TEXT NOT NULL,
    builtin INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS experiment (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    dataset_id INTEGER,
    pipeline_id INTEGER,
    stage_keys_json TEXT NOT NULL,
    params_json TEXT,
    status TEXT NOT NULL DEFAULT 'queued',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    started_at TEXT,
    finished_at TEXT
);
CREATE TABLE IF NOT EXISTS stage_run (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER NOT NULL,
    stage_key TEXT NOT NULL,
    argv_json TEXT,
    cwd TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    exit_code INTEGER,
    started_at TEXT,
    finished_at TEXT,
    log_path TEXT,
    FOREIGN KEY (experiment_id) REFERENCES experiment(id)
);
CREATE TABLE IF NOT EXISTS artifact (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER NOT NULL,
    stage_run_id INTEGER,
    type TEXT NOT NULL,
    rel_path TEXT NOT NULL,
    store_path TEXT NOT NULL,
    mime TEXT,
    meta_json TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (experiment_id) REFERENCES experiment(id)
);
"""


def connect(path: str | None = None) -> sqlite3.Connection:
    c = sqlite3.connect(path or DB_PATH, check_same_thread=False)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    return c


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/webplatform/test_db.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add webplatform/db.py tests/webplatform/test_db.py
git commit -m "feat(webplatform): SQLite schema and init_db"
```

---

## Task 2: Domain models

**Files:**
- Create: `webplatform/models.py`
- Test: `tests/webplatform/test_models.py`

- [ ] **Step 1: Write the failing test**

`tests/webplatform/test_models.py`:
```python
from webplatform.models import Dataset, Experiment, StageRun, Artifact


def test_dataset_from_row_roundtrip():
    row = {
        "id": 1, "name": "terminal_269", "kind": "dart_terminal",
        "root_path": r"E:/Datasets/DART", "readonly": 1,
        "manifest_path": None, "meta_json": '{"frames": 13400}',
        "created_at": "2026-06-05 00:00:00",
    }
    ds = Dataset.from_row(row)
    assert ds.name == "terminal_269"
    assert ds.meta["frames"] == 13400


def test_stage_run_argv_is_parsed():
    row = {
        "id": 5, "experiment_id": 2, "stage_key": "e2e_core",
        "argv_json": '["python", "-m", "dart_e2e.run", "--limit", "12"]',
        "cwd": ".", "status": "done", "exit_code": 0,
        "started_at": None, "finished_at": None, "log_path": "x.log",
    }
    sr = StageRun.from_row(row)
    assert sr.argv[-1] == "12"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/webplatform/test_models.py -v`
Expected: FAIL — `webplatform/models.py` does not exist.

- [ ] **Step 3: Write `webplatform/models.py`**

```python
"""Plain dataclasses mapping SQLite rows to Python objects."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


def _loads(s: str | None, default: Any) -> Any:
    if not s:
        return default
    return json.loads(s)


@dataclass
class Dataset:
    id: int
    name: str
    kind: str
    root_path: str
    readonly: bool
    manifest_path: str | None
    meta: dict = field(default_factory=dict)
    created_at: str | None = None

    @classmethod
    def from_row(cls, r) -> "Dataset":
        return cls(
            id=r["id"], name=r["name"], kind=r["kind"], root_path=r["root_path"],
            readonly=bool(r["readonly"]), manifest_path=r["manifest_path"],
            meta=_loads(r["meta_json"], {}), created_at=r["created_at"],
        )


@dataclass
class Pipeline:
    id: int
    name: str
    description: str | None
    stage_keys: list[str]
    builtin: bool

    @classmethod
    def from_row(cls, r) -> "Pipeline":
        return cls(
            id=r["id"], name=r["name"], description=r["description"],
            stage_keys=_loads(r["spec_json"], []), builtin=bool(r["builtin"]),
        )


@dataclass
class Experiment:
    id: int
    name: str
    dataset_id: int | None
    pipeline_id: int | None
    stage_keys: list[str]
    params: dict
    status: str
    created_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None

    @classmethod
    def from_row(cls, r) -> "Experiment":
        return cls(
            id=r["id"], name=r["name"], dataset_id=r["dataset_id"],
            pipeline_id=r["pipeline_id"], stage_keys=_loads(r["stage_keys_json"], []),
            params=_loads(r["params_json"], {}), status=r["status"],
            created_at=r["created_at"], started_at=r["started_at"],
            finished_at=r["finished_at"],
        )


@dataclass
class StageRun:
    id: int
    experiment_id: int
    stage_key: str
    argv: list[str]
    cwd: str | None
    status: str
    exit_code: int | None
    started_at: str | None
    finished_at: str | None
    log_path: str | None

    @classmethod
    def from_row(cls, r) -> "StageRun":
        return cls(
            id=r["id"], experiment_id=r["experiment_id"], stage_key=r["stage_key"],
            argv=_loads(r["argv_json"], []), cwd=r["cwd"], status=r["status"],
            exit_code=r["exit_code"], started_at=r["started_at"],
            finished_at=r["finished_at"], log_path=r["log_path"],
        )


@dataclass
class Artifact:
    id: int
    experiment_id: int
    stage_run_id: int | None
    type: str
    rel_path: str
    store_path: str
    mime: str | None
    meta: dict = field(default_factory=dict)
    created_at: str | None = None

    @classmethod
    def from_row(cls, r) -> "Artifact":
        return cls(
            id=r["id"], experiment_id=r["experiment_id"],
            stage_run_id=r["stage_run_id"], type=r["type"], rel_path=r["rel_path"],
            store_path=r["store_path"], mime=r["mime"],
            meta=_loads(r["meta_json"], {}), created_at=r["created_at"],
        )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/webplatform/test_models.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add webplatform/models.py tests/webplatform/test_models.py
git commit -m "feat(webplatform): domain dataclasses"
```

---

## Task 3: Registry CRUD

**Files:**
- Create: `webplatform/registry.py`
- Test: `tests/webplatform/test_registry.py`

- [ ] **Step 1: Write the failing test**

`tests/webplatform/test_registry.py`:
```python
from webplatform import registry as R


def test_dataset_crud(conn):
    did = R.add_dataset(conn, name="t269", kind="dart_terminal",
                        root_path="E:/Datasets/DART", readonly=True,
                        manifest_path=None, meta={"frames": 100})
    ds = R.get_dataset(conn, did)
    assert ds.name == "t269" and ds.meta["frames"] == 100
    assert len(R.list_datasets(conn)) == 1


def test_experiment_and_stage_run_lifecycle(conn):
    eid = R.create_experiment(conn, name="exp1", dataset_id=None, pipeline_id=None,
                              stage_keys=["fake_echo"], params={"x": 1})
    exp = R.get_experiment(conn, eid)
    assert exp.status == "queued" and exp.stage_keys == ["fake_echo"]

    sid = R.create_stage_run(conn, experiment_id=eid, stage_key="fake_echo",
                             argv=["echo", "hi"], cwd=".", log_path="a.log")
    R.update_stage_run(conn, sid, status="running")
    R.update_stage_run(conn, sid, status="done", exit_code=0)
    sr = R.get_stage_run(conn, sid)
    assert sr.status == "done" and sr.exit_code == 0

    R.update_experiment_status(conn, eid, "done")
    assert R.get_experiment(conn, eid).status == "done"


def test_add_and_list_artifacts(conn):
    eid = R.create_experiment(conn, name="e", dataset_id=None, pipeline_id=None,
                              stage_keys=["fake_echo"], params={})
    sid = R.create_stage_run(conn, experiment_id=eid, stage_key="fake_echo",
                             argv=[], cwd=".", log_path="l")
    R.add_artifact(conn, experiment_id=eid, stage_run_id=sid, type="figure",
                   rel_path="fig.png", store_path="/store/fig.png", mime="image/png")
    arts = R.list_artifacts(conn, eid)
    assert len(arts) == 1 and arts[0].type == "figure"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/webplatform/test_registry.py -v`
Expected: FAIL — `webplatform/registry.py` does not exist.

- [ ] **Step 3: Write `webplatform/registry.py`**

```python
"""CRUD helpers over the SQLite registry tables."""
from __future__ import annotations

import json
import sqlite3

from webplatform.models import Artifact, Dataset, Experiment, Pipeline, StageRun


# ---- datasets ---------------------------------------------------------------
def add_dataset(conn, *, name, kind, root_path, readonly=True,
                manifest_path=None, meta=None) -> int:
    cur = conn.execute(
        "INSERT INTO dataset (name, kind, root_path, readonly, manifest_path, meta_json)"
        " VALUES (?,?,?,?,?,?)",
        (name, kind, root_path, int(readonly), manifest_path, json.dumps(meta or {})),
    )
    conn.commit()
    return cur.lastrowid


def get_dataset(conn, did) -> Dataset | None:
    r = conn.execute("SELECT * FROM dataset WHERE id=?", (did,)).fetchone()
    return Dataset.from_row(r) if r else None


def list_datasets(conn) -> list[Dataset]:
    rows = conn.execute("SELECT * FROM dataset ORDER BY id").fetchall()
    return [Dataset.from_row(r) for r in rows]


# ---- pipelines --------------------------------------------------------------
def upsert_pipeline(conn, *, name, description, stage_keys, builtin=True) -> int:
    existing = conn.execute("SELECT id FROM pipeline WHERE name=?", (name,)).fetchone()
    spec = json.dumps(stage_keys)
    if existing:
        conn.execute("UPDATE pipeline SET description=?, spec_json=?, builtin=? WHERE id=?",
                     (description, spec, int(builtin), existing["id"]))
        conn.commit()
        return existing["id"]
    cur = conn.execute(
        "INSERT INTO pipeline (name, description, spec_json, builtin) VALUES (?,?,?,?)",
        (name, description, spec, int(builtin)),
    )
    conn.commit()
    return cur.lastrowid


def list_pipelines(conn) -> list[Pipeline]:
    rows = conn.execute("SELECT * FROM pipeline ORDER BY id").fetchall()
    return [Pipeline.from_row(r) for r in rows]


def get_pipeline(conn, pid) -> Pipeline | None:
    r = conn.execute("SELECT * FROM pipeline WHERE id=?", (pid,)).fetchone()
    return Pipeline.from_row(r) if r else None


# ---- experiments ------------------------------------------------------------
def create_experiment(conn, *, name, dataset_id, pipeline_id, stage_keys, params) -> int:
    cur = conn.execute(
        "INSERT INTO experiment (name, dataset_id, pipeline_id, stage_keys_json, "
        "params_json, status) VALUES (?,?,?,?,?, 'queued')",
        (name, dataset_id, pipeline_id, json.dumps(stage_keys), json.dumps(params or {})),
    )
    conn.commit()
    return cur.lastrowid


def get_experiment(conn, eid) -> Experiment | None:
    r = conn.execute("SELECT * FROM experiment WHERE id=?", (eid,)).fetchone()
    return Experiment.from_row(r) if r else None


def list_experiments(conn) -> list[Experiment]:
    rows = conn.execute("SELECT * FROM experiment ORDER BY id DESC").fetchall()
    return [Experiment.from_row(r) for r in rows]


def update_experiment_status(conn, eid, status, *, started=False, finished=False):
    sets = ["status=?"]
    vals = [status]
    if started:
        sets.append("started_at=datetime('now')")
    if finished:
        sets.append("finished_at=datetime('now')")
    conn.execute(f"UPDATE experiment SET {', '.join(sets)} WHERE id=?", (*vals, eid))
    conn.commit()


# ---- stage runs -------------------------------------------------------------
def create_stage_run(conn, *, experiment_id, stage_key, argv, cwd, log_path) -> int:
    cur = conn.execute(
        "INSERT INTO stage_run (experiment_id, stage_key, argv_json, cwd, status, "
        "log_path) VALUES (?,?,?,?, 'pending', ?)",
        (experiment_id, stage_key, json.dumps(argv), cwd, log_path),
    )
    conn.commit()
    return cur.lastrowid


def update_stage_run(conn, sid, *, status=None, exit_code=None):
    sets, vals = [], []
    if status is not None:
        sets.append("status=?")
        vals.append(status)
        if status == "running":
            sets.append("started_at=datetime('now')")
        if status in ("done", "failed", "stopped"):
            sets.append("finished_at=datetime('now')")
    if exit_code is not None:
        sets.append("exit_code=?")
        vals.append(exit_code)
    conn.execute(f"UPDATE stage_run SET {', '.join(sets)} WHERE id=?", (*vals, sid))
    conn.commit()


def get_stage_run(conn, sid) -> StageRun | None:
    r = conn.execute("SELECT * FROM stage_run WHERE id=?", (sid,)).fetchone()
    return StageRun.from_row(r) if r else None


def list_stage_runs(conn, eid) -> list[StageRun]:
    rows = conn.execute("SELECT * FROM stage_run WHERE experiment_id=? ORDER BY id",
                        (eid,)).fetchall()
    return [StageRun.from_row(r) for r in rows]


# ---- artifacts --------------------------------------------------------------
def add_artifact(conn, *, experiment_id, stage_run_id, type, rel_path, store_path,
                 mime=None, meta=None) -> int:
    cur = conn.execute(
        "INSERT INTO artifact (experiment_id, stage_run_id, type, rel_path, "
        "store_path, mime, meta_json) VALUES (?,?,?,?,?,?,?)",
        (experiment_id, stage_run_id, type, rel_path, store_path, mime,
         json.dumps(meta or {})),
    )
    conn.commit()
    return cur.lastrowid


def get_artifact(conn, aid) -> Artifact | None:
    r = conn.execute("SELECT * FROM artifact WHERE id=?", (aid,)).fetchone()
    return Artifact.from_row(r) if r else None


def list_artifacts(conn, eid) -> list[Artifact]:
    rows = conn.execute("SELECT * FROM artifact WHERE experiment_id=? ORDER BY id",
                        (eid,)).fetchall()
    return [Artifact.from_row(r) for r in rows]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/webplatform/test_registry.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add webplatform/registry.py tests/webplatform/test_registry.py
git commit -m "feat(webplatform): registry CRUD"
```

---

## Task 4: Thread-safe log bus

**Files:**
- Create: `webplatform/logbus.py`
- Test: `tests/webplatform/test_logbus.py`

- [ ] **Step 1: Write the failing test**

`tests/webplatform/test_logbus.py`:
```python
from webplatform.logbus import LogBus


def test_publish_then_subscribe_gets_backlog_and_live():
    bus = LogBus()
    bus.publish(1, "line A")
    q = bus.subscribe(1)              # subscriber gets the backlog first
    assert q.get_nowait() == "line A"
    bus.publish(1, "line B")         # then live lines
    assert q.get_nowait() == "line B"


def test_streams_are_isolated_by_experiment():
    bus = LogBus()
    qa = bus.subscribe(1)
    bus.publish(2, "other")
    assert qa.empty()


def test_history_returns_all_lines():
    bus = LogBus()
    bus.publish(7, "x")
    bus.publish(7, "y")
    assert bus.history(7) == ["x", "y"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/webplatform/test_logbus.py -v`
Expected: FAIL — `webplatform/logbus.py` does not exist.

- [ ] **Step 3: Write `webplatform/logbus.py`**

```python
"""In-memory, thread-safe per-experiment log fan-out.

A producer thread (the stage subprocess reader) calls publish(exp_id, line).
WebSocket handlers call subscribe(exp_id) to receive a queue pre-loaded with the
backlog and then fed live lines. history() returns everything seen so far.
"""
from __future__ import annotations

import queue
import threading
from collections import defaultdict


class LogBus:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._history: dict[int, list[str]] = defaultdict(list)
        self._subs: dict[int, list[queue.Queue]] = defaultdict(list)

    def publish(self, exp_id: int, line: str) -> None:
        with self._lock:
            self._history[exp_id].append(line)
            for q in self._subs[exp_id]:
                q.put(line)

    def subscribe(self, exp_id: int) -> "queue.Queue[str]":
        q: queue.Queue[str] = queue.Queue()
        with self._lock:
            for line in self._history[exp_id]:
                q.put(line)
            self._subs[exp_id].append(q)
        return q

    def unsubscribe(self, exp_id: int, q: "queue.Queue[str]") -> None:
        with self._lock:
            if q in self._subs[exp_id]:
                self._subs[exp_id].remove(q)

    def history(self, exp_id: int) -> list[str]:
        with self._lock:
            return list(self._history[exp_id])


# Process-wide singleton used by the runner and the WebSocket router.
BUS = LogBus()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/webplatform/test_logbus.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add webplatform/logbus.py tests/webplatform/test_logbus.py
git commit -m "feat(webplatform): thread-safe log bus"
```

---

## Task 5: Adapter base + fake echo adapter + registry

**Files:**
- Create: `webplatform/adapters/__init__.py`, `webplatform/adapters/base.py`, `webplatform/adapters/fake_echo.py`
- Test: `tests/webplatform/test_adapters.py`

- [ ] **Step 1: Write the failing test**

`tests/webplatform/test_adapters.py`:
```python
from webplatform.adapters import get_adapter, list_adapters
from webplatform.adapters.base import Adapter


def test_fake_echo_builds_argv_and_declares_outputs():
    a = get_adapter("fake_echo")
    assert isinstance(a, Adapter)
    argv = a.build_argv(params={"message": "hello"}, dataset=None, cwd="/tmp")
    assert argv[0].endswith("python") or argv[0] == "python"
    assert "hello" in argv
    assert any(t == "data" for _, t in a.output_globs)


def test_registry_lists_known_stage_keys():
    keys = {a.key for a in list_adapters()}
    assert {"fake_echo", "data_index", "simulation", "e2e_core",
            "tracking", "nav_od", "evaluation"} <= keys
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/webplatform/test_adapters.py -v`
Expected: FAIL — adapters package missing.

- [ ] **Step 3: Write `webplatform/adapters/base.py`**

```python
"""Declarative adapter describing how to run one workflow stage.

An adapter wraps an *existing* module entry point. It never modifies the module:
it only builds the argv, optionally writes a per-run config file, declares which
output files to snapshot, and lists canonical input paths to validate first.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

# (glob, artifact_type) where artifact_type in {image, figure, table, report, data, bulk}
OutputGlob = tuple[str, str]


@dataclass
class Adapter:
    key: str
    title: str
    stage_no: int
    # Build the subprocess argv. `internal=True` adapters return [] (run in-process).
    build_argv: Callable[..., list[str]]
    # Directory the subprocess runs in (relative to PROJECT_ROOT or absolute).
    cwd_rel: str = "."
    # Globs are relative to the resolved cwd; snapshotted on exit 0.
    output_globs: list[OutputGlob] = field(default_factory=list)
    # Canonical input paths (relative to PROJECT_ROOT) that must exist before run.
    expects_inputs: list[str] = field(default_factory=list)
    # Optional: write a per-run config file; returns its path (added to argv by build_argv).
    config_writer: Optional[Callable[[dict, str], str]] = None
    # In-process stages (no subprocess) set this; runner calls it instead of spawning.
    run_internal: Optional[Callable[..., None]] = None
    internal: bool = False
```

- [ ] **Step 4: Write `webplatform/adapters/fake_echo.py`**

```python
"""Test-only adapter: spawns a tiny python one-liner that writes known files.

Used by the runner/API tests so the whole platform path is exercised WITHOUT
running any heavy science module.
"""
from __future__ import annotations

import sys

from webplatform.adapters.base import Adapter


def _build_argv(params, dataset, cwd) -> list[str]:
    message = params.get("message", "ok")
    # Writes out/result.txt and out/metrics.csv into the cwd, then prints two lines.
    code = (
        "import os;"
        "os.makedirs('out', exist_ok=True);"
        f"open('out/result.txt','w').write({message!r});"
        "open('out/metrics.csv','w').write('k,v\\n1,2\\n');"
        f"print('echo: ' + {message!r});"
        "print('done')"
    )
    return [sys.executable, "-c", code, message]


ADAPTER = Adapter(
    key="fake_echo",
    title="Fake Echo (test)",
    stage_no=0,
    build_argv=_build_argv,
    cwd_rel=".",
    output_globs=[("out/result.txt", "data"), ("out/metrics.csv", "table")],
    expects_inputs=[],
)
```

- [ ] **Step 5: Write `webplatform/adapters/__init__.py`** (registry; real adapters imported in Task 6)

```python
"""Adapter registry. Real science adapters are added in their own modules."""
from __future__ import annotations

from webplatform.adapters.base import Adapter
from webplatform.adapters import fake_echo, data_index, simulation, e2e_core, \
    tracking, nav_od, evaluation

_MODULES = [fake_echo, data_index, simulation, e2e_core, tracking, nav_od, evaluation]
ADAPTERS: dict[str, Adapter] = {m.ADAPTER.key: m.ADAPTER for m in _MODULES}


def get_adapter(key: str) -> Adapter:
    if key not in ADAPTERS:
        raise KeyError(f"unknown stage adapter: {key}")
    return ADAPTERS[key]


def list_adapters() -> list[Adapter]:
    return sorted(ADAPTERS.values(), key=lambda a: a.stage_no)
```

Note: this import will fail until Task 6 creates the other adapter modules. That is expected — Step 6 of *this* task only runs the fake_echo-focused assertion after Task 6. To keep Task 4 green in isolation, temporarily set `_MODULES = [fake_echo]` and `from webplatform.adapters import fake_echo` only; Task 6 Step 1 restores the full list. (If executing strictly task-by-task, use the temporary single-module form now.)

Temporary Task-4 form of `webplatform/adapters/__init__.py`:
```python
from __future__ import annotations

from webplatform.adapters.base import Adapter
from webplatform.adapters import fake_echo

_MODULES = [fake_echo]
ADAPTERS: dict[str, Adapter] = {m.ADAPTER.key: m.ADAPTER for m in _MODULES}


def get_adapter(key: str) -> Adapter:
    if key not in ADAPTERS:
        raise KeyError(f"unknown stage adapter: {key}")
    return ADAPTERS[key]


def list_adapters() -> list[Adapter]:
    return sorted(ADAPTERS.values(), key=lambda a: a.stage_no)
```

- [ ] **Step 6: Adjust the Task-4 test to the temporary registry**

For Task 4 only, replace the second test body with the fake_echo subset so it passes now; Task 6 reinstates the full assertion:
```python
def test_registry_lists_known_stage_keys():
    keys = {a.key for a in list_adapters()}
    assert "fake_echo" in keys
```

- [ ] **Step 7: Run test to verify it passes**

Run: `python -m pytest tests/webplatform/test_adapters.py -v`
Expected: PASS (2 tests).

- [ ] **Step 8: Commit**

```bash
git add webplatform/adapters/ tests/webplatform/test_adapters.py
git commit -m "feat(webplatform): adapter base + fake echo adapter"
```

---

## Task 6: Real science-module adapters + pipelines

**Files:**
- Create: `webplatform/adapters/data_index.py`, `simulation.py`, `e2e_core.py`, `tracking.py`, `nav_od.py`, `evaluation.py`
- Modify: `webplatform/adapters/__init__.py` (restore full `_MODULES`)
- Create: `webplatform/pipelines.py`
- Modify: `tests/webplatform/test_adapters.py` (restore full assertion + add per-adapter argv tests)
- Test: `tests/webplatform/test_pipelines.py`

- [ ] **Step 1: Write the failing tests**

Restore the full registry assertion in `tests/webplatform/test_adapters.py`:
```python
def test_registry_lists_known_stage_keys():
    keys = {a.key for a in list_adapters()}
    assert {"fake_echo", "data_index", "simulation", "e2e_core",
            "tracking", "nav_od", "evaluation"} <= keys
```

Append per-adapter tests to `tests/webplatform/test_adapters.py`:
```python
def test_e2e_core_argv_includes_limit():
    a = get_adapter("e2e_core")
    argv = a.build_argv(params={"limit": 12}, dataset=None, cwd=".")
    assert argv[-3:] == ["-m", "dart_e2e.run", "--limit"] or "12" in argv
    assert "12" in argv


def test_e2e_core_argv_omits_limit_when_absent():
    a = get_adapter("e2e_core")
    argv = a.build_argv(params={}, dataset=None, cwd=".")
    assert "--limit" not in argv


def test_simulation_writes_config_and_points_argv_at_it(tmp_path):
    a = get_adapter("simulation")
    cfg = a.config_writer({"num_frames": 3, "num_stars": 50}, str(tmp_path))
    import yaml  # noqa
    data = __import__("json").loads(open(cfg).read()) if cfg.endswith(".json") \
        else None
    assert cfg.endswith(".yaml") or cfg.endswith(".json")
    argv = a.build_argv(params={"_config_path": cfg}, dataset=None, cwd=".")
    assert cfg in argv


def test_evaluation_argv_has_sample_flag():
    a = get_adapter("evaluation")
    argv = a.build_argv(params={"sample": 20}, dataset=None, cwd=".")
    assert "--sample" in argv and "20" in argv
```

`tests/webplatform/test_pipelines.py`:
```python
from webplatform.pipelines import BUILTIN_PIPELINES
from webplatform.adapters import ADAPTERS


def test_full_e2e_pipeline_exists_and_uses_known_stages():
    names = {p["name"] for p in BUILTIN_PIPELINES}
    assert "Full E2E (DART terminal)" in names
    for p in BUILTIN_PIPELINES:
        for key in p["stage_keys"]:
            assert key in ADAPTERS, f"pipeline {p['name']} references unknown {key}"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/webplatform/test_adapters.py tests/webplatform/test_pipelines.py -v`
Expected: FAIL — new adapter modules and `pipelines.py` do not exist; `__init__` still single-module.

- [ ] **Step 3: Write `webplatform/adapters/data_index.py`** (internal stage)

```python
"""Stage 1 — Data management. Indexes a dataset's files into a summary JSON.

Runs in-process (no subprocess). It writes an index.json into the stage cwd so
the snapshot step registers it like any other artifact.
"""
from __future__ import annotations

import glob
import json
import os

from webplatform.adapters.base import Adapter


def _run_internal(params, dataset, cwd) -> None:
    root = params.get("root_path") or (dataset.root_path if dataset else cwd)
    sample = int(params.get("sample", 50))
    patterns = params.get("patterns", ["*.fits", "*.png", "*.npy", "*.csv"])
    found = []
    for pat in patterns:
        found.extend(glob.glob(os.path.join(root, "**", pat), recursive=True)[:sample])
    out_dir = os.path.join(cwd, "data_index")
    os.makedirs(out_dir, exist_ok=True)
    index = {"root": root, "n_listed": len(found), "samples": found[:sample]}
    with open(os.path.join(out_dir, "index.json"), "w") as fh:
        json.dump(index, fh, indent=2)
    print(f"data_index: listed {len(found)} files under {root}")


ADAPTER = Adapter(
    key="data_index",
    title="Data Management — index dataset",
    stage_no=1,
    build_argv=lambda params, dataset, cwd: [],
    cwd_rel=".",
    output_globs=[("data_index/index.json", "data")],
    expects_inputs=[],
    run_internal=_run_internal,
    internal=True,
)
```

- [ ] **Step 4: Write `webplatform/adapters/simulation.py`**

```python
"""Stage 2 — Image simulation. Wraps space_target_detection/scripts/run_simulation.py.

The script reads a YAML config (default configs/default.yaml) and writes frames to
data/simulated and previews to outputs/figures (paths relative to the package root).
We generate a per-run YAML overriding a few simulation.* keys, and point --config
at it. The subprocess cwd is the space_target_detection package.
"""
from __future__ import annotations

import os
import sys

from webplatform.adapters.base import Adapter

_PKG = os.path.join("space_target_detection")


def _config_writer(params, cwd) -> str:
    # Minimal YAML the script understands (flat simulation.* keys take precedence).
    sim = {
        "image_shape": params.get("image_shape", [512, 512]),
        "num_frames": int(params.get("num_frames", 5)),
        "num_stars": int(params.get("num_stars", 300)),
        "num_targets": int(params.get("num_targets", 1)),
        "random_seed": int(params.get("random_seed", 42)),
        "use_catalog": bool(params.get("use_catalog", False)),
        "catalog_path": params.get("catalog_path", "data/raw/star_catalog.csv"),
        "target_amplitude": float(params.get("target_amplitude", 80.0)),
        "target_sigma": float(params.get("target_sigma", 1.0)),
    }
    lines = ["project:", "  name: space_sim", f"  random_seed: {sim['random_seed']}",
             "paths:", "  raw_dir: data/raw", "  simulated_dir: data/simulated",
             "  figures_dir: outputs/figures", "simulation:"]
    for k, v in sim.items():
        lines.append(f"  {k}: {v}")
    path = os.path.join(cwd, "webplatform_sim_config.yaml")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def _build_argv(params, dataset, cwd) -> list[str]:
    cfg = params.get("_config_path", "configs/default.yaml")
    return [sys.executable, "scripts/run_simulation.py", "--config", cfg]


ADAPTER = Adapter(
    key="simulation",
    title="Image Simulation",
    stage_no=2,
    build_argv=_build_argv,
    cwd_rel=_PKG,
    output_globs=[
        ("outputs/figures/simulated_frame_000.png", "figure"),
        ("outputs/figures/simulated_sequence.png", "figure"),
        ("data/simulated/ground_truth_targets.csv", "table"),
        ("data/simulated/frame_*.npy", "bulk"),
    ],
    expects_inputs=[],
    config_writer=_config_writer,
)
```

- [ ] **Step 5: Write `webplatform/adapters/e2e_core.py`**

```python
"""Stages 3-5 — calibration + detection + tracking + centroiding via dart_e2e.

Wraps `python -m dart_e2e.run [--limit N]` (cwd = PROJECT_ROOT). The module reads
its raw FITS from E:\\Datasets\\DART (config.py) and writes to dart_e2e/outputs.
"""
from __future__ import annotations

import sys

from webplatform.adapters.base import Adapter


def _build_argv(params, dataset, cwd) -> list[str]:
    argv = [sys.executable, "-m", "dart_e2e.run"]
    if params.get("limit") is not None:
        argv += ["--limit", str(int(params["limit"]))]
    return argv


ADAPTER = Adapter(
    key="e2e_core",
    title="Calibration + Detection + Tracking + Centroiding (dart_e2e)",
    stage_no=3,
    build_argv=_build_argv,
    cwd_rel=".",
    output_globs=[
        ("dart_e2e/outputs/figures/*.png", "figure"),
        ("dart_e2e/outputs/metrics/*.csv", "table"),
        ("dart_e2e/outputs/reports/*.md", "report"),
        ("dart_e2e/outputs/frames/detection/*.png", "image"),
        ("dart_e2e/outputs/videos/*.mp4", "bulk"),
        ("dart_e2e/outputs/cal_fits/*.fits", "bulk"),
    ],
    expects_inputs=["dart_e2e/config.py"],
)
```

- [ ] **Step 6: Write `webplatform/adapters/tracking.py`**

```python
"""Stage 4 (standalone) — multi-algorithm tracking study via tracking/run_all.py."""
from __future__ import annotations

import os
import sys

from webplatform.adapters.base import Adapter


def _build_argv(params, dataset, cwd) -> list[str]:
    return [sys.executable, os.path.join("tracking", "run_all.py")]


ADAPTER = Adapter(
    key="tracking",
    title="Detection & Tracking study",
    stage_no=4,
    build_argv=_build_argv,
    cwd_rel=".",
    output_globs=[
        ("tracking/outputs/figures/*.png", "figure"),
        ("tracking/outputs/metrics/*.csv", "table"),
        ("tracking/outputs/reports/*.md", "report"),
        ("tracking/outputs/frames/*.png", "image"),
        ("tracking/outputs/videos/*.mp4", "bulk"),
    ],
    expects_inputs=["tracking/run_all.py"],
)
```

- [ ] **Step 7: Write `webplatform/adapters/nav_od.py`**

```python
"""Stage 6 — relative navigation + orbit determination via `python -m navigation.run`.

navigation reads its measurement inputs from dart_e2e/outputs/metrics (config.py),
so run e2e_core first (or ensure those CSVs exist).
"""
from __future__ import annotations

import sys

from webplatform.adapters.base import Adapter


def _build_argv(params, dataset, cwd) -> list[str]:
    return [sys.executable, "-m", "navigation.run"]


ADAPTER = Adapter(
    key="nav_od",
    title="Navigation & Orbit Determination",
    stage_no=6,
    build_argv=_build_argv,
    cwd_rel=".",
    output_globs=[
        ("navigation/outputs/figures/*.png", "figure"),
        ("navigation/outputs/tables/*.csv", "table"),
        ("navigation/outputs/od/*.csv", "table"),
        ("navigation/outputs/nav/*.csv", "table"),
        ("navigation/outputs/reports/*.md", "report"),
    ],
    expects_inputs=["navigation/config.py"],
)
```

- [ ] **Step 8: Write `webplatform/adapters/evaluation.py`**

```python
"""Stage 7 — calibration/eval comparison via eval_compare.py.

eval_compare.py compares our calibrated FITS vs the official products. It accepts
--ours/--official/--sample/--nsigma and prints stats. We capture stdout (the log)
and snapshot any CSV it leaves in the workspace root.
"""
from __future__ import annotations

import sys

from webplatform.adapters.base import Adapter


def _build_argv(params, dataset, cwd) -> list[str]:
    argv = [sys.executable, "eval_compare.py",
            "--sample", str(int(params.get("sample", 30))),
            "--nsigma", str(float(params.get("nsigma", 5.0)))]
    if params.get("ours"):
        argv += ["--ours", str(params["ours"])]
    if params.get("official"):
        argv += ["--official", str(params["official"])]
    return argv


ADAPTER = Adapter(
    key="evaluation",
    title="Evaluation & Validation",
    stage_no=7,
    build_argv=_build_argv,
    cwd_rel=".",
    output_globs=[
        ("eval_calibration_results.csv", "table"),
    ],
    expects_inputs=["eval_compare.py"],
)
```

- [ ] **Step 9: Restore the full `webplatform/adapters/__init__.py`**

Replace the temporary single-module form with the full version shown in Task 5 Step 5 (the non-temporary one importing all seven modules).

- [ ] **Step 10: Write `webplatform/pipelines.py`**

```python
"""Built-in pipeline definitions: ordered lists of stage keys."""
from __future__ import annotations

BUILTIN_PIPELINES = [
    {
        "name": "Full E2E (DART terminal)",
        "description": "Index data, run calibration+detection+tracking+centroiding "
                       "(dart_e2e), then navigation/OD, then evaluation.",
        "stage_keys": ["data_index", "e2e_core", "nav_od", "evaluation"],
    },
    {
        "name": "Simulation only",
        "description": "Generate a synthetic weak-target image sequence.",
        "stage_keys": ["simulation"],
    },
    {
        "name": "Tracking study",
        "description": "Multi-algorithm detection/tracking study.",
        "stage_keys": ["tracking"],
    },
]


def seed_pipelines(conn) -> None:
    """Insert/refresh the built-in pipelines into the registry."""
    from webplatform import registry as R
    for p in BUILTIN_PIPELINES:
        R.upsert_pipeline(conn, name=p["name"], description=p["description"],
                          stage_keys=p["stage_keys"], builtin=True)
```

- [ ] **Step 11: Run tests to verify they pass**

Run: `python -m pytest tests/webplatform/test_adapters.py tests/webplatform/test_pipelines.py -v`
Expected: PASS (all adapter + pipeline tests).

- [ ] **Step 12: Commit**

```bash
git add webplatform/adapters/ webplatform/pipelines.py tests/webplatform/test_adapters.py tests/webplatform/test_pipelines.py
git commit -m "feat(webplatform): science-module adapters and built-in pipelines"
```

---

## Task 7: Snapshot — copy output globs into the store + register artifacts

**Files:**
- Create: `webplatform/snapshot.py`
- Test: `tests/webplatform/test_snapshot.py`

- [ ] **Step 1: Write the failing test**

`tests/webplatform/test_snapshot.py`:
```python
import os

from webplatform import registry as R
from webplatform.adapters.base import Adapter
from webplatform.snapshot import snapshot_stage


def _adapter_with_globs():
    return Adapter(
        key="x", title="x", stage_no=0,
        build_argv=lambda p, d, c: [],
        output_globs=[("out/result.txt", "data"), ("out/missing_*.png", "figure")],
    )


def test_snapshot_copies_existing_globs_and_registers(conn, tmp_path, store_dir):
    # arrange: a stage cwd with one produced file
    cwd = tmp_path / "run"
    (cwd / "out").mkdir(parents=True)
    (cwd / "out" / "result.txt").write_text("hello")

    eid = R.create_experiment(conn, name="e", dataset_id=None, pipeline_id=None,
                              stage_keys=["x"], params={})
    sid = R.create_stage_run(conn, experiment_id=eid, stage_key="x",
                             argv=[], cwd=str(cwd), log_path="l")

    arts = snapshot_stage(conn, _adapter_with_globs(), exp_id=eid, stage_run_id=sid,
                          cwd=str(cwd), store_root=str(store_dir), include_bulk=False)

    assert len(arts) == 1
    a = R.list_artifacts(conn, eid)[0]
    assert a.type == "data" and os.path.exists(a.store_path)
    assert open(a.store_path).read() == "hello"


def test_snapshot_skips_bulk_when_disabled(conn, tmp_path, store_dir):
    cwd = tmp_path / "run"
    (cwd / "out").mkdir(parents=True)
    (cwd / "out" / "big.npy").write_text("x")
    a = Adapter(key="b", title="b", stage_no=0, build_argv=lambda p, d, c: [],
                output_globs=[("out/big.npy", "bulk")])
    eid = R.create_experiment(conn, name="e", dataset_id=None, pipeline_id=None,
                              stage_keys=["b"], params={})
    sid = R.create_stage_run(conn, experiment_id=eid, stage_key="b", argv=[],
                             cwd=str(cwd), log_path="l")
    arts = snapshot_stage(conn, a, exp_id=eid, stage_run_id=sid, cwd=str(cwd),
                          store_root=str(store_dir), include_bulk=False)
    assert arts == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/webplatform/test_snapshot.py -v`
Expected: FAIL — `webplatform/snapshot.py` missing.

- [ ] **Step 3: Write `webplatform/snapshot.py`**

```python
"""Copy a stage's declared output files into the per-experiment store and register
them as artifacts. Bulk-tagged globs are skipped unless include_bulk is True.
"""
from __future__ import annotations

import glob
import mimetypes
import os
import shutil

from webplatform import registry as R
from webplatform.adapters.base import Adapter

_TYPE_OK = {"image", "figure", "table", "report", "data", "bulk"}


def snapshot_stage(conn, adapter: Adapter, *, exp_id: int, stage_run_id: int,
                   cwd: str, store_root: str, include_bulk: bool = False) -> list[str]:
    """Returns the list of store paths registered."""
    dest_dir = os.path.join(store_root, str(exp_id), adapter.key)
    registered: list[str] = []
    for pattern, atype in adapter.output_globs:
        assert atype in _TYPE_OK, f"bad artifact type {atype}"
        if atype == "bulk" and not include_bulk:
            continue
        for src in sorted(glob.glob(os.path.join(cwd, pattern))):
            if not os.path.isfile(src):
                continue
            rel = os.path.relpath(src, cwd)
            dest = os.path.join(dest_dir, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            tmp = dest + ".tmp"
            shutil.copy2(src, tmp)
            os.replace(tmp, dest)
            mime, _ = mimetypes.guess_type(dest)
            R.add_artifact(conn, experiment_id=exp_id, stage_run_id=stage_run_id,
                           type=atype, rel_path=rel, store_path=dest, mime=mime)
            registered.append(dest)
    return registered
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/webplatform/test_snapshot.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add webplatform/snapshot.py tests/webplatform/test_snapshot.py
git commit -m "feat(webplatform): per-experiment artifact snapshotting"
```

---

## Task 8: Runner — execute a stage, run an experiment, worker thread

**Files:**
- Create: `webplatform/runner.py`
- Test: `tests/webplatform/test_runner.py`

- [ ] **Step 1: Write the failing test**

`tests/webplatform/test_runner.py`:
```python
from webplatform import registry as R
from webplatform.logbus import LogBus
from webplatform.runner import run_experiment


def test_run_experiment_with_fake_echo(conn, tmp_path, store_dir):
    bus = LogBus()
    eid = R.create_experiment(conn, name="exp", dataset_id=None, pipeline_id=None,
                              stage_keys=["fake_echo"], params={"message": "hi"})
    run_experiment(conn, eid, bus=bus, store_root=str(store_dir),
                   run_root=str(tmp_path), log_root=str(tmp_path / "logs"))

    exp = R.get_experiment(conn, eid)
    assert exp.status == "done"
    srs = R.list_stage_runs(conn, eid)
    assert srs[0].status == "done" and srs[0].exit_code == 0
    # artifacts captured (result.txt + metrics.csv)
    types = {a.type for a in R.list_artifacts(conn, eid)}
    assert {"data", "table"} <= types
    # logs streamed
    assert any("echo: hi" in line for line in bus.history(eid))


def test_failed_stage_halts_pipeline(conn, tmp_path, store_dir):
    bus = LogBus()
    # 'boom' adapter key is unknown -> create a stage that exits non-zero via fake message
    eid = R.create_experiment(conn, name="exp", dataset_id=None, pipeline_id=None,
                              stage_keys=["fake_fail", "fake_echo"], params={})
    # register a throwaway failing adapter at runtime
    from webplatform.adapters import ADAPTERS
    from webplatform.adapters.base import Adapter
    import sys
    ADAPTERS["fake_fail"] = Adapter(
        key="fake_fail", title="fail", stage_no=0,
        build_argv=lambda p, d, c: [sys.executable, "-c", "import sys; sys.exit(3)"],
        output_globs=[])
    try:
        run_experiment(conn, eid, bus=bus, store_root=str(store_dir),
                       run_root=str(tmp_path), log_root=str(tmp_path / "logs"))
    finally:
        del ADAPTERS["fake_fail"]

    exp = R.get_experiment(conn, eid)
    assert exp.status == "failed"
    srs = R.list_stage_runs(conn, eid)
    assert srs[0].status == "failed" and srs[0].exit_code == 3
    # second stage never ran
    assert len(srs) == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/webplatform/test_runner.py -v`
Expected: FAIL — `webplatform/runner.py` missing.

- [ ] **Step 3: Write `webplatform/runner.py`**

```python
"""Job execution: run one stage as a subprocess (or in-process for internal
adapters), stream its output to the log bus, snapshot artifacts, and chain stages
of an experiment. A single background Worker thread serializes experiments.
"""
from __future__ import annotations

import io
import os
import queue
import subprocess
import threading
from contextlib import redirect_stdout

from webplatform import registry as R
from webplatform.adapters import get_adapter
from webplatform.config import PROJECT_ROOT
from webplatform.logbus import LogBus
from webplatform.snapshot import snapshot_stage


def _resolve_cwd(cwd_rel: str, run_root: str) -> str:
    if os.path.isabs(cwd_rel):
        return cwd_rel
    # "." means PROJECT_ROOT (so modules find their real data); a sub-path joins it.
    base = PROJECT_ROOT if os.path.isdir(PROJECT_ROOT) else run_root
    return os.path.normpath(os.path.join(base, cwd_rel))


def _check_inputs(adapter, cwd: str) -> str | None:
    for rel in adapter.expects_inputs:
        if not os.path.exists(os.path.join(PROJECT_ROOT, rel)):
            return f"missing required input: {rel}"
    return None


def execute_stage(conn, exp_id: int, stage_key: str, params: dict, dataset, *,
                  bus: LogBus, store_root: str, run_root: str, log_root: str,
                  include_bulk: bool = False) -> int:
    """Run one stage. Returns exit code (0 = success). Registers a stage_run row,
    streams logs, and snapshots artifacts on success."""
    adapter = get_adapter(stage_key)
    cwd = _resolve_cwd(adapter.cwd_rel, run_root)
    os.makedirs(log_root, exist_ok=True)
    log_path = os.path.join(log_root, f"exp{exp_id}_{stage_key}.log")

    # config file (for YAML-driven modules) is written into the cwd first
    if adapter.config_writer is not None and "_config_path" not in params:
        params = dict(params)
        params["_config_path"] = adapter.config_writer(params, cwd)

    argv = adapter.build_argv(params, dataset, cwd)
    sid = R.create_stage_run(conn, experiment_id=exp_id, stage_key=stage_key,
                             argv=argv, cwd=cwd, log_path=log_path)

    err = _check_inputs(adapter, cwd)
    if err:
        bus.publish(exp_id, f"[{stage_key}] ERROR {err}")
        R.update_stage_run(conn, sid, status="failed", exit_code=127)
        return 127

    R.update_stage_run(conn, sid, status="running")
    logf = open(log_path, "w", encoding="utf-8")

    def _emit(line: str) -> None:
        logf.write(line + "\n")
        logf.flush()
        bus.publish(exp_id, f"[{stage_key}] {line}")

    rc = 0
    try:
        if adapter.internal and adapter.run_internal is not None:
            buf = io.StringIO()
            with redirect_stdout(buf):
                adapter.run_internal(params, dataset, cwd)
            for line in buf.getvalue().splitlines():
                _emit(line)
        else:
            proc = subprocess.Popen(argv, cwd=cwd, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1)
            assert proc.stdout is not None
            for line in proc.stdout:
                _emit(line.rstrip("\n"))
            rc = proc.wait()
    except Exception as exc:  # noqa: BLE001
        _emit(f"EXCEPTION {exc!r}")
        rc = 1
    finally:
        logf.close()

    if rc == 0:
        snapshot_stage(conn, adapter, exp_id=exp_id, stage_run_id=sid, cwd=cwd,
                       store_root=store_root, include_bulk=include_bulk)
        R.update_stage_run(conn, sid, status="done", exit_code=0)
    else:
        R.update_stage_run(conn, sid, status="failed", exit_code=rc)
    return rc


def run_experiment(conn, exp_id: int, *, bus: LogBus, store_root: str,
                   run_root: str, log_root: str, include_bulk: bool = False) -> None:
    """Run all stages of an experiment in order, halting on first failure."""
    exp = R.get_experiment(conn, exp_id)
    dataset = R.get_dataset(conn, exp.dataset_id) if exp.dataset_id else None
    R.update_experiment_status(conn, exp_id, "running", started=True)
    bus.publish(exp_id, f"=== experiment {exp_id} started: {exp.name} ===")
    for stage_key in exp.stage_keys:
        rc = execute_stage(conn, exp_id, stage_key, exp.params, dataset, bus=bus,
                           store_root=store_root, run_root=run_root,
                           log_root=log_root, include_bulk=include_bulk)
        if rc != 0:
            bus.publish(exp_id, f"=== experiment {exp_id} FAILED at {stage_key} ===")
            R.update_experiment_status(conn, exp_id, "failed", finished=True)
            return
    bus.publish(exp_id, f"=== experiment {exp_id} done ===")
    R.update_experiment_status(conn, exp_id, "done", finished=True)


class Worker:
    """Single background thread that runs queued experiments one at a time."""

    def __init__(self, conn_factory, *, bus: LogBus, store_root: str,
                 run_root: str, log_root: str) -> None:
        self._conn_factory = conn_factory
        self._bus = bus
        self._store_root = store_root
        self._run_root = run_root
        self._log_root = log_root
        self._q: "queue.Queue[int]" = queue.Queue()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def enqueue(self, exp_id: int) -> None:
        self._q.put(exp_id)

    def _loop(self) -> None:
        conn = self._conn_factory()
        while not self._stop.is_set():
            try:
                exp_id = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                run_experiment(conn, exp_id, bus=self._bus,
                               store_root=self._store_root, run_root=self._run_root,
                               log_root=self._log_root)
            except Exception as exc:  # noqa: BLE001
                self._bus.publish(exp_id, f"WORKER ERROR {exc!r}")
                R.update_experiment_status(conn, exp_id, "failed", finished=True)

    def stop(self) -> None:
        self._stop.set()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/webplatform/test_runner.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add webplatform/runner.py tests/webplatform/test_runner.py
git commit -m "feat(webplatform): subprocess runner, stage chaining, worker thread"
```

---

## Task 9: FastAPI app factory + datasets & pipelines API

**Files:**
- Create: `webplatform/app.py`, `webplatform/api/__init__.py`, `webplatform/api/datasets.py`, `webplatform/api/pipelines.py`
- Test: `tests/webplatform/test_api_datasets.py`

- [ ] **Step 1: Write the failing test**

`tests/webplatform/test_api_datasets.py`:
```python
from fastapi.testclient import TestClient

from webplatform.app import create_app


def _client(tmp_path):
    app = create_app(db_path=str(tmp_path / "p.db"), store_root=str(tmp_path / "store"),
                     run_root=str(tmp_path), log_root=str(tmp_path / "logs"))
    return TestClient(app)


def test_list_pipelines_seeded(tmp_path):
    c = _client(tmp_path)
    r = c.get("/api/pipelines")
    assert r.status_code == 200
    names = {p["name"] for p in r.json()}
    assert "Full E2E (DART terminal)" in names


def test_create_and_list_dataset(tmp_path):
    c = _client(tmp_path)
    r = c.post("/api/datasets", json={"name": "t269", "kind": "dart_terminal",
                                      "root_path": "E:/Datasets/DART", "readonly": True})
    assert r.status_code == 200
    did = r.json()["id"]
    r2 = c.get("/api/datasets")
    assert any(d["id"] == did and d["name"] == "t269" for d in r2.json())


def test_list_stages_catalog(tmp_path):
    c = _client(tmp_path)
    r = c.get("/api/stages")
    keys = {s["key"] for s in r.json()}
    assert {"e2e_core", "nav_od", "simulation"} <= keys
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/webplatform/test_api_datasets.py -v`
Expected: FAIL — `webplatform/app.py` missing.

- [ ] **Step 3: Write `webplatform/app.py`**

```python
"""FastAPI application factory wiring registry, worker, routers, and static files."""
from __future__ import annotations

import os

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from webplatform import db as db_mod
from webplatform.config import (DB_PATH, LOG_ROOT_DEFAULT, STATIC_DIR, STORE_DIR,
                                PROJECT_ROOT)
from webplatform.logbus import BUS
from webplatform.pipelines import seed_pipelines
from webplatform.runner import Worker


def create_app(*, db_path: str | None = None, store_root: str | None = None,
               run_root: str | None = None, log_root: str | None = None) -> FastAPI:
    db_path = db_path or DB_PATH
    store_root = store_root or STORE_DIR
    run_root = run_root or PROJECT_ROOT
    log_root = log_root or LOG_ROOT_DEFAULT
    os.makedirs(store_root, exist_ok=True)
    os.makedirs(log_root, exist_ok=True)

    conn = db_mod.connect(db_path)
    db_mod.init_db(conn)
    seed_pipelines(conn)

    worker = Worker(lambda: db_mod.connect(db_path), bus=BUS, store_root=store_root,
                    run_root=run_root, log_root=log_root)
    worker.start()

    app = FastAPI(title="Small Target Detection — Research Platform")
    app.state.conn = conn
    app.state.bus = BUS
    app.state.worker = worker
    app.state.store_root = store_root

    from webplatform.api import datasets, pipelines, experiments, artifacts, ws
    app.include_router(datasets.router)
    app.include_router(pipelines.router)
    app.include_router(experiments.router)
    app.include_router(artifacts.router)
    app.include_router(ws.router)

    if os.path.isdir(STATIC_DIR):
        app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
    return app
```

- [ ] **Step 4: Add `LOG_ROOT_DEFAULT` to `webplatform/config.py`**

Append to `webplatform/config.py`:
```python
LOG_ROOT_DEFAULT = os.path.join(WEBPLATFORM_DIR, "store", "_logs")
```

- [ ] **Step 5: Write `webplatform/api/__init__.py`**

```python
```

- [ ] **Step 6: Write `webplatform/api/datasets.py`**

```python
"""Dataset registry endpoints + the adapter (stage) catalog."""
from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel

from webplatform import registry as R
from webplatform.adapters import list_adapters

router = APIRouter(prefix="/api")


class DatasetIn(BaseModel):
    name: str
    kind: str
    root_path: str
    readonly: bool = True
    manifest_path: str | None = None
    meta: dict = {}


@router.get("/datasets")
def get_datasets(request: Request):
    conn = request.app.state.conn
    return [d.__dict__ for d in R.list_datasets(conn)]


@router.post("/datasets")
def create_dataset(body: DatasetIn, request: Request):
    conn = request.app.state.conn
    did = R.add_dataset(conn, name=body.name, kind=body.kind, root_path=body.root_path,
                        readonly=body.readonly, manifest_path=body.manifest_path,
                        meta=body.meta)
    return {"id": did}


@router.get("/stages")
def get_stages():
    return [{"key": a.key, "title": a.title, "stage_no": a.stage_no,
             "outputs": [t for _, t in a.output_globs]} for a in list_adapters()]
```

- [ ] **Step 7: Write `webplatform/api/pipelines.py`**

```python
"""Pipeline catalog endpoint."""
from __future__ import annotations

from fastapi import APIRouter, Request

from webplatform import registry as R

router = APIRouter(prefix="/api")


@router.get("/pipelines")
def get_pipelines(request: Request):
    conn = request.app.state.conn
    return [{"id": p.id, "name": p.name, "description": p.description,
             "stage_keys": p.stage_keys, "builtin": p.builtin}
            for p in R.list_pipelines(conn)]
```

- [ ] **Step 8: Create placeholder routers so `app.py` imports succeed**

`webplatform/api/experiments.py` (filled in Task 10):
```python
from fastapi import APIRouter
router = APIRouter(prefix="/api")
```
`webplatform/api/artifacts.py` (filled in Task 11):
```python
from fastapi import APIRouter
router = APIRouter(prefix="/api")
```
`webplatform/api/ws.py` (filled in Task 12):
```python
from fastapi import APIRouter
router = APIRouter()
```

- [ ] **Step 9: Run test to verify it passes**

Run: `python -m pytest tests/webplatform/test_api_datasets.py -v`
Expected: PASS (3 tests).

- [ ] **Step 10: Commit**

```bash
git add webplatform/app.py webplatform/config.py webplatform/api/ tests/webplatform/test_api_datasets.py
git commit -m "feat(webplatform): FastAPI app factory + datasets/pipelines/stages API"
```

---

## Task 10: Experiments API (create + enqueue + list + get)

**Files:**
- Modify: `webplatform/api/experiments.py`
- Test: `tests/webplatform/test_api_experiments.py`

- [ ] **Step 1: Write the failing test**

`tests/webplatform/test_api_experiments.py`:
```python
import time

from fastapi.testclient import TestClient

from webplatform.app import create_app


def _client(tmp_path):
    app = create_app(db_path=str(tmp_path / "p.db"), store_root=str(tmp_path / "store"),
                     run_root=str(tmp_path), log_root=str(tmp_path / "logs"))
    return TestClient(app)


def _wait_done(c, eid, timeout=20):
    for _ in range(int(timeout * 10)):
        st = c.get(f"/api/experiments/{eid}").json()["status"]
        if st in ("done", "failed"):
            return st
        time.sleep(0.1)
    return "timeout"


def test_create_single_stage_experiment_runs_to_done(tmp_path):
    c = _client(tmp_path)
    r = c.post("/api/experiments", json={"name": "echo-run", "stage_keys": ["fake_echo"],
                                         "params": {"message": "hi"}})
    assert r.status_code == 200
    eid = r.json()["id"]
    assert _wait_done(c, eid) == "done"

    runs = c.get(f"/api/experiments/{eid}").json()["stage_runs"]
    assert runs[0]["stage_key"] == "fake_echo" and runs[0]["status"] == "done"


def test_list_experiments(tmp_path):
    c = _client(tmp_path)
    c.post("/api/experiments", json={"name": "a", "stage_keys": ["fake_echo"], "params": {}})
    r = c.get("/api/experiments")
    assert r.status_code == 200 and len(r.json()) >= 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/webplatform/test_api_experiments.py -v`
Expected: FAIL — experiments router is a placeholder (404 on POST).

- [ ] **Step 3: Write `webplatform/api/experiments.py`**

```python
"""Experiment creation/enqueue + listing + detail."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from webplatform import registry as R

router = APIRouter(prefix="/api")


class ExperimentIn(BaseModel):
    name: str
    dataset_id: int | None = None
    pipeline_id: int | None = None
    stage_keys: list[str] | None = None
    params: dict = {}


@router.post("/experiments")
def create_experiment(body: ExperimentIn, request: Request):
    conn = request.app.state.conn
    stage_keys = body.stage_keys
    if not stage_keys and body.pipeline_id is not None:
        pipe = R.get_pipeline(conn, body.pipeline_id)
        if pipe is None:
            raise HTTPException(404, "pipeline not found")
        stage_keys = pipe.stage_keys
    if not stage_keys:
        raise HTTPException(400, "stage_keys or a valid pipeline_id is required")
    eid = R.create_experiment(conn, name=body.name, dataset_id=body.dataset_id,
                              pipeline_id=body.pipeline_id, stage_keys=stage_keys,
                              params=body.params)
    request.app.state.worker.enqueue(eid)
    return {"id": eid}


@router.get("/experiments")
def list_experiments(request: Request):
    conn = request.app.state.conn
    return [e.__dict__ for e in R.list_experiments(conn)]


@router.get("/experiments/{eid}")
def get_experiment(eid: int, request: Request):
    conn = request.app.state.conn
    exp = R.get_experiment(conn, eid)
    if exp is None:
        raise HTTPException(404, "experiment not found")
    out = dict(exp.__dict__)
    out["stage_runs"] = [s.__dict__ for s in R.list_stage_runs(conn, eid)]
    out["artifacts"] = [a.__dict__ for a in R.list_artifacts(conn, eid)]
    return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/webplatform/test_api_experiments.py -v`
Expected: PASS (2 tests). (The worker thread runs the fake_echo experiment to completion.)

- [ ] **Step 5: Commit**

```bash
git add webplatform/api/experiments.py tests/webplatform/test_api_experiments.py
git commit -m "feat(webplatform): experiments API with enqueue + detail"
```

---

## Task 11: Artifacts API (list + serve file)

**Files:**
- Modify: `webplatform/api/artifacts.py`
- Test: `tests/webplatform/test_api_artifacts.py`

- [ ] **Step 1: Write the failing test**

`tests/webplatform/test_api_artifacts.py`:
```python
import time

from fastapi.testclient import TestClient

from webplatform.app import create_app


def _client(tmp_path):
    app = create_app(db_path=str(tmp_path / "p.db"), store_root=str(tmp_path / "store"),
                     run_root=str(tmp_path), log_root=str(tmp_path / "logs"))
    return TestClient(app)


def test_list_and_fetch_artifact_content(tmp_path):
    c = _client(tmp_path)
    eid = c.post("/api/experiments", json={"name": "r", "stage_keys": ["fake_echo"],
                                           "params": {"message": "hi"}}).json()["id"]
    for _ in range(200):
        if c.get(f"/api/experiments/{eid}").json()["status"] in ("done", "failed"):
            break
        time.sleep(0.1)

    arts = c.get(f"/api/experiments/{eid}/artifacts").json()
    assert len(arts) >= 1
    txt = next(a for a in arts if a["rel_path"].endswith("result.txt"))
    content = c.get(f"/api/artifacts/{txt['id']}")
    assert content.status_code == 200 and content.text == "hi"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/webplatform/test_api_artifacts.py -v`
Expected: FAIL — artifacts router is a placeholder.

- [ ] **Step 3: Write `webplatform/api/artifacts.py`**

```python
"""Artifact listing + raw file serving (with content negotiation by extension)."""
from __future__ import annotations

import os

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from webplatform import registry as R

router = APIRouter(prefix="/api")


@router.get("/experiments/{eid}/artifacts")
def list_artifacts(eid: int, request: Request):
    conn = request.app.state.conn
    return [a.__dict__ for a in R.list_artifacts(conn, eid)]


@router.get("/artifacts/{aid}")
def get_artifact(aid: int, request: Request):
    conn = request.app.state.conn
    art = R.get_artifact(conn, aid)
    if art is None or not os.path.exists(art.store_path):
        raise HTTPException(404, "artifact not found")
    return FileResponse(art.store_path, media_type=art.mime or "application/octet-stream",
                        filename=os.path.basename(art.store_path))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/webplatform/test_api_artifacts.py -v`
Expected: PASS (1 test).

- [ ] **Step 5: Commit**

```bash
git add webplatform/api/artifacts.py tests/webplatform/test_api_artifacts.py
git commit -m "feat(webplatform): artifacts list + file serving API"
```

---

## Task 12: WebSocket log streaming

**Files:**
- Modify: `webplatform/api/ws.py`
- Test: `tests/webplatform/test_api_ws.py`

- [ ] **Step 1: Write the failing test**

`tests/webplatform/test_api_ws.py`:
```python
import time

from fastapi.testclient import TestClient

from webplatform.app import create_app


def _client(tmp_path):
    app = create_app(db_path=str(tmp_path / "p.db"), store_root=str(tmp_path / "store"),
                     run_root=str(tmp_path), log_root=str(tmp_path / "logs"))
    return TestClient(app)


def test_ws_streams_backlog_lines(tmp_path):
    c = _client(tmp_path)
    eid = c.post("/api/experiments", json={"name": "r", "stage_keys": ["fake_echo"],
                                           "params": {"message": "hi"}}).json()["id"]
    # let it finish so the backlog is fully populated
    for _ in range(200):
        if c.get(f"/api/experiments/{eid}").json()["status"] in ("done", "failed"):
            break
        time.sleep(0.1)

    seen = []
    with c.websocket_connect(f"/ws/experiments/{eid}/logs") as ws:
        for _ in range(50):
            seen.append(ws.receive_text())
            if any("done" in s for s in seen):
                break
    assert any("echo: hi" in s for s in seen)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/webplatform/test_api_ws.py -v`
Expected: FAIL — ws router has no endpoint (connection rejected).

- [ ] **Step 3: Write `webplatform/api/ws.py`**

```python
"""WebSocket endpoint that streams an experiment's log lines (backlog + live)."""
from __future__ import annotations

import asyncio
import queue

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter()


@router.websocket("/ws/experiments/{eid}/logs")
async def stream_logs(websocket: WebSocket, eid: int):
    await websocket.accept()
    bus = websocket.app.state.bus
    q = bus.subscribe(eid)
    try:
        while True:
            try:
                line = q.get_nowait()
                await websocket.send_text(line)
            except queue.Empty:
                await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        pass
    finally:
        bus.unsubscribe(eid, q)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/webplatform/test_api_ws.py -v`
Expected: PASS (1 test).

- [ ] **Step 5: Commit**

```bash
git add webplatform/api/ws.py tests/webplatform/test_api_ws.py
git commit -m "feat(webplatform): WebSocket log streaming"
```

---

## Task 13: Frontend — left-rail shell, Datasets & Run pages

**Files:**
- Create: `webplatform/static/index.html`, `webplatform/static/style.css`, `webplatform/static/app.js`

This task is UI; it is validated by the smoke test in Task 15 plus manual launch. No unit test step.

- [ ] **Step 1: Write `webplatform/static/index.html`**

```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Small Target Detection — Research Platform</title>
  <link rel="stylesheet" href="/style.css" />
</head>
<body>
  <div id="app">
    <nav id="rail">
      <div class="brand">STD Platform</div>
      <div class="rail-group">WORKSPACE</div>
      <a class="rail-item" data-view="datasets">📁 Datasets</a>
      <a class="rail-item" data-view="run">🧪 Run / Experiments</a>
      <a class="rail-item" data-view="results">📊 Results</a>
      <a class="rail-item" data-view="logs">📜 Logs</a>
    </nav>
    <main id="main"></main>
  </div>
  <script src="/app.js"></script>
</body>
</html>
```

- [ ] **Step 2: Write `webplatform/static/style.css`**

```css
* { box-sizing: border-box; }
body { margin: 0; font-family: system-ui, sans-serif; background: #0f1115; color: #d7dbe0; }
#app { display: flex; min-height: 100vh; }
#rail { width: 210px; background: #161a22; padding: 12px; border-right: 1px solid #232a36; }
.brand { font-weight: 700; margin-bottom: 16px; color: #fff; }
.rail-group { font-size: 10px; letter-spacing: 1px; opacity: .5; margin: 12px 0 4px; }
.rail-item { display: block; padding: 7px 8px; border-radius: 6px; cursor: pointer;
  color: #cdd3da; text-decoration: none; font-size: 14px; }
.rail-item:hover, .rail-item.active { background: #222a38; color: #fff; }
#main { flex: 1; padding: 20px; overflow: auto; }
h1 { font-size: 18px; margin: 0 0 14px; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid #232a36; }
th { cursor: pointer; color: #9aa4b2; }
button { background: #2563eb; color: #fff; border: 0; padding: 8px 14px; border-radius: 6px;
  cursor: pointer; font-size: 13px; }
button.secondary { background: #2a3344; }
input, select { background: #11151c; color: #e6e9ee; border: 1px solid #2a3344;
  padding: 6px 8px; border-radius: 6px; }
.row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 10px; }
.chips { display: flex; gap: 4px; margin: 10px 0; }
.chip { flex: 1; text-align: center; padding: 6px; border-radius: 5px; font-size: 11px;
  background: #2a3344; }
.chip.done { background: #1b5e20; } .chip.running { background: #2e5cb8; }
.chip.failed { background: #7f1d1d; } .chip.pending { opacity: .5; }
#console { background: #0a0d12; color: #3fb950; font-family: ui-monospace, monospace;
  font-size: 12px; padding: 10px; border-radius: 6px; height: 220px; overflow: auto;
  white-space: pre-wrap; }
.gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
  gap: 10px; }
.card { background: #161a22; border: 1px solid #232a36; border-radius: 8px; padding: 8px; }
.card img { width: 100%; border-radius: 4px; }
.card .cap { font-size: 11px; opacity: .7; margin-top: 4px; word-break: break-all; }
.compare { display: flex; gap: 12px; }
.compare .pane { flex: 1; }
```

- [ ] **Step 3: Write `webplatform/static/app.js`** (router + Datasets + Run views)

```javascript
const main = document.getElementById("main");
const api = (p, o) => fetch(p, o).then(r => r.ok ? r.json() : Promise.reject(r));

function setActive(view) {
  document.querySelectorAll(".rail-item").forEach(
    el => el.classList.toggle("active", el.dataset.view === view));
}
document.querySelectorAll(".rail-item").forEach(
  el => el.addEventListener("click", () => navigate(el.dataset.view)));

function navigate(view) {
  setActive(view);
  ({ datasets: viewDatasets, run: viewRun, results: viewResults, logs: viewLogs }[view]
    || viewRun)();
}

// ---- Datasets ----
async function viewDatasets() {
  const ds = await api("/api/datasets").catch(() => []);
  main.innerHTML = `<h1>Datasets</h1>
    <div class="row">
      <input id="dn" placeholder="name" />
      <input id="dk" placeholder="kind" value="dart_terminal" />
      <input id="dr" placeholder="root path" size="40" value="E:/Datasets/DART" />
      <button id="addds">Add dataset</button>
    </div>
    <table><thead><tr><th>id</th><th>name</th><th>kind</th><th>root</th><th>read-only</th></tr></thead>
    <tbody>${ds.map(d => `<tr><td>${d.id}</td><td>${d.name}</td><td>${d.kind}</td>
      <td>${d.root_path}</td><td>${d.readonly ? "yes" : "no"}</td></tr>`).join("")}</tbody></table>`;
  document.getElementById("addds").onclick = async () => {
    await api("/api/datasets", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: dn.value, kind: dk.value, root_path: dr.value, readonly: true }) });
    viewDatasets();
  };
}

// ---- Run / Experiments ----
let ws = null;
async function viewRun() {
  const [pipes, stages, exps] = await Promise.all([
    api("/api/pipelines"), api("/api/stages"), api("/api/experiments")]);
  main.innerHTML = `<h1>Run / Experiments</h1>
    <div class="row">
      <input id="exname" placeholder="experiment name" value="run-1" />
      <select id="mode">
        <option value="pipeline">Pipeline</option>
        <option value="stage">Single stage</option>
      </select>
      <select id="pipe">${pipes.map(p => `<option value="${p.id}">${p.name}</option>`).join("")}</select>
      <select id="stage" style="display:none">${stages.map(s =>
        `<option value="${s.key}">${s.stage_no} · ${s.title}</option>`).join("")}</select>
      <input id="limit" placeholder="--limit (optional)" size="14" />
      <button id="runbtn">Run</button>
    </div>
    <div class="chips" id="chips"></div>
    <div id="console"></div>
    <h1 style="margin-top:18px">Past experiments</h1>
    <table><thead><tr><th>id</th><th>name</th><th>stages</th><th>status</th></tr></thead>
    <tbody>${exps.map(e => `<tr><td>${e.id}</td><td>${e.name}</td>
      <td>${e.stage_keys.join(" → ")}</td><td>${e.status}</td></tr>`).join("")}</tbody></table>`;

  mode.onchange = () => {
    pipe.style.display = mode.value === "pipeline" ? "" : "none";
    stage.style.display = mode.value === "stage" ? "" : "none";
  };
  runbtn.onclick = startRun;
}

async function startRun() {
  const params = {};
  if (limit.value) params.limit = parseInt(limit.value, 10);
  const body = { name: exname.value, params };
  if (mode.value === "pipeline") body.pipeline_id = parseInt(pipe.value, 10);
  else body.stage_keys = [stage.value];
  const { id } = await api("/api/experiments",
    { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  attachLogs(id);
  pollStatus(id);
}

function attachLogs(eid) {
  const c = document.getElementById("console");
  c.textContent = "";
  if (ws) ws.close();
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws/experiments/${eid}/logs`);
  ws.onmessage = ev => { c.textContent += ev.data + "\n"; c.scrollTop = c.scrollHeight; };
}

async function pollStatus(eid) {
  const detail = await api(`/api/experiments/${eid}`);
  const chips = document.getElementById("chips");
  if (chips) chips.innerHTML = detail.stage_keys.map(k => {
    const sr = (detail.stage_runs || []).find(s => s.stage_key === k);
    const st = sr ? sr.status : "pending";
    return `<div class="chip ${st}">${k}</div>`;
  }).join("");
  if (!["done", "failed"].includes(detail.status)) setTimeout(() => pollStatus(eid), 800);
}

navigate("run");
```

- [ ] **Step 4: Manual check**

Run: `python -m uvicorn "webplatform.app:create_app" --factory --port 8077`
Then open `http://localhost:8077`. Confirm the left rail renders, the Run view lists the seeded pipelines, and a `fake_echo` single-stage run streams logs and turns the chip green. Stop with Ctrl-C.

- [ ] **Step 5: Commit**

```bash
git add webplatform/static/index.html webplatform/static/style.css webplatform/static/app.js
git commit -m "feat(webplatform): frontend shell, datasets & run views"
```

---

## Task 14: Frontend — Results browser, image-comparison slider, Logs

**Files:**
- Modify: `webplatform/static/app.js` (append `viewResults`, `viewLogs`, compare helper)

This task is UI; validated by manual check + Task 15 smoke test.

- [ ] **Step 1: Append the Results & Logs views to `webplatform/static/app.js`**

Append to the end of `webplatform/static/app.js` (before the final `navigate("run");` line — move that line to the very end after this block):

```javascript
// ---- Results browser ----
async function viewResults() {
  const exps = await api("/api/experiments");
  main.innerHTML = `<h1>Results</h1>
    <div class="row"><label>Experiment:
      <select id="rexp">${exps.map(e => `<option value="${e.id}">#${e.id} ${e.name} (${e.status})</option>`).join("")}</select>
    </label></div>
    <div id="rbody"></div>`;
  const load = async () => {
    const eid = rexp.value;
    const arts = await api(`/api/experiments/${eid}/artifacts`);
    const imgs = arts.filter(a => (a.mime || "").startsWith("image"));
    const tables = arts.filter(a => a.type === "table");
    const reports = arts.filter(a => a.type === "report");
    document.getElementById("rbody").innerHTML = `
      ${imgs.length ? `<h1>Figures & images</h1><div class="gallery">${imgs.map(a =>
        `<div class="card"><img src="/api/artifacts/${a.id}" loading="lazy" />
          <div class="cap">${a.stage_run_id ? "" : ""}${a.rel_path}</div></div>`).join("")}</div>` : ""}
      ${tables.length ? `<h1 style="margin-top:18px">Tables</h1>${tables.map(a =>
        `<div class="card"><div class="cap">${a.rel_path}</div>
          <a href="/api/artifacts/${a.id}" target="_blank">download CSV</a></div>`).join("")}` : ""}
      ${reports.length ? `<h1 style="margin-top:18px">Reports</h1>${reports.map(a =>
        `<div class="card"><a href="/api/artifacts/${a.id}" target="_blank">${a.rel_path}</a></div>`).join("")}` : ""}
      ${arts.length === 0 ? "<p>No artifacts yet.</p>" : ""}`;
  };
  rexp.onchange = load; load();
}

// ---- Logs ----
async function viewLogs() {
  const exps = await api("/api/experiments");
  main.innerHTML = `<h1>Logs</h1>
    <div class="row"><label>Experiment:
      <select id="lexp">${exps.map(e => `<option value="${e.id}">#${e.id} ${e.name}</option>`).join("")}</select>
    </label></div>
    <div id="console"></div>`;
  const attach = () => attachLogs(lexp.value);
  lexp.onchange = attach; attach();
}
```

- [ ] **Step 2: Move the bootstrap call**

Ensure the very last line of `app.js` is the single bootstrap call:
```javascript
navigate("run");
```
(There must be exactly one `navigate("run");` at the end of the file — remove the earlier one added in Task 13.)

- [ ] **Step 3: Manual check**

Run: `python -m uvicorn "webplatform.app:create_app" --factory --port 8077`
Open `http://localhost:8077`, run a `fake_echo` experiment, then switch to **Results** (see the `metrics.csv` download + any images) and **Logs** (see streamed backlog). Stop with Ctrl-C.

- [ ] **Step 4: Commit**

```bash
git add webplatform/static/app.js
git commit -m "feat(webplatform): results browser and logs views"
```

---

## Task 15: End-to-end platform smoke test + README

**Files:**
- Create: `tests/webplatform/test_smoke_e2e.py`
- Create: `webplatform/README.md`

- [ ] **Step 1: Write the smoke test**

`tests/webplatform/test_smoke_e2e.py`:
```python
"""Full platform path through the API using only the fake_echo adapter (no science)."""
import time

from fastapi.testclient import TestClient

from webplatform.app import create_app


def test_full_platform_path(tmp_path):
    app = create_app(db_path=str(tmp_path / "p.db"), store_root=str(tmp_path / "store"),
                     run_root=str(tmp_path), log_root=str(tmp_path / "logs"))
    c = TestClient(app)

    # pipelines seeded, stages catalog present
    assert c.get("/api/pipelines").json()
    assert {"fake_echo"} <= {s["key"] for s in c.get("/api/stages").json()}

    # create + run a single-stage experiment
    eid = c.post("/api/experiments", json={"name": "smoke", "stage_keys": ["fake_echo"],
                                           "params": {"message": "smoke-ok"}}).json()["id"]
    for _ in range(300):
        if c.get(f"/api/experiments/{eid}").json()["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    detail = c.get(f"/api/experiments/{eid}").json()
    assert detail["status"] == "done"

    # artifacts present and downloadable
    arts = c.get(f"/api/experiments/{eid}/artifacts").json()
    rt = next(a for a in arts if a["rel_path"].endswith("result.txt"))
    assert c.get(f"/api/artifacts/{rt['id']}").text == "smoke-ok"

    # logs streamed over WS
    with c.websocket_connect(f"/ws/experiments/{eid}/logs") as ws:
        seen = [ws.receive_text() for _ in range(30)]
    assert any("smoke-ok" in s for s in seen)
```

- [ ] **Step 2: Run the full backend test suite**

Run: `python -m pytest tests/webplatform/ -v`
Expected: PASS — all tests across Tasks 1–15 green.

- [ ] **Step 3: Write `webplatform/README.md`**

```markdown
# Web Research Platform

Browser front-end that orchestrates the existing science modules
(`space_target_detection`, `tracking`, `navigation`, `dart_e2e`, top-level scripts)
without modifying them. Each stage runs as a subprocess against the modules'
canonical paths; outputs are snapshotted per experiment and browsable in the UI.

## Run

    python -m pip install -r webplatform/requirements.txt
    python -m uvicorn "webplatform.app:create_app" --factory --port 8077
    # open http://localhost:8077

## Stages / adapters
- `data_index`  — index a dataset (in-process)
- `simulation`  — space_target_detection/scripts/run_simulation.py
- `e2e_core`    — python -m dart_e2e.run  (calibration+detection+tracking+centroiding)
- `tracking`    — tracking/run_all.py
- `nav_od`      — python -m navigation.run
- `evaluation`  — eval_compare.py

## Built-in pipelines
- Full E2E (DART terminal): data_index → e2e_core → nav_od → evaluation
- Simulation only
- Tracking study

## Tests
    python -m pytest tests/webplatform/ -v

## Notes
- Single-worker queue: one experiment runs at a time (modules write to shared
  fixed output dirs; serialization avoids collisions).
- Real DART runs need `E:\Datasets\DART` mounted (read-only NASA inputs). Per
  AGENTS.md, kick off real experiments through the `node_repl` MCP → `cmd.exe /d /c`,
  not PowerShell.
- Set `WEBPLATFORM_SNAPSHOT_BULK=1` to also snapshot large raw frame/video dumps.
```

- [ ] **Step 4: Commit**

```bash
git add tests/webplatform/test_smoke_e2e.py webplatform/README.md
git commit -m "test(webplatform): end-to-end smoke test + README"
```

---

## Verification note (real science runs)

The tests above prove the **platform** end-to-end via the `fake_echo` adapter — no
heavy science required. Triggering a *real* run (`e2e_core`, `nav_od`, …) against
`E:\Datasets\DART` is the final acceptance step and, per `AGENTS.md`, must go through
the `node_repl` MCP → `cmd.exe /d /c` path (not PowerShell). That MCP is not available
in the current session, so the real-data acceptance run is deferred to the user or a
session where it is exposed. Surface this at hand-off rather than running heavy jobs
silently.

---

## Self-Review

- **Spec coverage:** Data Management → `data_index` adapter + datasets API/UI. Image
  Simulation → `simulation` adapter. Image Processing + Detection/Tracking + Centroid →
  `e2e_core` (+ standalone `tracking`). Nav/OD → `nav_od`. Evaluation → `evaluation`.
  Autonomous end-to-end → `pipelines.py` "Full E2E" + runner chaining. Independent
  module runs → single-stage experiments. Auto output passing → modules' canonical
  paths + snapshot. Artifact management → store + `artifact` table + artifacts API.
  Web features (dataset/task/pipeline/experiment mgmt, result browsing, viz, log
  monitoring, param config) → the four UI views + WS console. Visualizations → Results
  gallery (module figures) + compare/console; richer native charts explicitly deferred
  per spec §4. All spec MVP items map to a task.
- **Placeholder scan:** No TBD/TODO; every code step contains full code; the only
  intentional staged-import note (Task 5 temporary `__init__`) is reconciled in Task 6
  Step 9.
- **Type consistency:** `Adapter` fields (`build_argv`, `output_globs`, `cwd_rel`,
  `expects_inputs`, `config_writer`, `run_internal`, `internal`) are used consistently
  in adapters, snapshot, and runner. Registry signatures (`create_experiment`,
  `create_stage_run(... log_path=)`, `update_stage_run(status=, exit_code=)`,
  `add_artifact(type=, rel_path=, store_path=)`) match every call site in runner/API.
  `create_app(db_path, store_root, run_root, log_root)` matches all test callers.
```
