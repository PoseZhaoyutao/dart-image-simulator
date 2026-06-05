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
