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
