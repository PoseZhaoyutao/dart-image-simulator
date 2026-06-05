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
