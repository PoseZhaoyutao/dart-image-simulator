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
