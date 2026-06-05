"""Pipeline catalog endpoint."""
from __future__ import annotations

from fastapi import APIRouter, Depends

from webplatform import registry as R
from webplatform.api import get_conn

router = APIRouter(prefix="/api")


@router.get("/pipelines")
def get_pipelines(conn = Depends(get_conn)):
    return [{"id": p.id, "name": p.name, "description": p.description,
             "stage_keys": p.stage_keys, "builtin": p.builtin}
            for p in R.list_pipelines(conn)]
