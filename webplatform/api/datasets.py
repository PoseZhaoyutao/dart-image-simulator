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
