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
