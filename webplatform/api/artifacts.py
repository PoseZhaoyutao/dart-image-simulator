"""Artifact listing + raw file serving (with content negotiation by extension)."""
from __future__ import annotations

import csv as _csv
import os

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from webplatform import registry as R
from webplatform.api import get_conn

router = APIRouter(prefix="/api")


@router.get("/experiments/{eid}/artifacts")
def list_artifacts(eid: int, conn = Depends(get_conn)):
    return [a.__dict__ for a in R.list_artifacts(conn, eid)]


@router.get("/artifacts/{aid}")
def get_artifact(aid: int, conn = Depends(get_conn)):
    art = R.get_artifact(conn, aid)
    if art is None or not os.path.exists(art.store_path):
        raise HTTPException(404, "artifact not found")
    return FileResponse(art.store_path, media_type=art.mime or "application/octet-stream",
                        filename=os.path.basename(art.store_path))


@router.get("/artifacts/{aid}/data")
def get_artifact_data(aid: int, max_rows: int = 2000, conn = Depends(get_conn)):
    """Parse a CSV artifact into JSON for the in-browser table viewer and charts."""
    art = R.get_artifact(conn, aid)
    if art is None or not os.path.exists(art.store_path):
        raise HTTPException(404, "artifact not found")
    mime = (art.mime or "").lower()
    is_csv = art.store_path.lower().endswith(".csv") or "csv" in mime
    if not is_csv:
        raise HTTPException(400, "artifact is not a CSV")
    cap = max(1, min(int(max_rows), 20000))

    with open(art.store_path, newline="", encoding="utf-8", errors="replace") as fh:
        reader = _csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration:
            return {"columns": [], "rows": [], "numeric_columns": [],
                    "total_rows": 0, "truncated": False}
        rows: list[list[str]] = []
        total = 0
        for row in reader:
            total += 1
            if len(rows) < cap:
                rows.append(row)

    def _num(cell: str):
        s = (cell or "").strip()
        if s == "":
            return None  # unknown — doesn't disqualify the column
        try:
            float(s)
            return True
        except ValueError:
            return False

    numeric_columns: list[str] = []
    for ci, col in enumerate(header):
        seen = False
        numeric = True
        for row in rows[:200]:
            if ci < len(row):
                v = _num(row[ci])
                if v is False:
                    numeric = False
                    break
                if v is True:
                    seen = True
        if seen and numeric:
            numeric_columns.append(col)

    return {"columns": header, "rows": rows, "numeric_columns": numeric_columns,
            "total_rows": total, "truncated": total > len(rows)}
