"""Shared API dependencies."""
from __future__ import annotations

from fastapi import Request

from webplatform import db as db_mod


def get_conn(request: Request):
    """Yield a fresh per-request SQLite connection (safe across the threadpool)."""
    conn = db_mod.connect(request.app.state.db_path)
    try:
        yield conn
    finally:
        conn.close()
