"""FastAPI application factory wiring registry, worker, routers, and static files."""
from __future__ import annotations

import os

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from webplatform import db as db_mod
from webplatform.config import (DB_PATH, LOG_ROOT_DEFAULT, STATIC_DIR, STORE_DIR,
                                PROJECT_ROOT)
from webplatform.logbus import LogBus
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
    conn.close()

    bus = LogBus()
    worker = Worker(lambda: db_mod.connect(db_path), bus=bus, store_root=store_root,
                    run_root=run_root, log_root=log_root)
    worker.start()

    app = FastAPI(title="Small Target Detection — Research Platform")
    app.state.db_path = db_path
    app.state.bus = bus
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
