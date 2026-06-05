"""Job execution: run one stage as a subprocess (or in-process for internal
adapters), stream its output to the log bus, snapshot artifacts, and chain stages
of an experiment. A single background Worker thread serializes experiments.
"""
from __future__ import annotations

import io
import os
import queue
import subprocess
import threading
from contextlib import redirect_stdout

from webplatform import registry as R
from webplatform.adapters import get_adapter
from webplatform.config import PROJECT_ROOT
from webplatform.logbus import LogBus
from webplatform.snapshot import snapshot_stage


def _resolve_cwd(cwd_rel: str, run_root: str) -> str:
    if os.path.isabs(cwd_rel):
        return cwd_rel
    # "." means PROJECT_ROOT (so modules find their real data); a sub-path joins it.
    base = PROJECT_ROOT if os.path.isdir(PROJECT_ROOT) else run_root
    return os.path.normpath(os.path.join(base, cwd_rel))


def _check_inputs(adapter, cwd: str) -> str | None:
    for rel in adapter.expects_inputs:
        if not os.path.exists(os.path.join(PROJECT_ROOT, rel)):
            return f"missing required input: {rel}"
    return None


def execute_stage(conn, exp_id: int, stage_key: str, params: dict, dataset, *,
                  bus: LogBus, store_root: str, run_root: str, log_root: str,
                  include_bulk: bool = False) -> int:
    """Run one stage. Returns exit code (0 = success). Registers a stage_run row,
    streams logs, and snapshots artifacts on success."""
    adapter = get_adapter(stage_key)
    cwd = _resolve_cwd(adapter.cwd_rel, run_root)
    os.makedirs(log_root, exist_ok=True)
    log_path = os.path.join(log_root, f"exp{exp_id}_{stage_key}.log")

    # config file (for YAML-driven modules) is written into the cwd first
    if adapter.config_writer is not None and "_config_path" not in params:
        params = dict(params)
        params["_config_path"] = adapter.config_writer(params, cwd)

    argv = adapter.build_argv(params, dataset, cwd)
    sid = R.create_stage_run(conn, experiment_id=exp_id, stage_key=stage_key,
                             argv=argv, cwd=cwd, log_path=log_path)

    err = _check_inputs(adapter, cwd)
    if err:
        bus.publish(exp_id, f"[{stage_key}] ERROR {err}")
        R.update_stage_run(conn, sid, status="failed", exit_code=127)
        return 127

    R.update_stage_run(conn, sid, status="running")
    logf = open(log_path, "w", encoding="utf-8")

    def _emit(line: str) -> None:
        logf.write(line + "\n")
        logf.flush()
        bus.publish(exp_id, f"[{stage_key}] {line}")

    rc = 0
    try:
        if adapter.internal and adapter.run_internal is not None:
            buf = io.StringIO()
            with redirect_stdout(buf):
                adapter.run_internal(params, dataset, cwd)
            for line in buf.getvalue().splitlines():
                _emit(line)
        else:
            proc = subprocess.Popen(argv, cwd=cwd, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1)
            assert proc.stdout is not None
            for line in proc.stdout:
                _emit(line.rstrip("\n"))
            rc = proc.wait()
    except Exception as exc:  # noqa: BLE001
        _emit(f"EXCEPTION {exc!r}")
        rc = 1
    finally:
        logf.close()

    if rc == 0:
        snapshot_stage(conn, adapter, exp_id=exp_id, stage_run_id=sid, cwd=cwd,
                       store_root=store_root, include_bulk=include_bulk)
        R.update_stage_run(conn, sid, status="done", exit_code=0)
    else:
        R.update_stage_run(conn, sid, status="failed", exit_code=rc)
    return rc


def run_experiment(conn, exp_id: int, *, bus: LogBus, store_root: str,
                   run_root: str, log_root: str, include_bulk: bool = False) -> None:
    """Run all stages of an experiment in order, halting on first failure."""
    exp = R.get_experiment(conn, exp_id)
    dataset = R.get_dataset(conn, exp.dataset_id) if exp.dataset_id else None
    R.update_experiment_status(conn, exp_id, "running", started=True)
    bus.publish(exp_id, f"=== experiment {exp_id} started: {exp.name} ===")
    for stage_key in exp.stage_keys:
        rc = execute_stage(conn, exp_id, stage_key, exp.params, dataset, bus=bus,
                           store_root=store_root, run_root=run_root,
                           log_root=log_root, include_bulk=include_bulk)
        if rc != 0:
            bus.publish(exp_id, f"=== experiment {exp_id} FAILED at {stage_key} ===")
            R.update_experiment_status(conn, exp_id, "failed", finished=True)
            return
    bus.publish(exp_id, f"=== experiment {exp_id} done ===")
    R.update_experiment_status(conn, exp_id, "done", finished=True)


class Worker:
    """Single background thread that runs queued experiments one at a time."""

    def __init__(self, conn_factory, *, bus: LogBus, store_root: str,
                 run_root: str, log_root: str) -> None:
        self._conn_factory = conn_factory
        self._bus = bus
        self._store_root = store_root
        self._run_root = run_root
        self._log_root = log_root
        self._q: "queue.Queue[int]" = queue.Queue()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def enqueue(self, exp_id: int) -> None:
        self._q.put(exp_id)

    def _loop(self) -> None:
        conn = self._conn_factory()
        while not self._stop.is_set():
            try:
                exp_id = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                run_experiment(conn, exp_id, bus=self._bus,
                               store_root=self._store_root, run_root=self._run_root,
                               log_root=self._log_root)
            except Exception as exc:  # noqa: BLE001
                self._bus.publish(exp_id, f"WORKER ERROR {exc!r}")
                R.update_experiment_status(conn, exp_id, "failed", finished=True)

    def stop(self) -> None:
        self._stop.set()
