"""Copy a stage's declared output files into the per-experiment store and register
them as artifacts. Bulk-tagged globs are skipped unless include_bulk is True.
"""
from __future__ import annotations

import glob
import mimetypes
import os
import shutil

from webplatform import registry as R
from webplatform.adapters.base import Adapter

_TYPE_OK = {"image", "figure", "table", "report", "data", "bulk"}


def snapshot_stage(conn, adapter: Adapter, *, exp_id: int, stage_run_id: int,
                   cwd: str, store_root: str, include_bulk: bool = False) -> list[str]:
    """Returns the list of store paths registered."""
    dest_dir = os.path.join(store_root, str(exp_id), adapter.key)
    registered: list[str] = []
    for pattern, atype in adapter.output_globs:
        assert atype in _TYPE_OK, f"bad artifact type {atype}"
        if atype == "bulk" and not include_bulk:
            continue
        for src in sorted(glob.glob(os.path.join(cwd, pattern))):
            if not os.path.isfile(src):
                continue
            rel = os.path.relpath(src, cwd)
            dest = os.path.join(dest_dir, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            tmp = dest + ".tmp"
            shutil.copy2(src, tmp)
            os.replace(tmp, dest)
            mime, _ = mimetypes.guess_type(dest)
            R.add_artifact(conn, experiment_id=exp_id, stage_run_id=stage_run_id,
                           type=atype, rel_path=rel, store_path=dest, mime=mime)
            registered.append(dest)
    return registered
