"""Stage 1 — Data management. Indexes a dataset's files into a summary JSON.

Runs in-process (no subprocess). It writes an index.json into the stage cwd so
the snapshot step registers it like any other artifact.
"""
from __future__ import annotations

import glob
import json
import os

from webplatform.adapters.base import Adapter


def _run_internal(params, dataset, cwd) -> None:
    root = params.get("root_path") or (dataset.root_path if dataset else cwd)
    sample = int(params.get("sample", 50))
    patterns = params.get("patterns", ["*.fits", "*.png", "*.npy", "*.csv"])
    found = []
    for pat in patterns:
        found.extend(glob.glob(os.path.join(root, "**", pat), recursive=True)[:sample])
    out_dir = os.path.join(cwd, "data_index")
    os.makedirs(out_dir, exist_ok=True)
    index = {"root": root, "n_listed": len(found), "samples": found[:sample]}
    with open(os.path.join(out_dir, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=2)
    print(f"data_index: listed {len(found)} files under {root}")


ADAPTER = Adapter(
    key="data_index",
    title="Data Management — index dataset",
    stage_no=1,
    build_argv=lambda params, dataset, cwd: [],
    cwd_rel=".",
    output_globs=[("data_index/index.json", "data")],
    expects_inputs=[],
    run_internal=_run_internal,
    internal=True,
)
