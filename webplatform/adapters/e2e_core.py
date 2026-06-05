"""Stages 3-5 — calibration + detection + tracking + centroiding via dart_e2e.

Wraps `python -m dart_e2e.run [--limit N]` (cwd = PROJECT_ROOT). The module reads
its raw FITS from E:\\Datasets\\DART (config.py) and writes to dart_e2e/outputs.
"""
from __future__ import annotations

import sys

from webplatform.adapters.base import Adapter


def _build_argv(params, dataset, cwd) -> list[str]:
    argv = [sys.executable, "-m", "dart_e2e.run"]
    if params.get("limit") is not None:
        argv += ["--limit", str(int(params["limit"]))]
    return argv


ADAPTER = Adapter(
    key="e2e_core",
    title="Calibration + Detection + Tracking + Centroiding (dart_e2e)",
    stage_no=3,
    build_argv=_build_argv,
    cwd_rel=".",
    output_globs=[
        ("dart_e2e/outputs/figures/*.png", "figure"),
        ("dart_e2e/outputs/metrics/*.csv", "table"),
        ("dart_e2e/outputs/reports/*.md", "report"),
        ("dart_e2e/outputs/frames/detection/*.png", "image"),
        ("dart_e2e/outputs/videos/*.mp4", "bulk"),
        ("dart_e2e/outputs/cal_fits/*.fits", "bulk"),
    ],
    expects_inputs=["dart_e2e/config.py"],
)
