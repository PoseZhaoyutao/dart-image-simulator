"""Stage 4 (standalone) — multi-algorithm tracking study via tracking/run_all.py."""
from __future__ import annotations

import os
import sys

from webplatform.adapters.base import Adapter


def _build_argv(params, dataset, cwd) -> list[str]:
    return [sys.executable, os.path.join("tracking", "run_all.py")]


ADAPTER = Adapter(
    key="tracking",
    title="Detection & Tracking study",
    stage_no=4,
    build_argv=_build_argv,
    cwd_rel=".",
    output_globs=[
        ("tracking/outputs/figures/*.png", "figure"),
        ("tracking/outputs/metrics/*.csv", "table"),
        ("tracking/outputs/reports/*.md", "report"),
        ("tracking/outputs/frames/*.png", "image"),
        ("tracking/outputs/videos/*.mp4", "bulk"),
    ],
    expects_inputs=["tracking/run_all.py"],
)
