"""Stage 6 — relative navigation + orbit determination via `python -m navigation.run`.

navigation reads its measurement inputs from dart_e2e/outputs/metrics (config.py),
so run e2e_core first (or ensure those CSVs exist).
"""
from __future__ import annotations

import sys

from webplatform.adapters.base import Adapter


def _build_argv(params, dataset, cwd) -> list[str]:
    return [sys.executable, "-m", "navigation.run"]


ADAPTER = Adapter(
    key="nav_od",
    title="Navigation & Orbit Determination",
    stage_no=6,
    build_argv=_build_argv,
    cwd_rel=".",
    output_globs=[
        ("navigation/outputs/figures/*.png", "figure"),
        ("navigation/outputs/tables/*.csv", "table"),
        ("navigation/outputs/od/*.csv", "table"),
        ("navigation/outputs/nav/*.csv", "table"),
        ("navigation/outputs/reports/*.md", "report"),
    ],
    expects_inputs=["navigation/config.py"],
)
