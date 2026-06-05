"""Stage 4 (standalone) — multi-algorithm tracking study via tracking/run_all.py.

Invoked with the ``-m`` module form (cwd = PROJECT_ROOT) so that PROJECT_ROOT lands
on ``sys.path`` and ``run_all.py``'s ``from tracking import ...`` resolves. Running it
as a bare script (``python tracking/run_all.py``) fails with ``ModuleNotFoundError:
No module named 'tracking'`` because only the ``tracking/`` dir would be on the path.
"""
from __future__ import annotations

import sys

from webplatform.adapters.base import Adapter


def _build_argv(params, dataset, cwd) -> list[str]:
    return [sys.executable, "-m", "tracking.run_all"]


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
