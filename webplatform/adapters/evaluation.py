"""Stage 7 — calibration/eval comparison via eval_compare.py.

eval_compare.py compares our calibrated FITS vs the official products. It accepts
--ours/--official/--sample/--nsigma and prints stats. We capture stdout (the log)
and snapshot any CSV it leaves in the workspace root.
"""
from __future__ import annotations

import sys

from webplatform.adapters.base import Adapter


def _build_argv(params, dataset, cwd) -> list[str]:
    argv = [sys.executable, "eval_compare.py",
            "--sample", str(int(params.get("sample", 30))),
            "--nsigma", str(float(params.get("nsigma", 5.0)))]
    if params.get("ours"):
        argv += ["--ours", str(params["ours"])]
    if params.get("official"):
        argv += ["--official", str(params["official"])]
    return argv


ADAPTER = Adapter(
    key="evaluation",
    title="Evaluation & Validation",
    stage_no=7,
    build_argv=_build_argv,
    cwd_rel=".",
    output_globs=[
        ("eval_calibration_results.csv", "table"),
    ],
    expects_inputs=["eval_compare.py"],
)
