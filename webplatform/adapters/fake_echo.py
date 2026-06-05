"""Test-only adapter: spawns a tiny python one-liner that writes known files.

Used by the runner/API tests so the whole platform path is exercised WITHOUT
running any heavy science module.
"""
from __future__ import annotations

import sys

from webplatform.adapters.base import Adapter


def _build_argv(params, dataset, cwd) -> list[str]:
    message = params.get("message", "ok")
    # Writes out/result.txt and out/metrics.csv into the cwd, then prints two lines.
    code = (
        "import os;"
        "os.makedirs('out', exist_ok=True);"
        f"open('out/result.txt','w').write({message!r});"
        "open('out/metrics.csv','w').write('k,v\\n1,2\\n');"
        f"print('echo: ' + {message!r});"
        "print('done')"
    )
    return [sys.executable, "-c", code, message]


ADAPTER = Adapter(
    key="fake_echo",
    title="Fake Echo (test)",
    stage_no=0,
    build_argv=_build_argv,
    cwd_rel=".",
    output_globs=[("out/result.txt", "data"), ("out/metrics.csv", "table")],
    expects_inputs=[],
)
