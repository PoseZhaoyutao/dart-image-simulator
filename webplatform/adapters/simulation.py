"""Stage 2 — Image simulation. Wraps space_target_detection/scripts/run_simulation.py.

The script reads a YAML config (default configs/default.yaml) and writes frames to
data/simulated and previews to outputs/figures (paths relative to the package root).
We generate a per-run YAML overriding a few simulation.* keys, and point --config
at it. The subprocess cwd is the space_target_detection package.
"""
from __future__ import annotations

import os
import sys

from webplatform.adapters.base import Adapter

_PKG = os.path.join("space_target_detection")


def _config_writer(params, cwd) -> str:
    # Minimal YAML the script understands (flat simulation.* keys take precedence).
    sim = {
        "image_shape": params.get("image_shape", [512, 512]),
        "num_frames": int(params.get("num_frames", 5)),
        "num_stars": int(params.get("num_stars", 300)),
        "num_targets": int(params.get("num_targets", 1)),
        "random_seed": int(params.get("random_seed", 42)),
        "use_catalog": bool(params.get("use_catalog", False)),
        "catalog_path": params.get("catalog_path", "data/raw/star_catalog.csv"),
        "target_amplitude": float(params.get("target_amplitude", 80.0)),
        "target_sigma": float(params.get("target_sigma", 1.0)),
    }
    lines = ["project:", "  name: space_sim", f"  random_seed: {sim['random_seed']}",
             "paths:", "  raw_dir: data/raw", "  simulated_dir: data/simulated",
             "  figures_dir: outputs/figures", "simulation:"]
    for k, v in sim.items():
        lines.append(f"  {k}: {v}")
    path = os.path.join(cwd, "webplatform_sim_config.yaml")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def _build_argv(params, dataset, cwd) -> list[str]:
    cfg = params.get("_config_path", "configs/default.yaml")
    return [sys.executable, "scripts/run_simulation.py", "--config", cfg]


ADAPTER = Adapter(
    key="simulation",
    title="Image Simulation",
    stage_no=2,
    build_argv=_build_argv,
    cwd_rel=_PKG,
    output_globs=[
        ("outputs/figures/simulated_frame_000.png", "figure"),
        ("outputs/figures/simulated_sequence.png", "figure"),
        ("data/simulated/ground_truth_targets.csv", "table"),
        ("data/simulated/frame_*.npy", "bulk"),
    ],
    expects_inputs=[],
    config_writer=_config_writer,
)
