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
    """Generate a per-run config by overriding the module's own complete
    ``configs/default.yaml``.

    Basing on the full default config (rather than hand-rolling a minimal one) is
    required: ``run_simulation.py`` reads e.g.
    ``sim_cfg.get("num_stars", star_cfg["num_stars"])`` where the default is
    eagerly evaluated, so the nested ``stars``/``targets``/``image`` blocks MUST be
    present or it raises ``KeyError`` even when the flat key is set. Overrides are
    applied to both the flat keys and their nested counterparts to keep them
    consistent.
    """
    import yaml

    base_path = os.path.join(cwd, "configs", "default.yaml")
    with open(base_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    sim = cfg.setdefault("simulation", {})

    if "image_shape" in params:
        sim["image_shape"] = [int(params["image_shape"][0]), int(params["image_shape"][1])]
    if "num_frames" in params:
        n = int(params["num_frames"])
        sim["num_frames"] = n
        sim.setdefault("sequence", {})["num_frames"] = n
    if "num_stars" in params:
        n = int(params["num_stars"])
        sim["num_stars"] = n
        sim.setdefault("stars", {})["num_stars"] = n
    if "num_targets" in params:
        n = int(params["num_targets"])
        sim["num_targets"] = n
        sim.setdefault("targets", {})["num_targets"] = n
    if "random_seed" in params:
        sim["random_seed"] = int(params["random_seed"])
    if "use_catalog" in params:
        sim["use_catalog"] = bool(params["use_catalog"])
    if "catalog_path" in params:
        sim["catalog_path"] = params["catalog_path"]
    if "target_amplitude" in params:
        sim["target_amplitude"] = float(params["target_amplitude"])
    if "target_sigma" in params:
        sim["target_sigma"] = float(params["target_sigma"])

    path = os.path.join(cwd, "webplatform_sim_config.yaml")
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)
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
