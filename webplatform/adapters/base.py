"""Declarative adapter describing how to run one workflow stage.

An adapter wraps an *existing* module entry point. It never modifies the module:
it only builds the argv, optionally writes a per-run config file, declares which
output files to snapshot, and lists canonical input paths to validate first.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

# (glob, artifact_type) where artifact_type in {image, figure, table, report, data, bulk}
OutputGlob = tuple[str, str]


@dataclass
class Adapter:
    key: str
    title: str
    stage_no: int
    # Build the subprocess argv. `internal=True` adapters return [] (run in-process).
    build_argv: Callable[..., list[str]]
    # Directory the subprocess runs in (relative to PROJECT_ROOT or absolute).
    cwd_rel: str = "."
    # Globs are relative to the resolved cwd; snapshotted on exit 0.
    output_globs: list[OutputGlob] = field(default_factory=list)
    # Canonical input paths (relative to PROJECT_ROOT) that must exist before run.
    expects_inputs: list[str] = field(default_factory=list)
    # Optional: write a per-run config file; returns its path (added to argv by build_argv).
    config_writer: Optional[Callable[[dict, str], str]] = None
    # In-process stages (no subprocess) set this; runner calls it instead of spawning.
    run_internal: Optional[Callable[..., None]] = None
    internal: bool = False
