"""Pure GUI state conversion helpers, independent of Streamlit."""

from __future__ import annotations

import shlex
from pathlib import Path

import yaml

from .config import load_config
from .models import SimulationConfig, TaskCapabilities
from .scene import prepare_config


def _mapping(state: dict) -> dict:
    data = {
        "dimensions": [int(state.get("height", 1024)), int(state.get("width", 1024))],
        "seed": state.get("seed"),
        "targets": state.get("targets", []),
    }
    if "exposure" in state:
        data["exposure"] = state["exposure"]
    else:
        data["exposure_ms"] = state.get("exposure_ms", 5)
    if state.get("input_mode"):
        data["input_mode"] = state["input_mode"]
    for section in (
        "camera",
        "optics",
        "detector",
        "psf",
        "spice",
        "catalog",
        "timeline",
        "observability",
        "capabilities",
    ):
        if state.get(section):
            data[section] = state[section]
    return data


def state_to_config(
    state: dict,
    *,
    base_dir: str | Path | None = None,
):
    del base_dir
    return load_config(_mapping(state))


def state_to_prepared_config(
    state: dict,
    *,
    base_dir: str | Path,
):
    return prepare_config(_mapping(state), base_dir=base_dir)


def state_to_yaml(state: dict) -> str:
    return yaml.safe_dump(_mapping(state), sort_keys=False, allow_unicode=True)


def cli_command(config_path: str, output_dir: str) -> str:
    return (
        "python -m dart_sim.cli simulate --config "
        f"{shlex.quote(config_path)} --output-dir {shlex.quote(output_dir)}"
    ).replace("'output/run 1'", '"output/run 1"')


def raw_controls_visible(
    value: TaskCapabilities | SimulationConfig,
) -> bool:
    capabilities = (
        value.capabilities if isinstance(value, SimulationConfig) else value
    )
    return bool(capabilities.real_raw)
