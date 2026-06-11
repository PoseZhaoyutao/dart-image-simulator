"""Pure GUI state conversion helpers, independent of Streamlit."""

from __future__ import annotations

import shlex

import yaml

from .config import load_config


def _mapping(state: dict) -> dict:
    data = {
        "dimensions": [int(state.get("height", 1024)), int(state.get("width", 1024))],
        "exposure_ms": state.get("exposure_ms", 5),
        "seed": state.get("seed"),
        "targets": state.get("targets", []),
    }
    for section in ("camera", "optics", "detector", "psf", "spice", "catalog"):
        if state.get(section):
            data[section] = state[section]
    return data


def state_to_config(state: dict):
    return load_config(_mapping(state))


def state_to_yaml(state: dict) -> str:
    return yaml.safe_dump(_mapping(state), sort_keys=False, allow_unicode=True)


def cli_command(config_path: str, output_dir: str) -> str:
    return (
        "python -m dart_sim.cli simulate --config "
        f"{shlex.quote(config_path)} --output-dir {shlex.quote(output_dir)}"
    ).replace("'output/run 1'", '"output/run 1"')
