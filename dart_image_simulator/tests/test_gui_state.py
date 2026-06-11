from pathlib import Path

from dart_sim.gui_state import (
    cli_command,
    raw_controls_visible,
    state_to_config,
    state_to_yaml,
)
from dart_sim.models import TaskCapabilities


def test_gui_state_round_trips_multiple_targets_and_cli():
    state = {
        "preset": "custom",
        "width": 64,
        "height": 64,
        "exposure_ms": 5,
        "seed": 11,
        "targets": [
            {"name": "A", "model": "fixed_pixel", "x": 20.25, "y": 30.75},
            {"name": "B", "model": "spice", "target": "120065803"},
        ],
    }
    config = state_to_config(state)
    assert len(config.targets) == 2
    text = state_to_yaml(state)
    assert "exposure_ms: 5" in text
    command = cli_command("config.yaml", "output/run 1")
    assert "dart_sim.cli simulate" in command
    assert '"output/run 1"' in command


def test_gui_state_round_trips_timeline_and_observability(tmp_path: Path):
    state = {
        "width": 64,
        "height": 32,
        "exposure": {"sequence_ms": [1, 5, 100]},
        "seed": 12,
        "timeline": {
            "start_epoch_utc": "2022-09-26T23:14:00Z",
            "cadence_s": 0.2,
            "frame_count": 3,
        },
        "observability": {
            "detection_product": "raw_dn",
            "detection_threshold_snr": 7.0,
        },
        "targets": [
            {"name": "manual", "model": "fixed_pixel", "x": 10, "y": 12},
            {"name": "spice", "model": "spice", "target": "120065803"},
        ],
    }

    config = state_to_config(state, base_dir=tmp_path)
    text = state_to_yaml(state)

    assert config.exposure.seconds == (0.001, 0.005, 0.1)
    assert config.timeline.frame_count == 3
    assert config.observability.detection_product == "raw_dn"
    assert "sequence_ms" in text


def test_raw_controls_are_capability_gated():
    assert raw_controls_visible(TaskCapabilities(real_raw=True))
    assert not raw_controls_visible(TaskCapabilities(real_raw=False))
