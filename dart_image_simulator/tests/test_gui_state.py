from dart_sim.gui_state import cli_command, state_to_config, state_to_yaml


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
