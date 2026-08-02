import json

import yaml

from dart_sim.cli import main


def _cli_spec():
    return {
        "name": "cli_probe",
        "base_config": {
            "input_mode": "direct",
            "dimensions": [32, 32],
            "seed": 20260615,
            "exposure_ms": 5,
            "targets": [
                {
                    "name": "primary",
                    "model": "fixed_pixel",
                    "x": 16,
                    "y": 16,
                    "signal_electrons": 5000,
                }
            ],
        },
        "sweep": [
            {
                "name": "read_noise",
                "path": "detector.read_noise_e",
                "values": [5.0, 10.0],
            }
        ],
    }


def test_experiment_run_cli_writes_outputs(tmp_path, capsys):
    config_path = tmp_path / "experiment.yaml"
    output_dir = tmp_path / "out"
    config_path.write_text(yaml.safe_dump(_cli_spec()), encoding="utf-8")

    exit_code = main(
        [
            "experiment",
            "run",
            "--config",
            str(config_path),
            "--output-dir",
            str(output_dir),
        ]
    )

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert exit_code == 0
    assert payload["operation"] == "run_experiment"
    assert payload["case_count"] == 2
    assert (output_dir / "case_summary.csv").exists()
