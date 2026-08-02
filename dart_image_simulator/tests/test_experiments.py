import csv
import json
from copy import deepcopy
from pathlib import Path

import pytest

from dart_sim import Simulator, prepare_config
from dart_sim.experiments import expand_cases, load_experiment, run_experiment
from dart_sim.io import write_run


def _base_config():
    return {
        "input_mode": "direct",
        "dimensions": [32, 32],
        "seed": 20260615,
        "exposure_ms": 5,
        "targets": [
            {
                "name": "primary",
                "model": "fixed_pixel",
                "x": 12.0,
                "y": 16.0,
                "apparent_magnitude": 8.0,
                "distance_km": 100000.0,
                "radius_km": 0.08,
            }
        ],
    }


def test_load_experiment_expands_cartesian_cases():
    spec = load_experiment(
        {
            "name": "cartesian_probe",
            "base_config": _base_config(),
            "sweep": [
                {
                    "name": "primary_mag",
                    "target": "primary",
                    "path": "apparent_magnitude",
                    "values": [8.0, 10.0],
                },
                {
                    "name": "read_noise",
                    "path": "detector.read_noise_e",
                    "values": [5.0, 12.0],
                },
            ],
        }
    )

    cases = expand_cases(spec)

    assert [case["case_index"] for case in cases] == [0, 1, 2, 3]
    assert cases[0]["axis_values"] == {"primary_mag": 8.0, "read_noise": 5.0}
    assert cases[-1]["axis_values"] == {"primary_mag": 10.0, "read_noise": 12.0}
    assert cases[0]["config"]["targets"][0]["apparent_magnitude"] == 8.0
    assert cases[-1]["config"]["targets"][0]["apparent_magnitude"] == 10.0
    assert cases[-1]["config"]["detector"]["read_noise_e"] == 12.0


def test_expand_cases_does_not_mutate_base_config():
    original = _base_config()
    before = deepcopy(original)
    spec = load_experiment(
        {
            "name": "mutation_probe",
            "base_config": original,
            "sweep": [
                {
                    "name": "distance",
                    "target": "primary",
                    "path": "distance_km",
                    "values": [100000.0, 50000.0],
                }
            ],
        }
    )

    expand_cases(spec)

    assert original == before


@pytest.mark.parametrize(
    "bad_spec, match",
    [
        (
            {
                "name": "bad",
                "base_config": _base_config(),
                "sweep": [
                    {"name": "x", "path": "detector.nope", "values": [1]},
                ],
            },
            "unsupported sweep path",
        ),
        (
            {
                "name": "bad",
                "base_config": _base_config(),
                "sweep": [
                    {"name": "dup", "path": "detector.read_noise_e", "values": [1]},
                    {"name": "dup", "path": "detector.gain_e_per_dn", "values": [2]},
                ],
            },
            "duplicate sweep axis",
        ),
        (
            {
                "name": "bad",
                "base_config": _base_config(),
                "sweep": [
                    {
                        "name": "missing_target",
                        "target": "secondary",
                        "path": "apparent_magnitude",
                        "values": [9],
                    }
                ],
            },
            "target not found",
        ),
    ],
)
def test_load_experiment_rejects_invalid_axes(bad_spec, match):
    with pytest.raises(ValueError, match=match):
        load_experiment(bad_spec)


def test_target_truth_records_midpoint_distance(tmp_path):
    cfg = prepare_config(
        {
            "dimensions": [32, 32],
            "exposure_ms": 10,
            "seed": 1,
            "targets": [
                {
                    "name": "approach",
                    "model": "fixed_pixel",
                    "x": 16,
                    "y": 16,
                    "signal_electrons": 5000,
                    "radius_km": 0.08,
                    "distance_km": 1000.0,
                    "range_rate_km_s": -10.0,
                    "reference_epoch_utc": "2000-01-01T12:00:00Z",
                }
            ],
        }
    )

    result = Simulator(cfg).run()
    truth = result.frames[0].targets[0]

    assert truth.distance_km == pytest.approx(999.95)

    paths = write_run(result, tmp_path)
    text = paths["targets"].read_text(encoding="utf-8")
    assert "distance_km" in text
    assert "999.95" in text


def _experiment_spec():
    return {
        "name": "moving_sweep",
        "base_config": {
            "input_mode": "direct",
            "dimensions": [48, 48],
            "seed": 20260615,
            "exposure_ms": 20,
            "timeline": {
                "start_epoch_utc": "2022-09-26T23:14:00Z",
                "cadence_s": 0.25,
                "frame_count": 3,
                "integration_samples": 3,
            },
            "detector": {"read_noise_e": 5.0, "gain_e_per_dn": 15.0},
            "observability": {"detection_threshold_snr": 5.0},
            "targets": [
                {
                    "name": "primary",
                    "model": "fixed_pixel",
                    "x": 12.0,
                    "y": 24.0,
                    "velocity_x_px_s": 2.0,
                    "reference_epoch_utc": "2022-09-26T23:14:00Z",
                    "apparent_magnitude": 6.0,
                    "radius_km": 0.08,
                    "distance_km": 100000.0,
                },
                {
                    "name": "faint",
                    "model": "fixed_pixel",
                    "x": 34.0,
                    "y": 24.0,
                    "signal_electrons": 1.0,
                },
            ],
        },
        "sweep": [
            {
                "name": "primary_mag",
                "target": "primary",
                "path": "apparent_magnitude",
                "values": [6.0, 10.0],
            }
        ],
    }


def _read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_run_experiment_writes_case_products_and_diagnostics(tmp_path):
    result = run_experiment(_experiment_spec(), tmp_path)

    assert len(result.cases) == 2
    assert (tmp_path / "experiment_manifest.json").exists()
    assert (tmp_path / "case_summary.csv").exists()
    assert (tmp_path / "snr_diagnostics.csv").exists()
    assert (tmp_path / "cases" / result.cases[0].case_id / "sequence_index.csv").exists()
    assert (
        tmp_path
        / "cases"
        / result.cases[0].case_id
        / "fits"
        / "detector_float_cube.fits"
    ).exists()

    summary = _read_csv(tmp_path / "case_summary.csv")
    diagnostics = _read_csv(tmp_path / "snr_diagnostics.csv")
    manifest = json.loads((tmp_path / "experiment_manifest.json").read_text(encoding="utf-8"))

    assert [row["primary_mag"] for row in summary] == ["6.0", "10.0"]
    assert all(row["status"] == "ok" for row in summary)
    assert any(
        row["target_name"] == "faint" and row["rendered"] == "False"
        for row in diagnostics
    )
    assert manifest["name"] == "moving_sweep"
    assert manifest["case_count"] == 2


def test_run_experiment_continue_records_failed_case(tmp_path):
    spec = _experiment_spec()
    spec["case_error_policy"] = "continue"
    spec["sweep"] = [
        {
            "name": "bad_read_noise",
            "path": "detector.read_noise_e",
            "values": [5.0, -1.0],
        }
    ]

    result = run_experiment(spec, tmp_path)
    failed = _read_csv(tmp_path / "failed_cases.csv")
    summary = _read_csv(tmp_path / "case_summary.csv")

    assert len(result.cases) == 2
    assert [case.status for case in result.cases] == ["ok", "failed"]
    assert len(summary) == 1
    assert len(failed) == 1
    assert failed[0]["case_index"] == "1"
    assert "read_noise_e" in failed[0]["error"]


def test_run_experiment_service_returns_service_result(tmp_path):
    from dart_sim.services import run_experiment_service

    service = run_experiment_service(_experiment_spec(), tmp_path)

    assert service.operation == "run_experiment"
    assert service.ok
    assert service.data["case_count"] == 2
    assert service.data["result"].output_dir == tmp_path


def test_public_experiment_exports_exist():
    from dart_sim import ExperimentSpec, SweepAxis

    assert ExperimentSpec.__name__ == "ExperimentSpec"
    assert SweepAxis.__name__ == "SweepAxis"


def test_example_experiment_configs_load():
    root = Path(__file__).resolve().parents[1]
    for relative in [
        "configs/experiments/moving_multi_target_sweep.yaml",
        "configs/experiments/range_magnitude_camera_sweep.yaml",
    ]:
        spec = load_experiment(root / relative)
        assert spec.name
        assert spec.sweep
