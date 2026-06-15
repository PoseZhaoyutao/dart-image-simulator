from copy import deepcopy

import pytest

from dart_sim.experiments import expand_cases, load_experiment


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
