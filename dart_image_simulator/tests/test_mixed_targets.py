from datetime import datetime, timezone

import numpy as np
import pytest

from dart_sim.config import load_config
from dart_sim.simulator import Simulator


START = "2022-09-26T23:14:00Z"


class FakeGeometryProvider:
    def __init__(self):
        self.state_calls = []
        self.transform_calls = []

    def to_et(self, utc):
        if isinstance(utc, datetime):
            value = utc
        else:
            value = datetime.fromisoformat(str(utc).replace("Z", "+00:00"))
        start = datetime.fromisoformat(START.replace("Z", "+00:00"))
        return (value.astimezone(timezone.utc) - start).total_seconds()

    def state(self, target, et, frame, abcorr, observer):
        self.state_calls.append((str(target), float(et), frame, abcorr, str(observer)))
        if str(target) == "DID":
            return np.array([0.0, 0.0, -1000.0, 0.0, 0.0, 0.0])
        if str(target) == "DIM":
            return np.array([10.0, 0.0, -1000.0, 0.0, 0.0, 0.0])
        raise RuntimeError(f"missing target {target}")

    def transform(self, source, destination, et):
        self.transform_calls.append((source, destination, float(et)))
        return np.eye(3)


def _mixed_config():
    return load_config(
        {
            "dimensions": [64, 64],
            "camera": {"pixel_pitch_um": 1000},
            "optics": {"focal_length_m": 0.1},
            "exposure_ms": 100,
            "timeline": {
                "start_epoch_utc": START,
                "cadence_s": 1.0,
                "frame_count": 2,
                "integration_samples": 3,
            },
            "spice": {
                "observer": "-135",
                "camera_frame": "DART_DRACO",
                "inertial_frame": "J2000",
                "aberration": "LT+S",
            },
            "targets": [
                {
                    "name": "didymos",
                    "model": "spice",
                    "target": "DID",
                    "signal_electrons": 100,
                    "psf": {"model": "gaussian_integrated", "sigma_px": 0.8},
                },
                {
                    "name": "dimorphos",
                    "model": "spice",
                    "target": "DIM",
                    "signal_electrons": 50,
                    "psf": {"model": "moffat", "alpha_px": 1.2, "beta": 3.0},
                },
                {
                    "name": "manual_motion",
                    "model": "fixed_pixel",
                    "x": 10.0,
                    "y": 20.0,
                    "reference_epoch_utc": START,
                    "velocity_x_px_s": 2.0,
                    "velocity_y_px_s": -1.0,
                    "acceleration_x_px_s2": 1.0,
                    "signal_electrons": 40,
                },
                {
                    "name": "manual_radec",
                    "model": "radec",
                    "ra_deg": 0.0,
                    "dec_deg": -90.0,
                    "reference_epoch_utc": START,
                    "ra_rate_deg_s": 0.0,
                    "dec_rate_deg_s": 0.1,
                    "signal_electrons": 30,
                },
            ],
        }
    )


def test_mixed_targets_resolve_at_every_integration_sample():
    provider = FakeGeometryProvider()

    result = Simulator(_mixed_config(), geometry_provider=provider).run()

    assert len(result.frames) == 2
    first = {truth.name: truth for truth in result.frames[0].targets}
    second = {truth.name: truth for truth in result.frames[1].targets}
    assert set(first) == {"didymos", "dimorphos", "manual_motion", "manual_radec"}
    assert first["didymos"].x == pytest.approx(31.5)
    assert first["dimorphos"].x == pytest.approx(32.5)
    assert first["manual_motion"].x == pytest.approx(10.10125)
    assert second["manual_motion"].x == pytest.approx(12.65125)
    assert first["didymos"].psf_model == "gaussian_integrated"
    assert first["dimorphos"].psf_model == "moffat"
    target_calls = [call for call in provider.state_calls if call[0] in {"DID", "DIM"}]
    assert len(target_calls) == 2 * 2 * 3
    assert len(provider.transform_calls) == 2 * 3


class MissingTargetProvider(FakeGeometryProvider):
    def state(self, target, et, frame, abcorr, observer):
        if str(target) == "BAD":
            raise RuntimeError("coverage gap")
        return super().state(target, et, frame, abcorr, observer)


@pytest.mark.parametrize(
    ("policy", "expected_truth", "expected_reason"),
    [
        ("skip_target", False, None),
        ("mark_invalid", True, "coverage gap"),
    ],
)
def test_per_target_error_policies(policy, expected_truth, expected_reason):
    config = load_config(
        {
            "dimensions": [32, 32],
            "spice": {},
            "targets": [
                {
                    "name": "bad",
                    "model": "spice",
                    "target": "BAD",
                    "signal_electrons": 10,
                    "on_error": policy,
                }
            ],
        }
    )

    frame = Simulator(config, geometry_provider=MissingTargetProvider()).run().frames[0]

    assert bool(frame.targets) is expected_truth
    if expected_reason:
        assert expected_reason in frame.targets[0].rejection_reason
        assert not frame.targets[0].valid


def test_fail_run_target_policy_propagates_error():
    config = load_config(
        {
            "dimensions": [32, 32],
            "spice": {},
            "targets": [
                {
                    "name": "bad",
                    "model": "spice",
                    "target": "BAD",
                    "signal_electrons": 10,
                    "on_error": "fail_run",
                }
            ],
        }
    )

    with pytest.raises(RuntimeError, match="coverage gap"):
        Simulator(config, geometry_provider=MissingTargetProvider()).run()


@pytest.mark.parametrize(
    ("frame_policy", "raises"),
    [("continue", False), ("fail_run", True)],
)
def test_fail_frame_respects_batch_frame_policy(frame_policy, raises):
    config = load_config(
        {
            "dimensions": [32, 32],
            "exposure_ms": 5,
            "timeline": {
                "start_epoch_utc": START,
                "cadence_s": 0.1,
                "frame_count": 2,
                "on_frame_error": frame_policy,
            },
            "spice": {},
            "targets": [
                {
                    "name": "bad",
                    "model": "spice",
                    "target": "BAD",
                    "signal_electrons": 10,
                    "on_error": "fail_frame",
                }
            ],
        }
    )

    if raises:
        with pytest.raises(RuntimeError, match="coverage gap"):
            Simulator(config, geometry_provider=MissingTargetProvider()).run()
    else:
        result = Simulator(config, geometry_provider=MissingTargetProvider()).run()
        assert len(result.frames) == 2
        assert all(not frame.valid for frame in result.frames)
        assert all("coverage gap" in frame.errors[0] for frame in result.frames)


def test_motion_kernel_cannot_be_combined_with_sampled_exposure_motion():
    config = load_config(
        {
            "dimensions": [32, 32],
            "exposure_ms": 100,
            "timeline": {"integration_samples": 3},
            "psf": {
                "model": "motion",
                "sigma_px": 1.0,
                "motion_dx_px": 2.0,
            },
            "targets": [
                {
                    "name": "moving",
                    "model": "fixed_pixel",
                    "x": 16,
                    "y": 16,
                    "velocity_x_px_s": 2.0,
                    "signal_electrons": 100,
                }
            ],
        }
    )

    with pytest.raises(ValueError, match="double-count"):
        Simulator(config).run()
