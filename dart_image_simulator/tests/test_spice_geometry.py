import numpy as np
import pytest

from dart_sim.geometry import CameraProjection
from dart_sim.spice_geometry import SpiceScene, target_geometry


class FakeProvider:
    def state(self, target, et, frame, abcorr, observer):
        assert frame == "J2000"
        assert abcorr == "LT+S"
        return np.array([0.0, 0.0, -1000.0, 1.0, 0.0, 0.0])

    def transform(self, source, destination, et):
        assert source == "DART_DRACO"
        assert destination == "J2000"
        return np.eye(3)


def test_spice_geometry_projects_multiple_targets_with_float_truth():
    scene = SpiceScene(
        observer="-135",
        camera_frame="DART_DRACO",
        inertial_frame="J2000",
        aberration="LT+S",
        camera=CameraProjection(1.0, 0.01, 0.01, 50.5, 50.5),
    )
    rows = target_geometry(FakeProvider(), scene, ["DID", "DIM"], et=10.0)
    assert [row.name for row in rows] == ["DID", "DIM"]
    assert rows[0].x == pytest.approx(50.5)
    assert rows[0].range_km == pytest.approx(1000)


class MissingAttitude(FakeProvider):
    def transform(self, source, destination, et):
        raise RuntimeError("coverage gap")


def test_spice_geometry_does_not_silently_fallback():
    scene = SpiceScene(
        observer="-135",
        camera_frame="DART_DRACO",
        inertial_frame="J2000",
        aberration="LT+S",
        camera=CameraProjection(1, 0.01, 0.01, 50, 50),
    )
    with pytest.raises(RuntimeError, match="coverage gap"):
        target_geometry(MissingAttitude(), scene, ["DID"], et=10)
