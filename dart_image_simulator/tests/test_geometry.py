import numpy as np
import pytest

from dart_sim.geometry import CameraProjection, project_los


def test_camera_minus_z_boresight_maps_to_principal_point():
    camera = CameraProjection(
        focal_length_m=2.6283343,
        pixel_pitch_x_m=13e-6,
        pixel_pitch_y_m=13e-6,
        principal_x=511.5,
        principal_y=511.5,
        axis_x=1,
        axis_y=1,
    )
    xy = project_los(
        np.array([0.0, 0.0, -1.0]),
        np.eye(3),
        camera,
    )
    assert xy == pytest.approx((511.5, 511.5))


def test_camera_to_j2000_transform_direction_is_applied():
    camera = CameraProjection(
        focal_length_m=1.0,
        pixel_pitch_x_m=0.01,
        pixel_pitch_y_m=0.01,
        principal_x=50,
        principal_y=50,
    )
    xy = project_los(np.array([0.01, 0.0, -1.0]), np.eye(3), camera)
    assert xy[0] == pytest.approx(51.0)
    assert xy[1] == pytest.approx(50.0)
