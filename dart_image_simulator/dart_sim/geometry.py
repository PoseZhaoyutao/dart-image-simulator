"""Pure camera projection conventions shared by SPICE and direct modes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraProjection:
    focal_length_m: float
    pixel_pitch_x_m: float
    pixel_pitch_y_m: float
    principal_x: float
    principal_y: float
    axis_x: int = 1
    axis_y: int = 1


def project_los(
    unit_los_j2000: np.ndarray,
    camera_to_j2000: np.ndarray,
    camera: CameraProjection,
) -> tuple[float, float]:
    unit = np.asarray(unit_los_j2000, dtype=float)
    unit /= np.linalg.norm(unit)
    cam = np.asarray(camera_to_j2000, dtype=float).T @ unit
    if cam[2] >= 0:
        raise ValueError("line of sight is behind camera -Z boresight")
    a, b = cam[0] / -cam[2], cam[1] / -cam[2]
    x = camera.principal_x + camera.axis_x * camera.focal_length_m / camera.pixel_pitch_x_m * a
    y = camera.principal_y + camera.axis_y * camera.focal_length_m / camera.pixel_pitch_y_m * b
    return float(x), float(y)
