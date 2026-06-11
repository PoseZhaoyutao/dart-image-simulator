"""Provider-independent SPICE scene geometry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .geometry import CameraProjection, project_los


class GeometryProvider(Protocol):
    def state(self, target, et, frame, abcorr, observer) -> np.ndarray: ...
    def transform(self, source, destination, et) -> np.ndarray: ...


@dataclass(frozen=True)
class SpiceScene:
    observer: str
    camera_frame: str
    inertial_frame: str
    aberration: str
    camera: CameraProjection


@dataclass(frozen=True)
class SpiceTargetGeometry:
    name: str
    et: float
    x: float
    y: float
    range_km: float
    range_rate_km_s: float
    state_j2000: tuple[float, ...]


def target_geometry(
    provider: GeometryProvider,
    scene: SpiceScene,
    targets: list[str] | tuple[str, ...],
    *,
    et: float,
) -> tuple[SpiceTargetGeometry, ...]:
    transform = provider.transform(scene.camera_frame, scene.inertial_frame, et)
    rows = []
    for target in targets:
        state = np.asarray(
            provider.state(
                target,
                et,
                scene.inertial_frame,
                scene.aberration,
                scene.observer,
            ),
            dtype=float,
        )
        position, velocity = state[:3], state[3:6]
        distance = float(np.linalg.norm(position))
        unit = position / distance
        xy = project_los(unit, transform, scene.camera)
        rows.append(
            SpiceTargetGeometry(
                name=str(target),
                et=float(et),
                x=xy[0],
                y=xy[1],
                range_km=distance,
                range_rate_km_s=float(np.dot(position, velocity) / distance),
                state_j2000=tuple(float(value) for value in state),
            )
        )
    return tuple(rows)
