"""Multi-target floating-point image simulator."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from .detector import apply_detector
from .models import SimulationConfig, TargetConfig
from .photometry import electrons_from_magnitude
from .psf import render_psf
from .snr import snr_budget


@dataclass(frozen=True)
class TargetTruth:
    name: str
    kind: str
    catalog_id: str
    ra_deg: float | None
    dec_deg: float | None
    epoch_utc: str | None
    source_magnitude: float | None
    converted_magnitude: float | None
    x: float
    y: float
    total_electrons: float
    expected_electrons: float
    in_frame: bool
    in_fov: bool
    snr: float | None
    snr_valid: bool
    detectable: bool
    rendered: bool
    rejection_reason: str
    saturated: bool
    nearest_separation_px: float
    blended: bool
    blend_group: int


@dataclass(frozen=True)
class SimulatedFrame:
    index: int
    exposure_s: float
    image: np.ndarray
    targets: tuple[TargetTruth, ...]


@dataclass(frozen=True)
class SimulationResult:
    config: SimulationConfig
    frames: tuple[SimulatedFrame, ...]


def _target_xy(target: TargetConfig, frame_index: int) -> tuple[float, float] | None:
    if target.model == "fixed_pixel":
        return float(target.x), float(target.y)
    if target.model == "pixel_trajectory":
        points = {int(point[0]): (point[1], point[2]) for point in target.trajectory or ()}
        return points.get(frame_index)
    return None


def _flux(target: TargetConfig, exposure: float, config: SimulationConfig) -> float:
    if target.signal_electrons is not None:
        return target.signal_electrons
    if target.signal_electrons_per_s is not None:
        return target.signal_electrons_per_s * exposure
    if target.apparent_magnitude is not None:
        o = config.optics
        return electrons_from_magnitude(
            target.apparent_magnitude,
            exposure,
            o.aperture_m,
            o.throughput,
            o.quantum_efficiency,
            o.zero_mag_photon_flux_m2_s,
        )
    return 1000.0 * exposure


def _effective_psf(target: TargetConfig, config: SimulationConfig):
    psf = target.psf or config.psf
    if psf.model != "airy":
        return psf
    scale_px = (
        psf.wavelength_m
        * config.optics.focal_length_m
        / config.optics.aperture_m
        / (config.camera.pixel_pitch_um * 1e-6)
    )
    return replace(psf, sigma_px=scale_px)


class Simulator:
    def __init__(self, config: SimulationConfig):
        self.config = config

    def run(self) -> SimulationResult:
        cfg = self.config
        shape = (cfg.camera.height, cfg.camera.width)
        frames = []
        for frame_index, exposure in enumerate(cfg.exposure.seconds):
            positions = [_target_xy(target, frame_index) for target in cfg.targets]
            scene = np.zeros(shape, dtype=np.float64)
            truths = []
            for target_index, (target, position) in enumerate(zip(cfg.targets, positions)):
                if position is None:
                    continue
                x, y = position
                flux = _flux(target, exposure, cfg)
                psf = _effective_psf(target, cfg)
                budget = snr_budget(
                    flux,
                    exposure,
                    cfg.detector,
                    cfg.observability,
                )
                separations = [
                    math.hypot(x - other[0], y - other[1])
                    for idx, other in enumerate(positions)
                    if idx != target_index and other is not None
                ]
                nearest = min(separations, default=float("inf"))
                overlap_limit = 4.0 * psf.sigma_px
                in_frame = 0 <= x < shape[1] and 0 <= y < shape[0]
                detectable = budget.detectable
                rendered = target.kind != "star" or (in_frame and detectable)
                if rendered:
                    scene += render_psf(shape, (x, y), flux, psf)
                rejection_reason = ""
                if target.kind == "star":
                    if not in_frame:
                        rejection_reason = "outside_fov"
                    elif not detectable:
                        rejection_reason = "below_snr_threshold"
                truths.append(
                    TargetTruth(
                        name=target.name,
                        kind=target.kind,
                        catalog_id=target.catalog_id or (
                            target.name if target.kind == "star" else ""
                        ),
                        ra_deg=target.ra_deg,
                        dec_deg=target.dec_deg,
                        epoch_utc=target.epoch_utc,
                        source_magnitude=target.source_magnitude,
                        converted_magnitude=(
                            target.converted_magnitude
                            if target.converted_magnitude is not None
                            else target.apparent_magnitude
                        ),
                        x=x,
                        y=y,
                        total_electrons=flux,
                        expected_electrons=flux,
                        in_frame=in_frame,
                        in_fov=in_frame,
                        snr=budget.snr,
                        snr_valid=budget.snr_valid,
                        detectable=detectable,
                        rendered=rendered,
                        rejection_reason=rejection_reason,
                        saturated=budget.saturated,
                        nearest_separation_px=nearest,
                        blended=nearest <= overlap_limit,
                        blend_group=1 if nearest <= overlap_limit else target_index + 1,
                    )
                )
            image = apply_detector(
                scene,
                exposure,
                cfg.detector,
                seed=None if cfg.seed is None else cfg.seed + frame_index,
            )
            frames.append(SimulatedFrame(frame_index, exposure, image, tuple(truths)))
        return SimulationResult(cfg, tuple(frames))
