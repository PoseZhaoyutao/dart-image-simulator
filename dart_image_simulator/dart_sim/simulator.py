"""Multi-target floating-point image simulator."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any

import numpy as np

from .detector import simulate_detector_products
from .extended import RESOLVED_THRESHOLD_PX, angular_radius_px, render_resolved_body
from .geometry import CameraProjection, project_los
from .models import SimulationConfig, TargetConfig
from .photometry import AU_KM, apparent_magnitude_reflected, electrons_from_magnitude
from .psf import render_psf
from .signal_budget import sky_electrons_per_px
from .snr import snr_budget
from .spice_backend import SpicePyProvider
from .timeline import FrameTiming, build_timeline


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
    psf_model: str
    resolved: bool = False
    angular_radius_px: float = 0.0
    distance_km: float | None = None
    valid: bool = True


@dataclass(frozen=True)
class SimulatedFrame:
    index: int
    exposure_s: float
    image: np.ndarray
    scene_float: np.ndarray
    detector_float: np.ndarray
    raw_dn: np.ndarray
    targets: tuple[TargetTruth, ...]
    start_utc: datetime | None = None
    midpoint_utc: datetime | None = None
    end_utc: datetime | None = None
    valid: bool = True
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class SimulationResult:
    config: SimulationConfig
    frames: tuple[SimulatedFrame, ...]


class FrameSimulationError(RuntimeError):
    pass


def _parse_epoch(value: str | None, fallback: datetime) -> datetime:
    if value is None:
        return fallback
    text = value.replace("Z", "+00:00")
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _projection(config: SimulationConfig) -> CameraProjection:
    pitch = config.camera.pixel_pitch_um * 1e-6
    return CameraProjection(
        focal_length_m=config.optics.focal_length_m,
        pixel_pitch_x_m=pitch,
        pixel_pitch_y_m=pitch,
        principal_x=(
            config.camera.principal_x
            if config.camera.principal_x is not None
            else (config.camera.width - 1) / 2
        ),
        principal_y=(
            config.camera.principal_y
            if config.camera.principal_y is not None
            else (config.camera.height - 1) / 2
        ),
    )


def _radec_unit(ra_deg: float, dec_deg: float) -> np.ndarray:
    ra = math.radians(ra_deg)
    dec = math.radians(dec_deg)
    cos_dec = math.cos(dec)
    return np.array(
        [cos_dec * math.cos(ra), cos_dec * math.sin(ra), math.sin(dec)],
        dtype=float,
    )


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


def _constant_frame_electrons(
    target: TargetConfig,
    exposure_s: float,
    config: SimulationConfig,
) -> float | None:
    if target.signal_electrons is not None:
        return target.signal_electrons
    if target.signal_electrons_per_s is not None:
        return target.signal_electrons_per_s * exposure_s
    magnitude = (
        target.converted_magnitude
        if target.converted_magnitude is not None
        else target.apparent_magnitude
    )
    if magnitude is None:
        return None
    optics = config.optics
    return electrons_from_magnitude(
        magnitude,
        exposure_s,
        optics.aperture_m,
        optics.throughput,
        optics.quantum_efficiency,
        optics.zero_mag_photon_flux_m2_s,
    )


class Simulator:
    def __init__(self, config: SimulationConfig, *, geometry_provider=None):
        self.config = config
        self.geometry_provider = geometry_provider

    def _provider(self):
        if self.geometry_provider is not None:
            return self.geometry_provider, False
        if not any(target.model == "spice" for target in self.config.targets):
            return None, False
        if not self.config.spice.meta_kernel:
            raise ValueError("SPICE targets require spice.meta_kernel")
        return SpicePyProvider([Path(self.config.spice.meta_kernel)]), True

    def _transform(
        self,
        provider,
        sample_time: datetime,
        cache: dict[float, np.ndarray],
    ) -> tuple[float, np.ndarray]:
        if provider is None:
            return sample_time.timestamp(), np.eye(3)
        et = float(provider.to_et(sample_time))
        if et not in cache:
            cache[et] = np.asarray(
                provider.transform(
                    self.config.spice.camera_frame,
                    self.config.spice.inertial_frame,
                    et,
                ),
                dtype=float,
            )
        return et, cache[et]

    def _sample_position(
        self,
        target: TargetConfig,
        frame: FrameTiming,
        sample_time: datetime,
        provider,
        transform_cache: dict[float, np.ndarray],
    ) -> tuple[float, float, float | None, float | None]:
        # Returns (x, y, et, distance_km). distance_km is the observer-target
        # range when the geometry provides it (spice), else None.
        if target.model == "fixed_pixel":
            reference = _parse_epoch(target.reference_epoch_utc, frame.start_utc)
            elapsed = (sample_time - reference).total_seconds()
            x = (
                float(target.x)
                + target.velocity_x_px_s * elapsed
                + 0.5 * target.acceleration_x_px_s2 * elapsed**2
            )
            y = (
                float(target.y)
                + target.velocity_y_px_s * elapsed
                + 0.5 * target.acceleration_y_px_s2 * elapsed**2
            )
            return x, y, None, None
        if target.model == "pixel_trajectory":
            points = {
                int(point[0]): (float(point[1]), float(point[2]))
                for point in target.trajectory or ()
            }
            if frame.index not in points:
                raise ValueError(f"trajectory has no point for frame {frame.index}")
            return (*points[frame.index], None, None)

        et, transform = self._transform(provider, sample_time, transform_cache)
        if target.model == "inertial_direction":
            x, y = project_los(np.asarray(target.direction), transform, _projection(self.config))
            return x, y, et, None
        if target.model == "radec":
            reference = _parse_epoch(target.reference_epoch_utc, frame.start_utc)
            elapsed = (sample_time - reference).total_seconds()
            ra_deg = (float(target.ra_deg) + target.ra_rate_deg_s * elapsed) % 360.0
            dec_deg = float(target.dec_deg) + target.dec_rate_deg_s * elapsed
            x, y = project_los(
                _radec_unit(ra_deg, dec_deg),
                transform,
                _projection(self.config),
            )
            return x, y, et, None
        if provider is None:
            raise ValueError("SPICE target requires a geometry provider")
        state = np.asarray(
            provider.state(
                target.spice_target,
                et,
                self.config.spice.inertial_frame,
                self.config.spice.aberration,
                self.config.spice.observer,
            ),
            dtype=float,
        )
        position = state[:3]
        distance_km = float(np.linalg.norm(position))
        unit = position / distance_km
        x, y = project_los(unit, transform, _projection(self.config))
        return x, y, et, distance_km

    def _reflected_electrons(
        self,
        target: TargetConfig,
        exposure_s: float,
        provider,
        et: float,
    ) -> float:
        target_state = np.asarray(
            provider.state(
                target.spice_target,
                et,
                self.config.spice.inertial_frame,
                self.config.spice.aberration,
                self.config.spice.observer,
            ),
            dtype=float,
        )
        sun_state = np.asarray(
            provider.state(
                "SUN",
                et,
                self.config.spice.inertial_frame,
                self.config.spice.aberration,
                target.spice_target,
            ),
            dtype=float,
        )
        target_to_sun = sun_state[:3]
        target_to_observer = -target_state[:3]
        cosine = float(
            np.dot(target_to_sun, target_to_observer)
            / np.linalg.norm(target_to_sun)
            / np.linalg.norm(target_to_observer)
        )
        magnitude = apparent_magnitude_reflected(
            sun_magnitude=self.config.spice.sun_magnitude,
            albedo=target.albedo,
            radius_km=float(target.radius_km),
            heliocentric_au=float(np.linalg.norm(target_to_sun) / AU_KM),
            observer_distance_km=float(np.linalg.norm(target_state[:3])),
            phase_angle_rad=float(np.arccos(np.clip(cosine, -1.0, 1.0))),
            phase_law=self.config.spice.phase_law,
        )
        optics = self.config.optics
        return electrons_from_magnitude(
            magnitude,
            exposure_s,
            optics.aperture_m,
            optics.throughput,
            optics.quantum_efficiency,
            optics.zero_mag_photon_flux_m2_s,
        )

    def _invalid_truth(self, target: TargetConfig, message: str) -> TargetTruth:
        return TargetTruth(
            name=target.name,
            kind=target.kind,
            catalog_id=target.catalog_id or "",
            ra_deg=target.ra_deg,
            dec_deg=target.dec_deg,
            epoch_utc=target.epoch_utc,
            source_magnitude=target.source_magnitude,
            converted_magnitude=target.converted_magnitude,
            x=float("nan"),
            y=float("nan"),
            total_electrons=0.0,
            expected_electrons=0.0,
            in_frame=False,
            in_fov=False,
            snr=None,
            snr_valid=False,
            detectable=False,
            rendered=False,
            rejection_reason=message,
            saturated=False,
            nearest_separation_px=float("inf"),
            blended=False,
            blend_group=0,
            psf_model=(target.psf or self.config.psf).model,
            distance_km=None,
            valid=False,
        )

    def _run_frame(self, frame: FrameTiming, provider) -> SimulatedFrame:
        cfg = self.config
        shape = (cfg.camera.height, cfg.camera.width)
        scene = np.zeros(shape, dtype=np.float64)
        sky_per_px = sky_electrons_per_px(
            cfg.observability.sky_e_per_px_s, frame.exposure_s
        )
        if sky_per_px > 0:
            scene += sky_per_px
        pixel_scale_rad = (cfg.camera.pixel_pitch_um * 1e-6) / cfg.optics.focal_length_m
        transform_cache: dict[float, np.ndarray] = {}
        resolved: list[dict[str, Any]] = []
        invalid_truths: list[TargetTruth] = []

        for target in cfg.targets:
            if target.visibility_start is not None and frame.index < target.visibility_start:
                continue
            if target.visibility_end is not None and frame.index > target.visibility_end:
                continue
            try:
                positions = []
                contributions = []
                ets = []
                sample_distances = []
                constant_electrons = _constant_frame_electrons(
                    target,
                    frame.exposure_s,
                    cfg,
                )
                for sample_time, weight in zip(frame.sample_times, frame.weights):
                    x, y, et, dist_km = self._sample_position(
                        target,
                        frame,
                        sample_time,
                        provider,
                        transform_cache,
                    )
                    positions.append((x, y))
                    ets.append(et)
                    sample_distances.append(dist_km)
                    if constant_electrons is not None:
                        sample_electrons = constant_electrons
                    elif (
                        target.model == "spice"
                        and target.radius_km is not None
                        and provider is not None
                        and et is not None
                    ):
                        sample_electrons = self._reflected_electrons(
                            target,
                            frame.exposure_s,
                            provider,
                            et,
                        )
                    else:
                        sample_electrons = 1000.0 * frame.exposure_s
                    contributions.append(sample_electrons * weight)
            except Exception as error:
                if target.on_error == "skip_target":
                    continue
                if target.on_error == "mark_invalid":
                    invalid_truths.append(self._invalid_truth(target, str(error)))
                    continue
                if target.on_error == "fail_frame":
                    raise FrameSimulationError(
                        f"{target.name}: {error}"
                    ) from error
                raise

            midpoint_index = min(
                range(len(frame.sample_times)),
                key=lambda index: abs(
                    (frame.sample_times[index] - frame.midpoint_utc).total_seconds()
                ),
            )
            truth_x, truth_y = positions[midpoint_index]
            # Observer-target range for this frame. Prefer an explicit distance;
            # otherwise use the SPICE-derived range already computed during
            # position sampling (no extra ephemeris call). A manual range-rate
            # lets the range evolve so an approach grows the body and brightens
            # it as the inverse square of distance.
            distance_km = target.distance_km
            if distance_km is None:
                distance_km = sample_distances[midpoint_index]
            if (
                target.distance_km is not None
                and target.range_rate_km_s
                and distance_km is not None
            ):
                reference = _parse_epoch(target.reference_epoch_utc, frame.start_utc)
                elapsed = (frame.midpoint_utc - reference).total_seconds()
                effective = max(distance_km + target.range_rate_km_s * elapsed, 1e-6)
                flux_factor = (distance_km / effective) ** 2
                contributions = [value * flux_factor for value in contributions]
                distance_km = effective
            total_electrons = float(sum(contributions))
            budget = snr_budget(
                total_electrons,
                frame.exposure_s,
                cfg.detector,
                cfg.observability,
            )
            in_frame = 0 <= truth_x < shape[1] and 0 <= truth_y < shape[0]
            # Both catalog stars and mission/manual targets are gated by the
            # imaging criterion: a source whose SNR (from magnitude/electrons,
            # exposure and gain) is below threshold, or that falls outside the
            # field of view, cannot produce an actual point and is not rendered.
            rendered = in_frame and budget.detectable
            reason = ""
            if not in_frame:
                reason = "outside_fov"
            elif not budget.detectable:
                reason = "below_snr_threshold"
            # If the body is resolved at this range it must be rendered as an
            # extended disk, not a point (e.g. near DART impact).
            ang_px = angular_radius_px(target.radius_km, distance_km, pixel_scale_rad)
            is_extended = rendered and ang_px >= RESOLVED_THRESHOLD_PX
            resolved.append(
                {
                    "target": target,
                    "positions": positions,
                    "contributions": contributions,
                    "x": truth_x,
                    "y": truth_y,
                    "total_electrons": total_electrons,
                    "budget": budget,
                    "in_frame": in_frame,
                    "rendered": rendered,
                    "reason": reason,
                    "psf": _effective_psf(target, cfg),
                    "extended": is_extended,
                    "ang_px": ang_px,
                    "distance_km": distance_km,
                }
            )

        positions = [(entry["x"], entry["y"]) for entry in resolved]
        truths = []
        for target_index, entry in enumerate(resolved):
            target = entry["target"]
            psf = entry["psf"]
            if entry["rendered"]:
                if entry["extended"]:
                    # Resolved body: render one limb-darkened disk of the true
                    # angular size at the midpoint position, carrying all flux.
                    scene += render_resolved_body(
                        shape,
                        (entry["x"], entry["y"]),
                        entry["ang_px"],
                        entry["total_electrons"],
                        psf_sigma_px=psf.sigma_px,
                    )
                else:
                    for position, electrons in zip(
                        entry["positions"],
                        entry["contributions"],
                    ):
                        scene += render_psf(shape, position, electrons, psf)
            separations = [
                math.hypot(entry["x"] - other[0], entry["y"] - other[1])
                for index, other in enumerate(positions)
                if index != target_index
            ]
            nearest = min(separations, default=float("inf"))
            overlap_limit = 4.0 * psf.sigma_px
            budget = entry["budget"]
            truths.append(
                TargetTruth(
                    name=target.name,
                    kind=target.kind,
                    catalog_id=target.catalog_id
                    or (target.name if target.kind == "star" else ""),
                    ra_deg=target.ra_deg,
                    dec_deg=target.dec_deg,
                    epoch_utc=target.epoch_utc
                    or frame.midpoint_utc.isoformat().replace("+00:00", "Z"),
                    source_magnitude=target.source_magnitude,
                    converted_magnitude=target.converted_magnitude
                    if target.converted_magnitude is not None
                    else target.apparent_magnitude,
                    x=entry["x"],
                    y=entry["y"],
                    total_electrons=entry["total_electrons"],
                    expected_electrons=entry["total_electrons"],
                    in_frame=entry["in_frame"],
                    in_fov=entry["in_frame"],
                    snr=budget.snr,
                    snr_valid=budget.snr_valid,
                    detectable=budget.detectable,
                    rendered=entry["rendered"],
                    rejection_reason=entry["reason"],
                    saturated=budget.saturated,
                    nearest_separation_px=nearest,
                    blended=nearest <= overlap_limit,
                    blend_group=(
                        1 if nearest <= overlap_limit else target_index + 1
                    ),
                    psf_model=psf.model,
                    resolved=entry["extended"],
                    angular_radius_px=entry["ang_px"],
                    distance_km=entry["distance_km"],
                )
            )
        truths.extend(invalid_truths)
        products = simulate_detector_products(
            scene,
            frame.exposure_s,
            cfg.detector,
            seed=None if cfg.seed is None else cfg.seed + frame.index,
            deterministic=cfg.deterministic,
        )
        return SimulatedFrame(
            index=frame.index,
            exposure_s=frame.exposure_s,
            image=products.detector_float,
            scene_float=products.scene_float,
            detector_float=products.detector_float,
            raw_dn=products.raw_dn,
            targets=tuple(truths),
            start_utc=frame.start_utc,
            midpoint_utc=frame.midpoint_utc,
            end_utc=frame.end_utc,
        )

    def run(self) -> SimulationResult:
        cfg = self.config
        if cfg.timeline.integration_samples > 1 and any(
            (target.psf or cfg.psf).model == "motion"
            for target in cfg.targets
        ):
            raise ValueError(
                "motion PSF and sampled exposure integration would double-count motion"
            )
        timeline = build_timeline(cfg.exposure, cfg.timeline)
        provider, owned = self._provider()
        frames = []
        try:
            for frame in timeline.frames:
                try:
                    frames.append(self._run_frame(frame, provider))
                except FrameSimulationError as error:
                    if cfg.timeline.on_frame_error == "fail_run":
                        raise
                    shape = (cfg.camera.height, cfg.camera.width)
                    err_scene = np.zeros(shape, dtype=np.float64)
                    err_sky = sky_electrons_per_px(
                        cfg.observability.sky_e_per_px_s, frame.exposure_s
                    )
                    if err_sky > 0:
                        err_scene += err_sky
                    products = simulate_detector_products(
                        err_scene,
                        frame.exposure_s,
                        cfg.detector,
                        seed=None if cfg.seed is None else cfg.seed + frame.index,
                        deterministic=cfg.deterministic,
                    )
                    frames.append(
                        SimulatedFrame(
                            index=frame.index,
                            exposure_s=frame.exposure_s,
                            image=products.detector_float,
                            scene_float=products.scene_float,
                            detector_float=products.detector_float,
                            raw_dn=products.raw_dn,
                            targets=(),
                            start_utc=frame.start_utc,
                            midpoint_utc=frame.midpoint_utc,
                            end_utc=frame.end_utc,
                            valid=False,
                            errors=(str(error),),
                        )
                    )
        finally:
            if owned and provider is not None:
                provider.close()
        return SimulationResult(cfg, tuple(frames))
