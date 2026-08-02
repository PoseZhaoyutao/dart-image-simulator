"""Immutable configuration models used by the simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
import math


PSF_MODELS = frozenset(
    {
        "gaussian_integrated",
        "gaussian_elliptical",
        "moffat",
        "airy",
        "motion",
        "measured",
    }
)
TARGET_MODELS = frozenset(
    {"fixed_pixel", "pixel_trajectory", "inertial_direction", "radec", "spice"}
)
SOURCE_KINDS = frozenset({"target", "star"})
DETECTION_PRODUCTS = frozenset({"scene_float", "detector_float", "raw_dn"})
DETECTION_MODES = frozenset({"deterministic", "probabilistic"})


def _positive_finite(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


@dataclass(frozen=True)
class CameraConfig:
    width: int = 1024
    height: int = 1024
    pixel_pitch_um: float = 13.0
    principal_x: float | None = None
    principal_y: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.width, bool) or not isinstance(self.width, int):
            raise TypeError("camera width must be an integer")
        if isinstance(self.height, bool) or not isinstance(self.height, int):
            raise TypeError("camera height must be an integer")
        if self.width <= 0:
            raise ValueError("camera width must be positive")
        if self.height <= 0:
            raise ValueError("camera height must be positive")
        _positive_finite(float(self.pixel_pitch_um), "camera pixel_pitch_um")


@dataclass(frozen=True)
class OpticsConfig:
    focal_length_m: float = 2.6283343
    aperture_m: float = 0.20828
    throughput: float = 0.5
    quantum_efficiency: float = 0.5
    zero_mag_photon_flux_m2_s: float = 8.8e9

    def __post_init__(self) -> None:
        for name in (
            "focal_length_m",
            "aperture_m",
            "throughput",
            "quantum_efficiency",
            "zero_mag_photon_flux_m2_s",
        ):
            object.__setattr__(self, name, float(getattr(self, name)))
        _positive_finite(float(self.focal_length_m), "optics focal_length_m")
        _positive_finite(float(self.aperture_m), "optics aperture_m")
        if not math.isfinite(self.throughput) or not 0 < self.throughput <= 1:
            raise ValueError("optics throughput must be in (0, 1]")
        if not math.isfinite(self.quantum_efficiency) or not 0 < self.quantum_efficiency <= 1:
            raise ValueError("optics quantum_efficiency must be in (0, 1]")
        _positive_finite(
            float(self.zero_mag_photon_flux_m2_s),
            "optics zero_mag_photon_flux_m2_s",
        )


@dataclass(frozen=True)
class DetectorConfig:
    gain_e_per_dn: float = 1.0
    read_noise_e: float = 0.0
    dark_current_e_per_s: float = 0.0
    saturation_dn: float = 65535.0
    bias_dn: float = 0.0
    row_fpn_dn: float = 0.0
    row_half_offset_dn: float = 0.0
    column_fpn_dn: float = 0.0
    prnu_fraction: float = 0.0
    hot_pixel_fraction: float = 0.0
    quantize: bool = False
    adc_bits: int = 16

    def __post_init__(self) -> None:
        _positive_finite(float(self.gain_e_per_dn), "detector gain_e_per_dn")
        _positive_finite(float(self.saturation_dn), "detector saturation_dn")
        for name, value in (
            ("read_noise_e", self.read_noise_e),
            ("dark_current_e_per_s", self.dark_current_e_per_s),
            ("row_fpn_dn", self.row_fpn_dn),
            ("row_half_offset_dn", self.row_half_offset_dn),
            ("column_fpn_dn", self.column_fpn_dn),
            ("prnu_fraction", self.prnu_fraction),
            ("hot_pixel_fraction", self.hot_pixel_fraction),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"detector {name} must be non-negative and finite")
        if not math.isfinite(self.bias_dn):
            raise ValueError("detector bias_dn must be finite")
        if isinstance(self.adc_bits, bool) or not 1 <= int(self.adc_bits) <= 32:
            raise ValueError("detector adc_bits must be in [1, 32]")


@dataclass(frozen=True)
class PSFConfig:
    model: str = "gaussian_integrated"
    sigma_px: float = 1.0
    sigma_x_px: float | None = None
    sigma_y_px: float | None = None
    alpha_px: float = 1.0
    beta: float = 2.5
    angle_deg: float = 0.0
    wavelength_m: float = 550e-9
    motion_dx_px: float = 0.0
    motion_dy_px: float = 0.0
    motion_steps: int = 17
    measured_path: str | None = None
    measured_origin_x: float | None = None
    measured_origin_y: float | None = None
    measured_source_pixel_scale: float = 1.0
    measured_target_pixel_scale: float = 1.0
    measured_interpolation: str = "linear"
    measured_negative_policy: str = "clip"

    def __post_init__(self) -> None:
        if self.model not in PSF_MODELS:
            raise ValueError(f"unsupported PSF model: {self.model!r}")
        _positive_finite(float(self.sigma_px), "PSF sigma_px")
        for name, value in (
            ("sigma_x_px", self.sigma_x_px),
            ("sigma_y_px", self.sigma_y_px),
        ):
            if value is not None:
                _positive_finite(float(value), f"PSF {name}")
        _positive_finite(float(self.alpha_px), "PSF alpha_px")
        _positive_finite(float(self.beta), "PSF beta")
        _positive_finite(float(self.wavelength_m), "PSF wavelength_m")
        if not math.isfinite(self.angle_deg):
            raise ValueError("PSF angle_deg must be finite")
        if not math.isfinite(self.motion_dx_px) or not math.isfinite(self.motion_dy_px):
            raise ValueError("PSF motion must be finite")
        if isinstance(self.motion_steps, bool) or int(self.motion_steps) < 2:
            raise ValueError("PSF motion_steps must be at least 2")
        if self.model == "measured" and not self.measured_path:
            raise ValueError("measured PSF requires measured_path")
        if self.measured_interpolation not in {"nearest", "linear", "cubic"}:
            raise ValueError("unsupported measured PSF interpolation")
        if self.measured_negative_policy not in {"clip", "error"}:
            raise ValueError("unsupported measured PSF negative policy")
        _positive_finite(
            float(self.measured_source_pixel_scale),
            "PSF measured_source_pixel_scale",
        )
        _positive_finite(
            float(self.measured_target_pixel_scale),
            "PSF measured_target_pixel_scale",
        )


@dataclass(frozen=True)
class ExposureConfig:
    seconds: tuple[float, ...] = (0.005,)
    mode: str = "scalar"

    def __post_init__(self) -> None:
        if self.mode not in {"scalar", "sequence", "sweep"}:
            raise ValueError(f"unsupported exposure mode: {self.mode!r}")
        if not self.seconds:
            raise ValueError("exposure must contain at least one value")
        for value in self.seconds:
            _positive_finite(float(value), "exposure")
        if self.mode == "scalar" and len(self.seconds) != 1:
            raise ValueError("scalar exposure must contain exactly one value")


@dataclass(frozen=True)
class TimelineConfig:
    start_epoch_utc: str = "2000-01-01T12:00:00Z"
    cadence_s: float | None = None
    frame_count: int | None = None
    duration_s: float | None = None
    allow_overlap: bool = False
    integration_samples: int = 1
    integration_rule: str = "midpoint"
    on_frame_error: str = "fail_run"

    def __post_init__(self) -> None:
        if not isinstance(self.start_epoch_utc, str) or not self.start_epoch_utc.strip():
            raise ValueError("timeline start_epoch_utc must be a non-empty string")
        if self.cadence_s is not None:
            _positive_finite(float(self.cadence_s), "timeline cadence_s")
        if self.frame_count is not None and (
            isinstance(self.frame_count, bool)
            or not isinstance(self.frame_count, int)
            or self.frame_count <= 0
        ):
            raise ValueError("timeline frame_count must be a positive integer")
        if self.duration_s is not None:
            _positive_finite(float(self.duration_s), "timeline duration_s")
        if (
            isinstance(self.integration_samples, bool)
            or not isinstance(self.integration_samples, int)
            or self.integration_samples <= 0
        ):
            raise ValueError("timeline integration_samples must be a positive integer")
        if self.integration_rule not in {"midpoint", "trapezoidal"}:
            raise ValueError(
                "timeline integration_rule must be 'midpoint' or 'trapezoidal'"
            )
        if self.integration_rule == "trapezoidal" and self.integration_samples < 2:
            raise ValueError(
                "trapezoidal integration requires at least two samples"
            )
        if self.on_frame_error not in {"continue", "fail_run"}:
            raise ValueError(
                "timeline on_frame_error must be 'continue' or 'fail_run'"
            )


@dataclass(frozen=True)
class TaskCapabilities:
    simulation: bool = True
    spice: bool = False
    real_raw: bool = False


@dataclass(frozen=True)
class SpiceConfig:
    meta_kernel: str | None = None
    epoch_utc: str | None = None
    observer: str = "-135"
    camera_frame: str = "DART_DRACO"
    inertial_frame: str = "J2000"
    aberration: str = "LT+S"
    attitude_source: str = "ck"
    phase_law: str = "lambert"
    sun_magnitude: float = -26.74


@dataclass(frozen=True)
class ObservabilityConfig:
    detection_product: str = "detector_float"
    detection_threshold_snr: float = 5.0
    detection_mode: str = "deterministic"
    aperture_pixels: float = 25.0
    encircled_energy: float = 1.0
    sky_e_per_px_s: float = 0.0
    residual_prnu_fraction: float = 0.0
    residual_fpn_e_rms_per_px: float = 0.0
    quantization_step_dn: float = 1.0
    probability_curve_width: float = 1.0

    def __post_init__(self) -> None:
        if self.detection_product not in DETECTION_PRODUCTS:
            raise ValueError(
                f"unsupported detection product: {self.detection_product!r}"
            )
        if self.detection_mode not in DETECTION_MODES:
            raise ValueError(f"unsupported detection mode: {self.detection_mode!r}")
        _positive_finite(
            float(self.detection_threshold_snr),
            "observability detection_threshold_snr",
        )
        _positive_finite(
            float(self.aperture_pixels),
            "observability aperture_pixels",
        )
        if (
            not math.isfinite(self.encircled_energy)
            or not 0 < self.encircled_energy <= 1
        ):
            raise ValueError("observability encircled_energy must be in (0, 1]")
        for name, value in (
            ("sky_e_per_px_s", self.sky_e_per_px_s),
            ("residual_prnu_fraction", self.residual_prnu_fraction),
            ("residual_fpn_e_rms_per_px", self.residual_fpn_e_rms_per_px),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(
                    f"observability {name} must be non-negative and finite"
                )
        _positive_finite(
            float(self.quantization_step_dn),
            "observability quantization_step_dn",
        )
        _positive_finite(
            float(self.probability_curve_width),
            "observability probability_curve_width",
        )


@dataclass(frozen=True)
class TargetConfig:
    name: str
    model: str
    kind: str = "target"
    x: float | None = None
    y: float | None = None
    trajectory: tuple[tuple[float, float, float], ...] | None = None
    direction: tuple[float, float, float] | None = None
    spice_target: str | int | None = None
    observer: str | int | None = None
    psf: PSFConfig | None = None
    signal_electrons: float | None = None
    signal_electrons_per_s: float | None = None
    apparent_magnitude: float | None = None
    catalog_id: str | None = None
    ra_deg: float | None = None
    dec_deg: float | None = None
    epoch_utc: str | None = None
    source_magnitude: float | None = None
    converted_magnitude: float | None = None
    radius_km: float | None = None
    albedo: float = 0.15
    # Observer-target range (km). When radius_km and a range are both known
    # (this field, or the SPICE ephemeris in spice mode), the simulator derives
    # the target's angular size and renders a resolved body once it exceeds the
    # point-source threshold instead of an unphysical point near impact.
    distance_km: float | None = None
    # Closing range-rate (km/s; negative = approaching). With distance_km set,
    # the observer-target range evolves as distance(t)=distance0+range_rate*t,
    # so a manual scene can reproduce an approach: the body grows from a point
    # to a resolved disk and brightens as the inverse square of range.
    range_rate_km_s: float = 0.0
    visibility_start: int | None = None
    visibility_end: int | None = None
    reference_epoch_utc: str | None = None
    velocity_x_px_s: float = 0.0
    velocity_y_px_s: float = 0.0
    acceleration_x_px_s2: float = 0.0
    acceleration_y_px_s2: float = 0.0
    ra_rate_deg_s: float = 0.0
    dec_rate_deg_s: float = 0.0
    on_error: str = "fail_run"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("target name must be a non-empty string")
        if self.model not in TARGET_MODELS:
            raise ValueError(f"unsupported target model: {self.model!r}")
        if self.kind not in SOURCE_KINDS:
            raise ValueError(f"unsupported source kind: {self.kind!r}")

        if self.model == "fixed_pixel":
            if self.x is None or self.y is None:
                raise ValueError("fixed_pixel target requires x and y")
            if not math.isfinite(self.x) or not math.isfinite(self.y):
                raise ValueError("fixed_pixel target coordinates must be finite")
        elif self.model == "pixel_trajectory":
            if not self.trajectory:
                raise ValueError("pixel_trajectory target requires trajectory")
            for point in self.trajectory:
                if len(point) != 3 or not all(math.isfinite(value) for value in point):
                    raise ValueError(
                        "pixel_trajectory points must be finite (frame, x, y) triples"
                    )
        elif self.model == "inertial_direction":
            if self.direction is None:
                raise ValueError(
                    "inertial_direction target requires a three-vector direction"
                )
            if (
                len(self.direction) != 3
                or not all(math.isfinite(value) for value in self.direction)
                or not any(value != 0 for value in self.direction)
            ):
                raise ValueError(
                    "inertial_direction target requires a finite nonzero three-vector"
                )
        elif self.model == "radec":
            if self.ra_deg is None or self.dec_deg is None:
                raise ValueError("radec target requires ra_deg and dec_deg")
            if not 0 <= self.ra_deg < 360 or not -90 <= self.dec_deg <= 90:
                raise ValueError("radec target coordinates are outside valid ranges")
        elif self.spice_target is None or self.spice_target == "":
            raise ValueError("spice target requires target")
        for name, value in (
            ("signal_electrons", self.signal_electrons),
            ("signal_electrons_per_s", self.signal_electrons_per_s),
            ("radius_km", self.radius_km),
        ):
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"target {name} must be non-negative and finite")
        for name, value in (
            ("ra_deg", self.ra_deg),
            ("dec_deg", self.dec_deg),
            ("source_magnitude", self.source_magnitude),
            ("converted_magnitude", self.converted_magnitude),
        ):
            if value is not None and not math.isfinite(value):
                raise ValueError(f"target {name} must be finite")
        for name, value in (
            ("velocity_x_px_s", self.velocity_x_px_s),
            ("velocity_y_px_s", self.velocity_y_px_s),
            ("acceleration_x_px_s2", self.acceleration_x_px_s2),
            ("acceleration_y_px_s2", self.acceleration_y_px_s2),
            ("ra_rate_deg_s", self.ra_rate_deg_s),
            ("dec_rate_deg_s", self.dec_rate_deg_s),
        ):
            if not math.isfinite(value):
                raise ValueError(f"target {name} must be finite")
        if self.on_error not in {
            "skip_target",
            "mark_invalid",
            "fail_frame",
            "fail_run",
        }:
            raise ValueError(f"unsupported target on_error policy: {self.on_error!r}")
        if not math.isfinite(self.albedo) or not 0 <= self.albedo <= 1:
            raise ValueError("target albedo must be in [0, 1]")


@dataclass(frozen=True)
class SimulationConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    optics: OpticsConfig = field(default_factory=OpticsConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    psf: PSFConfig = field(default_factory=PSFConfig)
    exposure: ExposureConfig = field(default_factory=ExposureConfig)
    timeline: TimelineConfig = field(default_factory=TimelineConfig)
    observability: ObservabilityConfig = field(default_factory=ObservabilityConfig)
    targets: tuple[TargetConfig, ...] = ()
    seed: int | None = None
    mission: str = "custom"
    instrument: str = "custom"
    capabilities: TaskCapabilities = field(default_factory=TaskCapabilities)
    spice: SpiceConfig = field(default_factory=SpiceConfig)
    deterministic: bool = False

    def __post_init__(self) -> None:
        names: set[str] = set()
        for target in self.targets:
            if target.name in names:
                raise ValueError(f"duplicate target name: {target.name!r}")
            names.add(target.name)
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int)
        ):
            raise TypeError("simulation seed must be an integer or null")
