"""Streamlit scientific workbench for the standalone DART image simulator."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import math
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yaml

PACKAGE_ROOT = Path(__file__).resolve().parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from dart_sim import prepare_config
from dart_sim.data_fetch import fetch_dart_spice
from dart_sim.experiments import (
    GLOBAL_SWEEP_PATHS,
    TARGET_SWEEP_PATHS,
    run_experiment,
)
from dart_sim.gui_state import cli_command
from dart_sim.raw_batch import process_one as batch_process_one, process_raw_folder
from dart_sim.io import write_run
from dart_sim.services import (
    simulate as simulate_service,
    write_products,
)
from dart_sim.spice_backend import parse_meta_kernel_paths

# Parameter paths the backend sweep subsystem accepts (global + per-target).
SWEEP_PATHS = sorted(GLOBAL_SWEEP_PATHS) + sorted(TARGET_SWEEP_PATHS)


# Initial parameter values are seeded once from the DART full-frame configuration
# (camera / optics / detector / PSF). There is NO preset-scene selector: the user
# chooses one of two scene types and edits camera and optical parameters directly.
DEFAULT_SEED_CONFIG = PACKAGE_ROOT / "configs" / "long_exposure_90ms.yaml"

# The only two scenes (this single control replaces the old scene-type + task-
# capability pair). Each maps to a backend input mode; "mission" (SPICE) also
# unlocks the real-RAW tools. Image-plane is first = default (no kernels needed).
SCENE_TYPES = {
    "像平面运动渲染（默认单位姿态）": "direct",
    "任务星历文件仿真（SPICE）": "spice",
}

# Two exposure modes only. Both advance frames over the [start, end] epoch range,
# so continuous generation actually moves SPICE-projected targets across frames.
#   固定曝光: one exposure time, N frames between start and end epoch.
#   曝光序列: a per-frame list of exposure times (frame count = list length).
EXPOSURE_LABELS = {"固定曝光": "scalar", "曝光序列": "sequence"}

# Image-plane scene is epoch-free: it uses a relative cadence only, so its
# absolute timeline epoch is an arbitrary fixed placeholder. Both the timeline
# start and the target motion reference must use this SAME value or frame-0
# elapsed time is nonzero and the target starts off-screen.
_IMAGE_PLANE_PLACEHOLDER_EPOCH = "2022-09-26T00:00:00Z"


def _epoch_to_seconds(value: str) -> float | None:
    """Parse a UTC epoch string to POSIX seconds; ``None`` if unparseable."""

    text = str(value).strip()
    if not text:
        return None
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        from datetime import datetime, timezone

        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _scene_start_epoch() -> str:
    """Timeline start epoch for the active scene.

    Mission (SPICE) scene → the real period START epoch (drives ephemeris);
    image-plane scene → a fixed placeholder (the scene is epoch-free).
    """

    is_mission = SCENE_TYPES.get(st.session_state.get("scene_type")) == "spice"
    if is_mission:
        return str(st.session_state.get("start_epoch_utc", "2022-09-26T22:10:17Z"))
    return _IMAGE_PLANE_PLACEHOLDER_EPOCH


# Background-star source. A simulation should show stars out of the box, so the
# default is an OFFLINE bundled demo starfield (csv_pixel) that always renders
# without a network — Gaia stays available for real on-sky fields.
# A brighter (mag ~3.5-9.5) field than the calibration catalog so a fresh run
# at the calibrated DART noise (read_noise 210 e-) renders many stars while the
# faintest are SNR-gated out (auditable behaviour, not a glitch).
BUILTIN_STARFIELD = PACKAGE_ROOT / "configs" / "catalogs" / "gui_demo_starfield.csv"
STAR_SOURCES = {
    "内置星场（离线演示）": "builtin",
    "Gaia 在线查询（真实视场）": "gaia",
    "无背景星": "none",
}


def _quaternion_to_matrix(w: float, x: float, y: float, z: float) -> list[list[float]]:
    """Unit quaternion (w, x, y, z) -> camera-to-inertial 3x3 rotation matrix.

    Identity quaternion (1, 0, 0, 0) yields the identity matrix (camera frame
    aligned with J2000), which is the default attitude for the image-plane scene.
    """
    norm = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def _load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _native_pick(mode: str) -> str | None:
    """Open a native OS file/folder dialog (server-side) and return the path.

    Works when the Streamlit server runs on the user's local machine with a
    display (the intended local-research use). Callers catch exceptions so a
    headless server degrades gracefully instead of crashing.
    """
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        if mode == "dir":
            picked = filedialog.askdirectory()
        else:
            picked = filedialog.askopenfilename()
    finally:
        root.destroy()
    return picked or None


def _target_defaults() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                # Generic placed point (NOT the DART-specific "DID"); the DART
                # Didymos target is the SPICE example. A small default velocity
                # makes multi-frame runs visibly move out of the box.
                "name": "TARGET",
                "kind": "target",
                "model": "fixed_pixel",
                "x": 512.0,
                "y": 512.0,
                "signal_electrons": 50000.0,
                "signal_electrons_per_s": None,
                "apparent_magnitude": None,
                "velocity_x_px_s": 3.0,
                "velocity_y_px_s": 0.0,
                "acceleration_x_px_s2": 0.0,
                "acceleration_y_px_s2": 0.0,
                "radius_km": None,
                "distance_km": None,
                "range_rate_km_s": 0.0,
                "spice_target": "",
                "direction": "",
                "trajectory": "",
                "psf_model": "gaussian_integrated",
            }
        ]
    )


def _targets_from_table(table: pd.DataFrame) -> list[dict]:
    def cell_text(value) -> str:
        if value is None or (not isinstance(value, (list, tuple)) and pd.isna(value)):
            return ""
        return str(value).strip()

    targets = []
    for record in table.to_dict("records"):
        if not cell_text(record.get("name", "")):
            continue
        target = {
            "name": cell_text(record["name"]),
            "kind": cell_text(record.get("kind")) or "target",
            "model": cell_text(record.get("model")) or "fixed_pixel",
        }
        for key in (
            "x",
            "y",
            "signal_electrons",
            "signal_electrons_per_s",
            "apparent_magnitude",
            "velocity_x_px_s",
            "velocity_y_px_s",
            "acceleration_x_px_s2",
            "acceleration_y_px_s2",
            "radius_km",
            "distance_km",
            "range_rate_km_s",
        ):
            value = record.get(key)
            if value is not None and not pd.isna(value):
                target[key] = float(value)
        # Cross-frame motion is measured from a fixed epoch; without it the
        # elapsed time resets every frame and the target never drifts. Anchor it
        # to the timeline's first-frame epoch so velocity/acceleration produce a
        # visible track across frames when attitude is held fixed.
        if any(
            abs(target.get(motion_key, 0.0)) > 0.0
            for motion_key in (
                "velocity_x_px_s",
                "velocity_y_px_s",
                "acceleration_x_px_s2",
                "acceleration_y_px_s2",
            )
        ):
            target.setdefault("reference_epoch_utc", _scene_start_epoch())
        spice_target = cell_text(record.get("spice_target"))
        if spice_target:
            target["target"] = spice_target
        direction = cell_text(record.get("direction"))
        if direction:
            parsed = yaml.safe_load(direction)
            target["direction"] = parsed
        trajectory = cell_text(record.get("trajectory"))
        if trajectory:
            parsed = yaml.safe_load(trajectory)
            target["trajectory"] = parsed
        model = cell_text(record.get("psf_model"))
        if model:
            target["psf"] = {"model": model, "sigma_px": 1.15}
        targets.append(target)
    return targets


def _config_mapping() -> dict:
    mode = EXPOSURE_LABELS[st.session_state.exposure_mode]
    # exposure_single / frame_count are widget-bound and only rendered in scalar
    # mode; Streamlit drops them in sequence mode, so read them defensively.
    exposure_single = float(st.session_state.get("exposure_single", 5.0))
    if mode == "scalar":
        exposure = {"exposure_ms": exposure_single}
        frame_count = int(st.session_state.get("frame_count", 1))
    else:
        values = [
            float(part.strip())
            for part in str(st.session_state.exposure_values).split(",")
            if part.strip()
        ]
        exposure = {"exposure": {"sequence_ms": values}}
        frame_count = len(values)
    # Stars come strictly from a star catalog (no random generation).
    catalog = {"mode": st.session_state.catalog_mode}
    if st.session_state.catalog_mode == "csv_pixel":
        catalog["path"] = st.session_state.catalog_path
    # Mission (SPICE) scene unlocks ephemeris/attitude + real-RAW capabilities;
    # the image-plane scene is a generic custom simulation.
    is_mission = SCENE_TYPES.get(st.session_state.scene_type) == "spice"
    # Time axis is scene-specific (timeline start = motion-reference anchor):
    #  - image-plane scene: RELATIVE time only -> a per-frame cadence (s); the
    #    absolute epoch is an unused placeholder (no SPICE in this scene).
    #  - mission (SPICE) scene: an absolute [start, end] epoch PERIOD; the
    #    per-frame cadence is derived so the N frames span the period evenly
    #    (frame k samples the real ephemeris at start + k*cadence).
    start_epoch = _scene_start_epoch()
    if is_mission:
        end_epoch = str(st.session_state.get("end_epoch_utc", "")).strip()
        cadence_s = 1.0
        if frame_count > 1:
            t0 = _epoch_to_seconds(start_epoch)
            t1 = _epoch_to_seconds(end_epoch)
            if t0 is not None and t1 is not None and t1 > t0:
                cadence_s = (t1 - t0) / (frame_count - 1)
    else:
        # image-plane: frame k is at k*cadence_s (cadence must stay positive).
        cadence_s = max(float(st.session_state.get("cadence_s", 1.0)), 1e-6)
    return {
        "mission": "dart" if is_mission else "custom",
        "instrument": "draco",
        "capabilities": {
            "simulation": True,
            "spice": is_mission,
            "real_raw": is_mission,
        },
        "input_mode": st.session_state.input_mode,
        "dimensions": [int(st.session_state.height), int(st.session_state.width)],
        "seed": int(st.session_state.seed),
        "deterministic": bool(st.session_state.get("deterministic", False)),
        **exposure,
        "timeline": {
            "start_epoch_utc": start_epoch,
            "cadence_s": cadence_s,
            "frame_count": frame_count,
            "integration_samples": int(st.session_state.integration_samples),
            "allow_overlap": True,
        },
        "camera": {"pixel_pitch_um": float(st.session_state.pixel_pitch_um)},
        "optics": {
            "focal_length_m": float(st.session_state.focal_length_m),
            "aperture_m": float(st.session_state.aperture_m),
            "throughput": float(st.session_state.throughput),
            "quantum_efficiency": float(st.session_state.quantum_efficiency),
            "zero_mag_photon_flux_m2_s": float(
                st.session_state.get("zero_mag_photon_flux_m2_s", 8.8e9)
            ),
        },
        "detector": {
            "gain_e_per_dn": float(st.session_state.gain),
            "read_noise_e": float(st.session_state.read_noise),
            "dark_current_e_per_s": float(st.session_state.dark_current),
            "saturation_dn": float(st.session_state.saturation),
            "bias_dn": float(st.session_state.bias),
            "row_fpn_dn": float(st.session_state.row_fpn),
            "row_half_offset_dn": float(st.session_state.row_half_offset),
            "column_fpn_dn": float(st.session_state.column_fpn),
            "prnu_fraction": float(st.session_state.prnu),
            "hot_pixel_fraction": float(st.session_state.hot_fraction),
            "quantize": bool(st.session_state.quantize),
        },
        "observability": {
            "detection_product": st.session_state.detection_product,
            "detection_threshold_snr": float(
                st.session_state.detection_threshold_snr
            ),
            "sky_e_per_px_s": float(st.session_state.get("sky_e_per_px_s", 0.0)),
            "aperture_pixels": float(st.session_state.get("aperture_pixels", 25.0)),
            "detection_mode": st.session_state.get("detection_mode", "deterministic"),
            "encircled_energy": 1.0,
        },
        "psf": {
            "model": st.session_state.psf_model,
            "sigma_px": float(st.session_state.sigma_px),
            "sigma_x_px": float(st.session_state.sigma_x_px),
            "sigma_y_px": float(st.session_state.sigma_y_px),
            "alpha_px": float(st.session_state.alpha_px),
            "beta": float(st.session_state.beta),
            "angle_deg": float(st.session_state.angle_deg),
            "motion_dx_px": float(st.session_state.motion_dx),
            "motion_dy_px": float(st.session_state.motion_dy),
        },
        "targets": _targets_from_table(st.session_state.targets_table),
        "catalog": catalog,
        # template / attitude / SPICE widgets are mode-specific (only rendered in
        # one scene), so Streamlit may drop their keys in the other mode -- read
        # them defensively with sensible defaults to stay crash-safe on toggle.
        "template": {"path": st.session_state.get("template_path", "")},
        "geometry": {
            "camera_to_inertial": _quaternion_to_matrix(
                float(st.session_state.get("quat_w", 1.0)),
                float(st.session_state.get("quat_x", 0.0)),
                float(st.session_state.get("quat_y", 0.0)),
                float(st.session_state.get("quat_z", 0.0)),
            )
        },
        "spice": {
            "meta_kernel": st.session_state.get("meta_kernel", ""),
            "observer": st.session_state.get("observer", "-135"),
            "camera_frame": st.session_state.get("camera_frame", "DART_DRACO"),
            "inertial_frame": st.session_state.get("inertial_frame", "J2000"),
            "aberration": st.session_state.get("aberration", "LT+S"),
            "phase_law": st.session_state.get("phase_law", "lambert"),
            # Mission scene drives SPICE off the period START epoch.
            "epoch_utc": start_epoch,
        },
    }


def _apply_preset(path: Path) -> None:
    data = _load_yaml(path)
    height, width = data.get("dimensions", [256, 256])
    st.session_state.height = height
    st.session_state.width = width
    st.session_state.seed = data.get("seed", 20260610)
    st.session_state.pixel_pitch_um = data.get("camera", {}).get(
        "pixel_pitch_um", 13.0
    )
    raw_exposure = data.get("exposure_ms", 5)
    if "exposure" in data:
        raw = data["exposure"]
        # Both legacy sweep and sequence collapse to the single "曝光序列" mode.
        st.session_state.exposure_mode = "曝光序列"
        raw_exposure = raw.get(
            "sequence_ms", raw.get("sweep_ms", raw.get("seconds", [5]))
        )
    else:
        st.session_state.exposure_mode = "固定曝光"
    st.session_state.exposure_values = (
        ",".join(str(value) for value in raw_exposure)
        if isinstance(raw_exposure, list)
        else str(raw_exposure)
    )
    st.session_state.exposure_single = (
        float(raw_exposure[0]) if isinstance(raw_exposure, list) else float(raw_exposure)
    )
    timeline = data.get("timeline", {})
    st.session_state.start_epoch_utc = timeline.get(
        "start_epoch_utc",
        data.get("spice", {}).get("epoch_utc", "2022-09-26T22:00:00Z"),
    )
    # Mission scene uses a [start, end] epoch PERIOD; default a short span.
    st.session_state.end_epoch_utc = timeline.get(
        "end_epoch_utc", data.get("spice", {}).get("end_epoch_utc", "2022-09-26T22:01:00Z")
    )
    st.session_state.frame_count = timeline.get(
        "frame_count",
        len(raw_exposure) if isinstance(raw_exposure, list) else 1,
    )
    st.session_state.cadence_s = float(timeline.get("cadence_s", 1.0))
    st.session_state.integration_samples = timeline.get(
        "integration_samples",
        1,
    )
    for key, default in {
        "focal_length_m": 2.6283343,
        "aperture_m": 0.20828,
        "throughput": 0.5,
        "quantum_efficiency": 0.5,
    }.items():
        st.session_state[key] = data.get("optics", {}).get(key, default)
    detector = data.get("detector", {})
    for state_key, config_key, default in [
        ("gain", "gain_e_per_dn", 15.0),
        ("read_noise", "read_noise_e", 5.0),
        ("dark_current", "dark_current_e_per_s", 0.02),
        ("saturation", "saturation_dn", 4095.0),
        ("bias", "bias_dn", 0.0),
        ("row_fpn", "row_fpn_dn", 0.0),
        ("row_half_offset", "row_half_offset_dn", 0.0),
        ("column_fpn", "column_fpn_dn", 0.0),
        ("prnu", "prnu_fraction", 0.0),
        ("hot_fraction", "hot_pixel_fraction", 0.0),
        ("quantize", "quantize", False),
    ]:
        st.session_state[state_key] = detector.get(config_key, default)
    psf = data.get("psf", {})
    defaults = {
        "psf_model": "gaussian_integrated",
        "sigma_px": 1.15,
        "sigma_x_px": 1.5,
        "sigma_y_px": 0.8,
        "alpha_px": 1.2,
        "beta": 3.5,
        "angle_deg": 0.0,
        "motion_dx": 0.0,
        "motion_dy": 0.0,
    }
    aliases = {
        "psf_model": "model",
        "motion_dx": "motion_dx_px",
        "motion_dy": "motion_dy_px",
    }
    for key, default in defaults.items():
        st.session_state[key] = psf.get(aliases.get(key, key), default)
    rows = []
    for target in data.get("targets", []):
        rows.append(
            {
                "name": target.get("name", "target"),
                "kind": target.get("kind", "target"),
                "model": target.get("model", "fixed_pixel"),
                "x": target.get("x"),
                "y": target.get("y"),
                "signal_electrons": target.get("signal_electrons"),
                "signal_electrons_per_s": target.get("signal_electrons_per_s"),
                "apparent_magnitude": target.get("apparent_magnitude"),
                "velocity_x_px_s": target.get("velocity_x_px_s", 0.0),
                "velocity_y_px_s": target.get("velocity_y_px_s", 0.0),
                "acceleration_x_px_s2": target.get("acceleration_x_px_s2", 0.0),
                "acceleration_y_px_s2": target.get("acceleration_y_px_s2", 0.0),
                "radius_km": target.get("radius_km"),
                "distance_km": target.get("distance_km"),
                "range_rate_km_s": target.get("range_rate_km_s", 0.0),
                "spice_target": target.get("target", ""),
                "direction": (
                    yaml.safe_dump(target.get("direction"), default_flow_style=True).strip()
                    if target.get("direction") is not None
                    else ""
                ),
                "trajectory": (
                    yaml.safe_dump(target.get("trajectory"), default_flow_style=True).strip()
                    if target.get("trajectory") is not None
                    else ""
                ),
                "psf_model": target.get("psf", {}).get(
                    "model", psf.get("model", "gaussian_integrated")
                ),
            }
        )
    st.session_state.targets_table = (
        pd.DataFrame(rows) if rows else _target_defaults()
    )
    spice = data.get("spice", {})
    # Default to the curated local meta-kernel that references only on-disk
    # kernels (LSK/PCK/FK/IK/SCLK + day-269 SPK + reconstructed & spc CKs). The
    # full official dart_v04.tm lists many kernels not shipped locally.
    st.session_state.meta_kernel = spice.get(
        "meta_kernel",
        str(PACKAGE_ROOT.parent / "output" / "spice_kernels" / "dart_local.tm"),
    )
    st.session_state.observer = str(spice.get("observer", "-135"))
    st.session_state.camera_frame = spice.get("camera_frame", "DART_DRACO")
    st.session_state.inertial_frame = spice.get("inertial_frame", "J2000")
    st.session_state.aberration = spice.get("aberration", "LT+S")
    st.session_state.template_path = ""
    catalog = data.get("catalog", {})
    # Random star generation is unsupported; legacy random_pixel maps to none.
    mode = catalog.get("mode", "none")
    st.session_state.catalog_mode = "csv_pixel" if mode == "csv_pixel" else "none"
    # Resolve the catalog path against the preset file's directory (so it works
    # regardless of the GUI base_dir) and store it as an absolute path.
    cat_path = catalog.get("path", "")
    if cat_path and not Path(cat_path).is_absolute():
        cat_path = str((path.parent / cat_path).resolve())
    st.session_state.catalog_path = cat_path
    observability = data.get("observability", {})
    st.session_state.detection_product = observability.get(
        "detection_product",
        "detector_float",
    )
    st.session_state.detection_threshold_snr = observability.get(
        "detection_threshold_snr",
        5.0,
    )
    st.session_state.sky_e_per_px_s = observability.get("sky_e_per_px_s", 0.0)
    st.session_state.aperture_pixels = observability.get("aperture_pixels", 25.0)
    st.session_state.detection_mode = observability.get("detection_mode", "deterministic")
    optics_data = data.get("optics", {})
    st.session_state.zero_mag_photon_flux_m2_s = optics_data.get(
        "zero_mag_photon_flux_m2_s", 8.8e9
    )
    spice_data = data.get("spice", {})
    st.session_state.phase_law = spice_data.get("phase_law", "lambert")
    st.session_state.deterministic = bool(data.get("deterministic", False))
    # Bump the data-editor version so the multi-target table re-initialises from
    # the freshly loaded preset instead of retaining stale widget edit state.
    st.session_state.editor_version = (
        st.session_state.get("editor_version", 0) + 1
    )


APP_NAME_ZH = "天基图像仿真"
APP_NAME_EN = "Space-Based Image Simulation"
APP_TITLE = f"{APP_NAME_ZH}工作台 · {APP_NAME_EN}"

st.set_page_config(page_title=f"{APP_NAME_ZH} {APP_NAME_EN}", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background: #f3f5f4; color: #182126; }
    [data-testid="stSidebar"] { background: #172126; }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] h3 { color: #eef3f2 !important; }
    [data-testid="stSidebar"] input,
    [data-testid="stSidebar"] [data-baseweb="select"] *,
    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] * {
        color: #182126 !important;
    }
    [data-testid="stSidebar"] [data-testid="stBaseButton-primary"] * {
        color: #ffffff !important;
    }
    .block-container { padding-top: 1rem; max-width: 1500px; }
    h1, h2, h3 { letter-spacing: 0; color: #182126; }
    div[data-testid="stMetric"] { border-left: 3px solid #c54f36; padding-left: .7rem; }
    .stButton button { border-radius: 4px; font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Seed all parameters once from the DART full-frame configuration (real DRACO
# 1024x1024 camera/optics/detector), then start with NO star catalog: stars come
# only from a Gaia query.
if "targets_table" not in st.session_state:
    _apply_preset(DEFAULT_SEED_CONFIG)  # camera/optics/detector/PSF defaults
    # Start with a generic placed target (not the DART-specific "DID"), so the
    # 仅仿真 profile never shows a mission-specific marker.
    st.session_state.targets_table = _target_defaults()
    st.session_state.catalog_mode = "none"
    st.session_state.catalog_path = ""
if "scene_type" not in st.session_state:
    st.session_state.scene_type = list(SCENE_TYPES)[0]  # image-plane by default
# Camera attitude quaternion (w, x, y, z); identity = camera frame aligned to J2000.
st.session_state.setdefault("quat_w", 1.0)
st.session_state.setdefault("quat_x", 0.0)
st.session_state.setdefault("quat_y", 0.0)
st.session_state.setdefault("quat_z", 0.0)
# Background-star source: default to the offline bundled starfield so a fresh
# run shows stars out of the box (Gaia stays available for real on-sky fields).
st.session_state.setdefault("star_source", list(STAR_SOURCES)[0])
# Backend parameter-sweep (experiment) defaults: one starter axis over exposure.
if "sweep_axes_table" not in st.session_state:
    st.session_state.sweep_axes_table = pd.DataFrame(
        [{"name": "exposure", "path": "exposure_ms", "target": "", "values": "5,20,90"}]
    )
st.session_state.setdefault(
    "exp_output_dir", "output/dart_image_simulator_gui/experiment"
)
st.session_state.setdefault("exp_error_policy", "continue")
# Scene-scoped / mode-scoped widgets are dropped by Streamlit when not rendered
# (exposure_single in sequence mode; cadence_s only in the image-plane scene;
# start/end epoch only in the mission scene). Mirror each to a shadow key so the
# user's value survives a scene/mode switch instead of resetting to a default.
for _wkey, _skey, _default in (
    ("exposure_single", "_keep_exposure_single", 5.0),
    ("frame_count", "_keep_frame_count", 1),
    ("cadence_s", "_keep_cadence_s", 1.0),
    ("start_epoch_utc", "_keep_start_epoch_utc", "2022-09-26T22:10:17Z"),
    ("end_epoch_utc", "_keep_end_epoch_utc", "2022-09-26T22:11:17Z"),
):
    if _wkey in st.session_state:
        st.session_state[_skey] = st.session_state[_wkey]
    else:
        st.session_state[_wkey] = st.session_state.get(_skey, _default)
# Apply a meta-kernel path staged by the first-time download before its widget.
if "_pending_meta_kernel" in st.session_state:
    st.session_state.meta_kernel = st.session_state.pop("_pending_meta_kernel")
# RAW input/output defaults and any paths staged by the native file picker,
# applied before their bound widgets render.
st.session_state.setdefault(
    "raw_input_path",
    str(
        Path(r"E:\Datasets\DART\data_dracoraw\approach\2022\240")
        / "dart_0399345229_14197_02_raw.png"
    ),
)
st.session_state.setdefault("raw_output_dir", "")  # empty -> input folder/processed
st.session_state.setdefault(
    "raw_folder_path",
    str(Path(r"E:\Datasets\DART\data_dracoraw\approach\2022\240")),
)
# Absolute default so saved runs land in a deterministic, findable place
# regardless of the working directory Streamlit was launched from.
st.session_state.setdefault(
    "sim_output_dir",
    str(PACKAGE_ROOT / "output" / "dart_image_simulator_gui" / "run"),
)
for _pending_key, _widget_key in (
    ("_pending_raw_input_path", "raw_input_path"),
    ("_pending_raw_output_dir", "raw_output_dir"),
    ("_pending_raw_folder_path", "raw_folder_path"),
    ("_pending_sim_output_dir", "sim_output_dir"),
    ("_pending_catalog_mode", "catalog_mode"),
    ("_pending_catalog_path", "catalog_path"),
):
    if _pending_key in st.session_state:
        st.session_state[_widget_key] = st.session_state.pop(_pending_key)

with st.sidebar:
    st.subheader("运行控制")
    st.radio(
        "场景",
        list(SCENE_TYPES),
        key="scene_type",
        help=(
            "只有两种场景，选好后只显示该场景相关项：\n"
            "• 像平面运动渲染：默认单位姿态，在像面给定目标位置与运动（速度/加速度），单/多帧渲染保存；\n"
            "• 任务星历文件仿真：由任务星历与相机姿态(CK)文件投影目标（SPICE）。"
        ),
    )
    # One control drives everything: backend input mode + whether mission tools
    # (SPICE inputs, real-RAW) are shown. No separate "task capability" widget.
    _mode = SCENE_TYPES[st.session_state.scene_type]  # "spice" | "direct"
    _is_mission = _mode == "spice"
    st.session_state.input_mode = _mode
    st.number_input("曝光时间 / ms", min_value=0.0001, format="%.4f", key="exposure_single")
    st.number_input("帧数", min_value=1, step=1, key="frame_count")
    # Time control is scene-specific: image-plane uses a relative 帧间隔 (cadence);
    # mission uses an absolute [start, end] epoch period. Both rendered below.
    st.text_input("输出目录", key="sim_output_dir")
    if st.button("浏览输出目录…", use_container_width=True, key="pick_sim_output"):
        try:
            picked = _native_pick("dir")
            if picked:
                st.session_state["_pending_sim_output_dir"] = picked
                st.rerun()
        except Exception as exc:
            st.warning(f"无法打开目录选择窗口（可能为无界面环境）：{exc}")
    output_dir = st.session_state.sim_output_dir
    validate_clicked = st.button("校验配置", use_container_width=True)
    run_clicked = st.button("运行仿真", type="primary", use_container_width=True)
    st.checkbox("运行后自动保存", value=False, key="auto_save")
    save_clicked = st.button("保存结果", use_container_width=True)
    st.caption("运行仿真仅生成结果到内存；点击“保存结果”写入磁盘（独立目录，不覆盖）。")

st.title(APP_TITLE)
st.caption("天基光学图像仿真 · 选择场景、设好目标，点“运行仿真”即可（星表自动确定）")

st.markdown(
    "#### 目标（"
    + ("由星历 + 姿态投影到像面" if _is_mission else "在像平面直接给定位置与运动")
    + "）"
)
if _mode == "spice":
    st.caption(
        "目标位置由探测器/目标星历与相机姿态文件投影得到；位置来源请选 spice / inertial_direction，"
        "并在下方提供 SPICE 内核与相机姿态。"
    )
else:
    st.caption(
        "直接给定像素坐标 (x, y)，用速度/加速度给出运动方向（位置来源选 fixed_pixel / pixel_trajectory）；"
        "多帧时目标按 x(t)=x0+v·t+½a·t² 在像面移动。"
    )
st.session_state.targets_table = st.data_editor(
    st.session_state.targets_table,
    num_rows="dynamic",
    use_container_width=True,
    column_config={
        "kind": st.column_config.SelectboxColumn("类型", options=["target", "star"]),
        "model": st.column_config.SelectboxColumn(
            "位置来源",
            options=["fixed_pixel", "pixel_trajectory", "inertial_direction", "spice"],
        ),
        "velocity_x_px_s": st.column_config.NumberColumn(
            "vx / px·s⁻¹", help="姿态固定时目标沿 x 的像面速度"
        ),
        "velocity_y_px_s": st.column_config.NumberColumn(
            "vy / px·s⁻¹", help="姿态固定时目标沿 y 的像面速度"
        ),
        "acceleration_x_px_s2": st.column_config.NumberColumn("ax / px·s⁻²"),
        "acceleration_y_px_s2": st.column_config.NumberColumn("ay / px·s⁻²"),
        "radius_km": st.column_config.NumberColumn(
            "半径 / km", help="目标物理半径；与距离一起决定角直径"
        ),
        "distance_km": st.column_config.NumberColumn(
            "距离 / km", help="观测距离；角直径超过约 1 像素时渲染为分辨圆面而非点"
        ),
        "range_rate_km_s": st.column_config.NumberColumn(
            "距离变化率 / km·s⁻¹", help="负值=接近：多帧时目标随距离缩小而变大变亮"
        ),
        "psf_model": st.column_config.SelectboxColumn(
            "PSF",
            options=[
                "gaussian_integrated",
                "gaussian_elliptical",
                "moffat",
                "airy",
                "motion",
            ],
        ),
    },
    key=f"targets_editor_{st.session_state.get('editor_version', 0)}",
)
st.caption(
    "填入“半径/km”与“距离/km”后，程序按角直径自动判定：超过约 1 像素时渲染为分辨圆面"
    "（接近撞击会填满画面），远距离仍为点目标。设“距离变化率/km·s⁻¹”（负值=接近）可让多帧"
    "序列重现接近过程：目标随距离缩小而变大、并按平方反比变亮。像面横向漂移用 vx/vy；"
    "若相机始终跟踪目标则横向几乎不动，主要变化是变大。SPICE 模式下距离/姿态由星历自动给出。"
)

if _is_mission:
    # Scene ①: attitude + position come from mission ephemeris/CK files.
    with st.expander("SPICE 星历与姿态文件", expanded=True):

        def _load_dart_spice_example() -> None:
            # on_click runs before widgets re-instantiate, so setting these
            # widget-bound keys here is legal. Fills a ready-to-render DART scene.
            st.session_state.targets_table = pd.DataFrame([{
                "name": "DIDYMOS", "kind": "target", "model": "spice",
                "x": None, "y": None, "signal_electrons": None,
                "signal_electrons_per_s": None, "apparent_magnitude": None,
                "velocity_x_px_s": 0.0, "velocity_y_px_s": 0.0,
                "acceleration_x_px_s2": 0.0, "acceleration_y_px_s2": 0.0,
                "radius_km": 0.39, "distance_km": None, "range_rate_km_s": 0.0,
                "spice_target": "DIDYMOS", "direction": "", "trajectory": "",
                "psf_model": "gaussian_integrated",
            }])
            st.session_state.editor_version = st.session_state.get("editor_version", 0) + 1
            st.session_state.start_epoch_utc = "2022-09-26T22:10:17Z"
            st.session_state.end_epoch_utc = "2022-09-26T22:11:17Z"
            st.session_state.meta_kernel = str(
                PACKAGE_ROOT.parent / "output" / "spice_kernels" / "dart_local.tm"
            )
            st.session_state["last_spice_example_msg"] = (
                "已载入 DART 示例：Didymos @ 2022-09-26T22:10:17Z（撞击前约 1 小时，"
                "本地内核覆盖窗口内）。点“运行仿真”即可看到星历+姿态投影渲染。"
            )

        st.button(
            "载入 DART 示例目标（撞击前 Didymos）",
            key="load_spice_example",
            on_click=_load_dart_spice_example,
        )
        _spice_example_msg = st.session_state.get("last_spice_example_msg")
        if _spice_example_msg:
            st.info(_spice_example_msg)

        st.text_input("SPICE meta-kernel", key="meta_kernel")
        s1, s2, s3 = st.columns(3)
        s1.text_input("观测器", key="observer")
        s2.text_input("相机坐标系", key="camera_frame")
        s3.text_input("惯性坐标系", key="inertial_frame")
        s1.text_input("光行差修正", key="aberration")
        s2.selectbox("相位定律", ["lambert", "linear_mag", "hg"], key="phase_law")
        st.caption("时间段：多帧在 [起始, 结束] 历元间均匀采样真实星历（单帧时取起始历元）。")
        e1, e2 = st.columns(2)
        e1.text_input("起始历元 UTC", key="start_epoch_utc")
        e2.text_input("结束历元 UTC", key="end_epoch_utc")
        kc1, kc2 = st.columns(2)
        if kc1.button("检查 SPICE 内核", use_container_width=True):
            try:
                report = parse_meta_kernel_paths(st.session_state.meta_kernel)
                if report.missing:
                    st.error(f"缺少 {len(report.missing)} 个内核文件")
                    st.code("\n".join(str(path) for path in report.missing))
                else:
                    st.success(f"内核完整：{len(report.resolved)} 个文件")
            except Exception as exc:
                st.error(str(exc))
        if kc2.button("首次下载 DART 内核（缺失时）", use_container_width=True):
            dest = Path(st.session_state.meta_kernel).parent
            try:
                with st.spinner("正在从 NAIF 下载最小 DART 内核集（首次较慢）..."):
                    fetch_report, fetched_mk = fetch_dart_spice(str(dest))
                if fetched_mk is not None:
                    st.session_state["_pending_meta_kernel"] = str(fetched_mk)
                st.session_state["last_fetch_msg"] = (
                    "ok" if fetch_report.ok else "warn",
                    f"{fetch_report.summary()}；本地 meta-kernel：{fetched_mk}",
                    [f"{o.asset.rel_dest}: {o.error}" for o in fetch_report.failed],
                )
            except Exception as exc:
                st.session_state["last_fetch_msg"] = ("error", f"下载失败：{exc}", [])
            st.rerun()
        fetch_msg = st.session_state.get("last_fetch_msg")
        if fetch_msg:
            level, text, fails = fetch_msg
            {"ok": st.success, "warn": st.warning, "error": st.error}[level](text)
            if fails:
                st.code("\n".join(fails))
else:
    # Scene ②: image-plane motion uses RELATIVE time (no absolute epoch).
    st.number_input(
        "帧间隔 / s（多帧：每帧位移 = 速度 × 帧间隔）",
        min_value=0.0,
        format="%.3f",
        key="cadence_s",
        help="像平面运动只用相对时间步；第 k 帧相对时刻 = k × 帧间隔。无需绝对历元。",
    )
    # manual attitude, default identity quaternion (camera frame = J2000).
    with st.expander("相机姿态（默认单位四元数 1,0,0,0）", expanded=False):
        st.caption("像平面运动渲染默认单位姿态（相机系与 J2000 对齐）；如需可指定四元数。")
        q1, q2, q3, q4 = st.columns(4)
        q1.number_input("q_w", format="%.6f", key="quat_w")
        q2.number_input("q_x", format="%.6f", key="quat_x")
        q3.number_input("q_y", format="%.6f", key="quat_y")
        q4.number_input("q_z", format="%.6f", key="quat_z")

        def _reset_quaternion() -> None:
            st.session_state.quat_w = 1.0
            st.session_state.quat_x = 0.0
            st.session_state.quat_y = 0.0
            st.session_state.quat_z = 0.0

        q1.button("重置为单位姿态", key="quat_reset", on_click=_reset_quaternion)

with st.expander("模板 FITS（可选，继承真实帧的尺寸/曝光/窗口等元数据）"):
    st.text_input("模板 FITS", key="template_path")

st.divider()
st.caption("以下为全部参数与功能，默认即可；按需展开（折叠面板，不必逐个翻页）。")

with st.expander("相机与光学（默认 DART/DRACO）", expanded=False):
    st.caption(
        "成像系统：探测器像幅与光学共同决定角分辨率（板比例 = 像元/焦距）。"
        "DART/DRACO 整帧为 1024×1024，窗口读出可设更小像幅。"
    )
    st.subheader("探测器像幅")
    i1, i2, i3 = st.columns(3)
    i1.number_input("图像宽度", min_value=16, max_value=4096, step=16, key="width")
    i2.number_input("图像高度", min_value=16, max_value=4096, step=16, key="height")
    i3.number_input("像元尺寸 / um", min_value=0.1, format="%.4f", key="pixel_pitch_um")
    i1.number_input("随机种子", min_value=0, step=1, key="seed")

    st.subheader("光学系统")
    o1, o2 = st.columns(2)
    o1.number_input("焦距 / m", min_value=0.001, format="%.7f", key="focal_length_m")
    o2.number_input("口径 / m", min_value=0.001, format="%.5f", key="aperture_m")
    o1.number_input("通光效率", min_value=0.001, max_value=1.0, key="throughput")
    o2.number_input("量子效率", min_value=0.001, max_value=1.0, key="quantum_efficiency")
    st.number_input(
        "零等光子通量 / photons/m²/s（高级）",
        min_value=1.0,
        format="%.4e",
        key="zero_mag_photon_flux_m2_s",
    )

with st.expander("曝光模式与序列", expanded=False):
    st.selectbox(
        "曝光模式",
        list(EXPOSURE_LABELS),
        key="exposure_mode",
        help=(
            "固定曝光：用侧栏的“曝光时间/帧数”生成 N 帧；\n"
            "曝光序列：逐帧不同曝光时间（帧数 = 列表长度）。\n"
            "短曝光时背景星少、拖影几乎为零——是否成像由 SNR-星等-曝光关系判定。"
        ),
    )
    if EXPOSURE_LABELS[st.session_state.exposure_mode] == "scalar":
        st.caption("固定曝光：使用侧栏的“曝光时间 / ms”与“帧数”。")
    else:
        st.text_input("逐帧曝光 / ms（逗号分隔）", key="exposure_values")

    st.number_input(
        "曝光内积分采样数",
        min_value=1,
        step=1,
        key="integration_samples",
        help="≥2 时在单次曝光内采样，使运动目标产生与曝光时长成正比的拖影。",
    )
    st.caption(
        "时间轴随场景而定：像平面场景按相对“帧间隔”推进（第 k 帧 = k×帧间隔），"
        "任务(SPICE)场景在 [起始, 结束] 历元间均匀采样真实星历。多帧时像面目标每帧平移 速度×帧间隔。"
    )

with st.expander("PSF 点扩散", expanded=False):
    st.subheader("PSF 点扩散函数")
    p1, p2 = st.columns(2)
    p1.selectbox(
        "PSF 模型",
        ["gaussian_integrated", "gaussian_elliptical", "moffat", "airy", "motion"],
        key="psf_model",
    )
    p1.number_input("sigma / pixel", min_value=0.05, key="sigma_px")
    p1.number_input("sigma x / pixel", min_value=0.05, key="sigma_x_px")
    p1.number_input("sigma y / pixel", min_value=0.05, key="sigma_y_px")
    p2.number_input("Moffat alpha / pixel", min_value=0.05, key="alpha_px")
    p2.number_input("Moffat beta", min_value=1.01, key="beta")
    p2.number_input("旋转角 / deg", key="angle_deg")
    p2.number_input("单帧拖影 dx / pixel", key="motion_dx")
    p2.number_input("单帧拖影 dy / pixel", key="motion_dy")
    st.caption(
        "拖影 dx/dy 是单帧曝光内的 PSF 拖尾；目标跨帧的整体平移请在顶部“目标”面板设置速度。"
    )

with st.expander("探测器、噪声与检测", expanded=False):
    st.subheader("探测器与噪声")
    d1, d2, d3 = st.columns(3)
    d1.number_input("增益 / e-/DN", min_value=0.01, key="gain")
    d2.number_input("读出噪声 / e-", min_value=0.0, key="read_noise")
    d3.number_input("暗电流 / e-/pixel/s", min_value=0.0, key="dark_current")
    d1.number_input("偏置 / DN", key="bias")
    d2.number_input("行固定图样 / DN", min_value=0.0, key="row_fpn")
    d3.number_input("上下半帧偏置 / DN", min_value=0.0, key="row_half_offset")
    d1.number_input("列固定图样 / DN", min_value=0.0, key="column_fpn")
    d2.number_input("PRNU", min_value=0.0, max_value=1.0, format="%.5f", key="prnu")
    d3.number_input(
        "热像元比例", min_value=0.0, max_value=1.0, format="%.6f", key="hot_fraction"
    )
    d1.number_input("饱和 DN", min_value=1.0, key="saturation")
    d2.checkbox("ADC 量化", key="quantize")

    st.subheader("可观测性 / 检测判定")
    v1, v2 = st.columns(2)
    v1.selectbox(
        "检测产品",
        ["scene_float", "detector_float", "raw_dn"],
        key="detection_product",
    )
    v2.number_input(
        "检测阈值 / SNR",
        min_value=0.1,
        key="detection_threshold_snr",
    )
    st.caption("目标/星点 SNR 低于该阈值则记录但不渲染（视为无法成像）。")
    v1, v2, v3 = st.columns(3)
    _sky_val = v1.number_input(
        "天空背景率 / e-/pixel/s",
        min_value=0.0,
        format="%.4f",
        key="sky_e_per_px_s",
    )
    if float(st.session_state.get("sky_e_per_px_s", 0.0)) == 0.0:
        v1.caption("⚠️ 天空背景已关闭")
    v2.number_input("孔径像素数", min_value=1.0, key="aperture_pixels")
    v3.selectbox(
        "检测模式",
        ["deterministic", "probabilistic"],
        key="detection_mode",
    )
    st.checkbox(
        "确定性模式（无 Poisson / 读出噪声，输出期望值）",
        key="deterministic",
    )

with st.expander("背景星（运行时自动确定，默认内置星场）", expanded=False):
    st.selectbox(
        "背景星来源",
        list(STAR_SOURCES),
        key="star_source",
        help="内置星场：随包发布的离线演示星表，无需联网，默认即渲染；"
        "Gaia 在线：按下方视场参数在线查询真实星表并投影；无背景星：仅渲染目标。"
        "无论哪种，是否成像都由 SNR-星等-曝光关系判定。",
    )
    _star_src = STAR_SOURCES[st.session_state.star_source]
    if _star_src == "builtin":
        st.caption(
            f"使用内置离线演示星场（{BUILTIN_STARFIELD.name}，适配 1024×1024 视场）；"
            "暗星在短曝光下会被 SNR 阈值滤除——这正是浮点真值/亚像素 PSF 的可审计之处。"
        )
    elif _star_src == "gaia":
        import importlib.util as _ilu

        if _ilu.find_spec("astroquery") is None:
            st.warning(
                "当前运行 Streamlit 的 Python 未安装 astroquery，无法查询 Gaia。"
                "请在同一解释器 `pip install astroquery`（或 `.[gui]`），或用含该包的环境启动。"
            )
        g1, g2, g3 = st.columns(3)
        g1.number_input("中心 RA / deg", value=307.55, format="%.5f", key="gaia_ra")
        g2.number_input("中心 Dec / deg", value=-17.56, format="%.5f", key="gaia_dec")
        g3.number_input("锥半径 / deg", min_value=0.001, value=0.05, format="%.4f", key="gaia_radius")
        g4, g5, g6 = st.columns(3)
        g4.number_input("G 星等上限", value=16.0, key="gaia_maglim")
        g5.number_input("滚转 / deg", value=0.0, key="gaia_roll")
        g6.number_input("最大行数", min_value=1, value=3000, step=500, key="gaia_rows")
    else:
        st.caption("不含背景星：本次仿真仅渲染目标。")
    gaia_msg = st.session_state.get("last_gaia_msg")
    if gaia_msg and _star_src == "gaia":
        (st.success if gaia_msg[0] == "ok" else st.error)(gaia_msg[1])

with st.expander("参数扫描（实验）", expanded=False):
    st.caption(
        "以当前配置为基线，对所选参数做笛卡尔积扫描；后端逐例仿真并汇总（不在此显示逐帧图，"
        "结果写入 case_summary.csv / snr_diagnostics.csv 与逐例产物）。全局参数留空“目标名”；"
        "目标参数（星等/距离/速度等）需填对应目标名。"
    )
    st.session_state.sweep_axes_table = st.data_editor(
        st.session_state.sweep_axes_table,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "name": st.column_config.TextColumn("轴名称"),
            "path": st.column_config.SelectboxColumn("参数路径", options=SWEEP_PATHS),
            "target": st.column_config.TextColumn("目标名（仅目标参数）"),
            "values": st.column_config.TextColumn("取值（逗号分隔）"),
        },
        key=f"sweep_editor_{st.session_state.get('editor_version', 0)}",
    )
    ec1, ec2 = st.columns([2, 1])
    ec1.text_input("实验输出目录", key="exp_output_dir")
    ec2.selectbox("出错策略", ["continue", "fail_run"], key="exp_error_policy")

    def _build_sweep_axes() -> list[dict]:
        axes = []
        for record in st.session_state.sweep_axes_table.to_dict("records"):
            name = str(record.get("name") or "").strip()
            path = str(record.get("path") or "").strip()
            raw_values = str(record.get("values") or "").strip()
            if not name or not path or not raw_values:
                continue
            values = []
            for token in raw_values.split(","):
                token = token.strip()
                if not token:
                    continue
                try:
                    values.append(float(token))
                except ValueError:
                    values.append(token)
            axis = {"name": name, "path": path, "values": values}
            target = str(record.get("target") or "").strip()
            if target:
                axis["target"] = target
            axes.append(axis)
        return axes

    if st.button("运行参数扫描", type="primary", key="run_sweep_btn"):
        try:
            axes = _build_sweep_axes()
            if not axes:
                raise ValueError("请至少配置一条有效的扫描轴（轴名称/参数路径/取值）。")
            case_count = 1
            for axis in axes:
                case_count *= max(len(axis["values"]), 1)
            base_config = _config_mapping()
            spec = {
                "name": "gui_sweep",
                "base_config": base_config,
                "sweep_mode": "cartesian",
                "case_error_policy": st.session_state.exp_error_policy,
                "sweep": axes,
            }
            run_dir = (
                Path(st.session_state.exp_output_dir)
                / f"sweep_{datetime.now():%Y%m%d_%H%M%S}"
            ).resolve()
            with st.spinner(f"正在运行 {case_count} 个用例的参数扫描..."):
                exp_result = run_experiment(spec, str(run_dir), base_dir=PACKAGE_ROOT)
            summary = pd.read_csv(run_dir / "case_summary.csv")
            failed = sum(case.status == "failed" for case in exp_result.cases)
            st.session_state["last_exp_summary"] = summary
            st.session_state["last_exp_msg"] = (
                "ok",
                f"扫描完成：{len(exp_result.cases)} 例（失败 {failed}），输出目录 {run_dir}",
            )
        except Exception as exc:
            st.session_state["last_exp_summary"] = None
            st.session_state["last_exp_msg"] = ("error", f"参数扫描失败：{exc}")
        st.rerun()
    exp_msg = st.session_state.get("last_exp_msg")
    if exp_msg:
        (st.success if exp_msg[0] == "ok" else st.error)(exp_msg[1])
    exp_summary = st.session_state.get("last_exp_summary")
    if exp_summary is not None:
        st.dataframe(exp_summary, use_container_width=True)

if _is_mission:
    with st.expander("真实 RAW 处理（任务真实图像）", expanded=False):
        st.caption(
            "输入浏览 PNG 时优先读取同名 FITS。输出是恢复估计，不是真实无噪声真值。"
        )
        raw_input_path = st.text_input(
            "DART RAW FITS 或同名浏览 PNG", key="raw_input_path"
        )
        pick1, pick2 = st.columns(2)
        if pick1.button("浏览输入文件…", use_container_width=True, key="pick_raw_input"):
            try:
                picked = _native_pick("file")
                if picked:
                    st.session_state["_pending_raw_input_path"] = picked
                    st.rerun()
            except Exception as exc:
                st.warning(f"无法打开文件选择窗口（可能为无界面环境）：{exc}")
        if pick2.button("浏览输出目录…", use_container_width=True, key="pick_raw_output"):
            try:
                picked = _native_pick("dir")
                if picked:
                    st.session_state["_pending_raw_output_dir"] = picked
                    st.rerun()
            except Exception as exc:
                st.warning(f"无法打开目录选择窗口（可能为无界面环境）：{exc}")
        raw_output_dir = st.text_input(
            "输出目录（留空 = 输入所在文件夹的 processed 子目录）",
            key="raw_output_dir",
        )
        raw_overwrite = st.checkbox(
            "若同名结果子目录已存在则覆盖（可重复处理）",
            value=True,
            key="raw_overwrite",
        )
        st.caption(
            "结果按文件名保存到目标目录的独立子文件夹，依次累积，绝不覆盖原始图像。"
        )
        r1, r2, r3 = st.columns(3)
        raw_preset = r1.selectbox(
            "恢复强度",
            ["conservative", "standard", "strong"],
            index=1,
            key="raw_preset",
        )
        raw_gain = r2.number_input(
            "增益 / e-/DN", min_value=0.01, value=15.0, key="raw_gain"
        )
        raw_bit_depth = r3.selectbox(
            "权威 DN 位深", [8, 10, 12, 14, 16, 32], index=4, key="raw_bit_depth"
        )

        def _single_dest(input_path: Path) -> Path:
            override = st.session_state.raw_output_dir.strip()
            return Path(override) if override else input_path.parent / "processed"

        if st.button("处理该 RAW 文件", type="primary", use_container_width=True):
            try:
                outcome = batch_process_one(
                    raw_input_path,
                    _single_dest(Path(raw_input_path)),
                    preset=raw_preset,
                    gain_e_per_dn=raw_gain,
                    bit_depth=raw_bit_depth,
                    overwrite=raw_overwrite,
                )
                if outcome.status == "processed":
                    st.session_state.last_raw_outdir = str(outcome.output_dir)
                    st.success(
                        f"完成：结果保存在 {outcome.output_dir}（原图未改动）"
                    )
                else:
                    st.error(f"处理失败：{outcome.error}")
            except Exception as exc:
                st.error(str(exc))

        st.divider()
        st.markdown("#### 批量处理整个文件夹")
        raw_folder_path = st.text_input("RAW 文件夹", key="raw_folder_path")
        if st.button("浏览文件夹…", use_container_width=True, key="pick_raw_folder"):
            try:
                picked = _native_pick("dir")
                if picked:
                    st.session_state["_pending_raw_folder_path"] = picked
                    st.rerun()
            except Exception as exc:
                st.warning(f"无法打开目录选择窗口（可能为无界面环境）：{exc}")
        if st.button(
            "批量处理文件夹内全部 RAW",
            type="primary",
            use_container_width=True,
            key="raw_batch_btn",
        ):
            try:
                override = st.session_state.raw_output_dir.strip()
                with st.spinner("正在批量处理整个文件夹..."):
                    batch_report = process_raw_folder(
                        raw_folder_path,
                        Path(override) if override else None,
                        preset=raw_preset,
                        gain_e_per_dn=raw_gain,
                        bit_depth=raw_bit_depth,
                        overwrite=raw_overwrite,
                    )
                st.session_state["last_raw_batch"] = (
                    batch_report.summary(),
                    str(batch_report.dest),
                    [f"{o.source}: {o.error}" for o in batch_report.failed],
                )
            except Exception as exc:
                st.session_state["last_raw_batch"] = (f"批处理错误：{exc}", "", [])
        batch_msg = st.session_state.get("last_raw_batch")
        if batch_msg:
            summary, batch_dest, batch_fails = batch_msg
            st.info(f"{summary}；输出目录：{batch_dest}（原图未改动）")
            if batch_fails:
                st.code("\n".join(batch_fails))

        last_raw_outdir = st.session_state.get("last_raw_outdir")
        if last_raw_outdir:
            preview_path = (
                Path(last_raw_outdir) / "estimates" / "denoised_estimate.png"
            )
            if preview_path.is_file():
                st.image(str(preview_path), caption="保星去噪估计预览（原图未改动）")

def _ensure_catalog() -> None:
    """Auto-determine the background-star catalog from the selected source.

    Runs on validate/run. ``builtin`` uses the bundled offline starfield (always
    available, no network); ``gaia`` queries + projects Gaia for the current
    field params (cached by those params); ``none`` renders no background stars.
    """
    source = STAR_SOURCES.get(st.session_state.get("star_source"), "builtin")
    if source == "none":
        st.session_state.catalog_mode = "none"
        st.session_state.catalog_path = ""
        return
    if source == "builtin":
        if BUILTIN_STARFIELD.exists():
            st.session_state.catalog_mode = "csv_pixel"
            st.session_state.catalog_path = str(BUILTIN_STARFIELD)
        else:  # missing bundle -> fail safe to no stars rather than crashing
            st.session_state.catalog_mode = "none"
            st.session_state.catalog_path = ""
        return
    # gaia params render only when this source is selected; read defensively.
    gaia_ra = float(st.session_state.get("gaia_ra", 307.55))
    gaia_dec = float(st.session_state.get("gaia_dec", -17.56))
    gaia_radius = float(st.session_state.get("gaia_radius", 0.05))
    gaia_maglim = float(st.session_state.get("gaia_maglim", 16.0))
    gaia_roll = float(st.session_state.get("gaia_roll", 0.0))
    gaia_rows = int(st.session_state.get("gaia_rows", 3000))
    key = (
        round(gaia_ra, 5),
        round(gaia_dec, 5),
        round(gaia_radius, 5),
        round(gaia_maglim, 3),
        round(gaia_roll, 3),
        gaia_rows,
        int(st.session_state.width),
        int(st.session_state.height),
        round(float(st.session_state.pixel_pitch_um), 4),
        round(float(st.session_state.focal_length_m), 7),
    )
    cached = st.session_state.get("catalog_path", "")
    if (
        st.session_state.get("_gaia_cache_key") == key
        and cached
        and Path(cached).exists()
    ):
        st.session_state.catalog_mode = "csv_pixel"  # reuse cached field
        return
    try:
        from dart_sim.gaia import (
            build_gaia_pixel_catalog,
            pixel_scale_rad,
            write_pixel_catalog_csv,
        )

        scale = pixel_scale_rad(
            st.session_state.pixel_pitch_um, st.session_state.focal_length_m
        )
        with st.spinner("正在自动确定 Gaia 背景星表..."):
            rows = build_gaia_pixel_catalog(
                gaia_ra, gaia_dec,
                gaia_radius, gaia_maglim,
                int(st.session_state.width), int(st.session_state.height),
                scale, roll_deg=gaia_roll,
                row_limit=gaia_rows,
            )
        out_csv = (
            PACKAGE_ROOT / "output" / "dart_image_simulator_gaia"
            / f"gaia_{gaia_ra:.3f}_{gaia_dec:.3f}_g{gaia_maglim:.1f}.csv"
        )
        write_pixel_catalog_csv(rows, out_csv)
        st.session_state.catalog_mode = "csv_pixel"
        st.session_state.catalog_path = str(out_csv)
        st.session_state["_gaia_cache_key"] = key
        st.session_state["last_gaia_msg"] = ("ok", f"Gaia 自动确定：视场内 {len(rows)} 颗星。")
    except Exception as exc:
        st.session_state.catalog_mode = "none"
        st.session_state.catalog_path = ""
        st.session_state["last_gaia_msg"] = ("error", f"Gaia 自动查询失败（本次无星）：{exc}")


# Auto-determine the background catalog before building the config (no manual refresh).
if validate_clicked or run_clicked:
    _ensure_catalog()

mapping = None
normalized = None
config_error = None
try:
    mapping = _config_mapping()
except Exception as exc:
    config_error = f"配置构建失败：{exc}"
if mapping is not None:
    try:
        normalized = prepare_config(mapping, base_dir=PACKAGE_ROOT)
    except Exception as exc:
        config_error = str(exc)
yaml_text = (
    yaml.safe_dump(mapping, sort_keys=False, allow_unicode=True)
    if mapping is not None
    else "# 配置不可用：请修正上述错误\n"
)

if validate_clicked:
    if config_error:
        st.error(config_error)
    else:
        stars = sum(target.kind == "star" for target in normalized.targets)
        st.success(
            f"配置有效：{len(normalized.targets) - stars} 个目标，"
            f"{stars} 颗星，{len(normalized.exposure.seconds)} 个曝光帧"
        )

result = None
paths = None
run_error = None
if run_clicked:
    if config_error:
        run_error = config_error
    else:
        try:
            with st.spinner("正在仿真..."):
                simulated = simulate_service(mapping, base_dir=PACKAGE_ROOT)
                result = simulated.data["result"]
                st.session_state.last_result = result
                st.session_state.last_run_id = simulated.data.get("run_id")
                st.session_state.last_config_hash = simulated.data.get("config_hash")
                st.session_state.last_layer_hashes = simulated.data.get("layer_hashes")
                st.session_state.last_sim_config = simulated.data.get("config")
                st.session_state.last_paths = None
                st.session_state.last_run_dir = None
                # Auto-save only when the user has opted in.
                if st.session_state.get("auto_save", False):
                    import uuid
                    run_dir = (
                        Path(output_dir) / f"run_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
                    ).resolve()
                    paths_dict = write_run(
                        result,
                        str(run_dir),
                        run_id=simulated.data.get("run_id"),
                        config_hash=simulated.data.get("config_hash"),
                        layer_hashes=simulated.data.get("layer_hashes"),
                        seed=result.config.seed,
                        sky_e_per_px_s=result.config.observability.sky_e_per_px_s,
                    )
                    paths = paths_dict
                    st.session_state.last_paths = paths
                    st.session_state.last_run_dir = str(run_dir)
        except Exception as exc:  # surface failures (e.g. missing SPICE kernels)
            run_error = f"仿真失败：{exc}"
    if run_error:
        st.error(run_error)
    elif result is not None:
        msg = f"仿真完成：{len(result.frames)} 帧"
        if st.session_state.get("last_run_dir"):
            msg += f"，已保存到 {st.session_state.last_run_dir}"
        else:
            msg += "（结果在内存中，点击“保存结果”写入磁盘）"
        st.success(msg)

# Separate save button – writes the latest in-memory result to disk.
if save_clicked:
    result_to_save = st.session_state.get("last_result")
    if result_to_save is None:
        st.warning("没有可保存的结果，请先点击“运行仿真”。")
    else:
        try:
            import uuid
            run_dir = (
                Path(output_dir) / f"run_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
            ).resolve()
            paths_dict = write_run(
                result_to_save,
                str(run_dir),
                run_id=st.session_state.get("last_run_id"),
                config_hash=st.session_state.get("last_config_hash"),
                layer_hashes=st.session_state.get("last_layer_hashes"),
                seed=result_to_save.config.seed,
                sky_e_per_px_s=result_to_save.config.observability.sky_e_per_px_s,
            )
            st.session_state.last_paths = paths_dict
            st.session_state.last_run_dir = str(run_dir)
            st.success(f"已保存 {len(result_to_save.frames)} 帧到独立目录：{run_dir}（不会覆盖历史运行）")
        except Exception as exc:
            st.error(f"保存失败：{exc}")

result = result or st.session_state.get("last_result")
paths = paths or st.session_state.get("last_paths")

st.divider()
left, right = st.columns([1.45, 1])
with left:
    st.subheader("图像与真值")
    if result:
        frame_index = 0
        n_frames = len(result.frames)
        if n_frames > 1:
            frame_index = st.slider(
                "查看帧", 0, n_frames - 1, 0, key="view_frame_index"
            )
        frame = result.frames[frame_index]
        epoch_txt = (
            frame.start_utc.isoformat() if frame.start_utc is not None else "—"
        )
        st.caption(
            f"本次共 {n_frames} 帧；当前第 {frame_index + 1}/{n_frames} 帧 · "
            f"曝光 {frame.exposure_s * 1000:.3f} ms · 历元 {epoch_txt}"
            + ("（拖动“查看帧”切换各帧）" if n_frames > 1 else "")
        )
        # --- Display range controls (Phase F: fix inconsistent backgrounds) ---
        st.session_state.setdefault("display_mode", "auto")
        display_mode = st.radio(
            "显示范围",
            ["auto", "lock_first", "manual"],
            format_func=lambda x: {
                "auto": "自动（每帧独立百分位）",
                "lock_first": "锁定首帧范围",
                "manual": "手动指定",
            }[x],
            horizontal=True,
            key="display_mode",
        )
        if display_mode == "lock_first":
            if "locked_display_range" not in st.session_state:
                first_img = result.frames[0].image
                st.session_state.locked_display_range = tuple(
                    np.percentile(first_img, [1, 99.9])
                )
            lo, hi = st.session_state.locked_display_range
        elif display_mode == "manual":
            col_lo, col_hi = st.columns(2)
            lo = float(col_lo.number_input("vmin", value=0.0, key="display_vmin"))
            hi = float(col_hi.number_input("vmax", value=4095.0, key="display_vmax"))
        else:
            lo, hi = np.percentile(frame.image, [1, 99.9])
        if hi <= lo:
            hi = lo + 1.0
        st.caption(f"显示范围: vmin={lo:.2f}, vmax={hi:.2f}")
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.imshow(frame.image, cmap="gray", vmin=lo, vmax=hi, origin="upper")
        for truth in frame.targets:
            if truth.kind == "target":
                rendered = getattr(truth, "rendered", True)
                resolved = getattr(truth, "resolved", False)
                ang_px = float(getattr(truth, "angular_radius_px", 0.0) or 0.0)
                color = "#1f9d55" if rendered else "#c54f36"
                if resolved:
                    # draw the resolved disk extent instead of a point marker
                    ax.add_patch(
                        plt.Circle(
                            (truth.x, truth.y), ang_px, fill=False,
                            edgecolor="#22a0d6", lw=1.6,
                        )
                    )
                    label = f"{truth.name} (resolved r≈{ang_px:.1f}px)"
                    lcolor = "#22a0d6"
                else:
                    marker = "+" if rendered else "x"
                    ax.plot(
                        truth.x, truth.y, marker=marker, ms=12, mew=1.5, color=color
                    )
                    label = truth.name if rendered else f"{truth.name} (low SNR)"
                    lcolor = color
                ax.text(truth.x + 3, truth.y + 3, label, fontsize=8, color=lcolor)
        ax.set_xlabel("x / pixel")
        ax.set_ylabel("y / pixel")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    else:
        st.info("校验配置后点击“运行仿真”生成图像。")
with right:
    st.subheader("当前场景")
    st.markdown(f"**{st.session_state.scene_type}**")
    st.caption(f"input_mode = `{st.session_state.input_mode}`")
    st.subheader("复现信息")
    st.code(cli_command("config.yaml", output_dir), language="powershell")
    st.download_button(
        "下载 YAML",
        yaml_text.encode("utf-8"),
        file_name="dart_sim_config.yaml",
        mime="text/yaml",
        use_container_width=True,
    )
    if result:
        frame = result.frames[0]
        targets = sum(truth.kind == "target" for truth in frame.targets)
        stars = sum(truth.kind == "star" for truth in frame.targets)
        m1, m2 = st.columns(2)
        m1.metric("帧数", len(result.frames))
        m2.metric("目标", targets)
        m3, m4 = st.columns(2)
        m3.metric("星", stars)
        m4.metric("曝光 / ms", f"{frame.exposure_s * 1000:.3f}")
        # --- Run traceability (Phase E) ---
        st.subheader("运行追溯")
        run_id = st.session_state.get("last_run_id", "—")
        config_hash = st.session_state.get("last_config_hash", "—")
        st.caption(f"run_id: `{run_id}`")
        st.caption(f"config_sha256: `{config_hash[:16]}…`" if config_hash and config_hash != "—" else "config_sha256: —")
        layer_hashes = st.session_state.get("last_layer_hashes")
        if layer_hashes:
            with st.expander("各图层 SHA-256", expanded=False):
                for lh in layer_hashes:
                    st.caption(f"帧 {lh.get('frame_index', '?')}:")
                    st.code(
                        f"scene_float:     {lh.get('scene_float_sha256', '?')[:16]}…\n"
                        f"detector_float:  {lh.get('detector_float_sha256', '?')[:16]}…\n"
                        f"raw_dn:          {lh.get('raw_dn_sha256', '?')[:16]}…",
                        language="text",
                    )
        if st.session_state.get("last_run_dir"):
            st.caption(f"保存目录: {st.session_state.last_run_dir}")

if result:
    truth_rows = []
    for frame in result.frames:
        for truth in frame.targets:
            truth_rows.append({"frame": frame.index, **asdict(truth)})
    result_tabs = st.tabs(["真值", "统计", "归一化配置", "输出文件"])
    with result_tabs[0]:
        st.dataframe(pd.DataFrame(truth_rows), use_container_width=True)
    with result_tabs[1]:
        st.write(
            {
                "min_dn": float(np.min(result.frames[0].image)),
                "median_dn": float(np.median(result.frames[0].image)),
                "max_dn": float(np.max(result.frames[0].image)),
            }
        )
    with result_tabs[2]:
        st.json(asdict(result.config))
    with result_tabs[3]:
        if paths:
            st.write({key: str(value) for key, value in paths.items()})
            first_fits = Path(paths["fits"][0])
            st.download_button(
                "下载首帧 FITS",
                first_fits.read_bytes(),
                file_name=first_fits.name,
                mime="application/fits",
            )
