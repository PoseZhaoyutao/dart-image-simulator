"""Streamlit scientific workbench for the standalone DART image simulator."""

from __future__ import annotations

from dataclasses import asdict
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
from dart_sim.gui_state import cli_command
from dart_sim.models import TaskCapabilities
from dart_sim.raw_pipeline import load_raw_input, resolve_authoritative_raw_path
from dart_sim.services import (
    process_real_raw as process_raw_service,
    simulate as simulate_service,
    write_products,
)
from dart_sim.spice_backend import parse_meta_kernel_paths


PRESETS = {
    "短曝光 5 ms": PACKAGE_ROOT / "configs" / "short_exposure.yaml",
    "全幅长曝光 90 ms": PACKAGE_ROOT / "configs" / "long_exposure_90ms.yaml",
    "SPICE 多目标": PACKAGE_ROOT / "configs" / "spice_multi_target.yaml",
    "自定义曝光扫描": PACKAGE_ROOT / "configs" / "custom_example.yaml",
}
EXPOSURE_LABELS = {"单值": "scalar", "序列": "sequence", "扫描": "sweep"}


def _load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _target_defaults() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "name": "DID",
                "kind": "target",
                "model": "fixed_pixel",
                "x": 128.25,
                "y": 130.75,
                "signal_electrons": 1200.0,
                "signal_electrons_per_s": None,
                "apparent_magnitude": None,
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
        ):
            value = record.get(key)
            if value is not None and not pd.isna(value):
                target[key] = float(value)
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
    values = [
        float(part.strip())
        for part in st.session_state.exposure_values.split(",")
        if part.strip()
    ]
    mode = EXPOSURE_LABELS[st.session_state.exposure_mode]
    if mode == "scalar":
        exposure = {"exposure_ms": values[0]}
    else:
        exposure = {"exposure": {f"{mode}_ms": values}}
    catalog = {"mode": st.session_state.catalog_mode}
    if st.session_state.catalog_mode == "random_pixel":
        catalog.update(
            {
                "count": int(st.session_state.catalog_count),
                "magnitude_range": [
                    float(st.session_state.catalog_mag_min),
                    float(st.session_state.catalog_mag_max),
                ],
                "seed": int(st.session_state.seed) + 17,
            }
        )
    elif st.session_state.catalog_mode == "csv_pixel":
        catalog["path"] = st.session_state.catalog_path
    return {
        "mission": "dart" if st.session_state.task_profile == "DART" else "custom",
        "instrument": "draco",
        "capabilities": {
            "simulation": True,
            "spice": st.session_state.task_profile == "DART",
            "real_raw": st.session_state.task_profile == "DART",
        },
        "input_mode": st.session_state.input_mode,
        "dimensions": [int(st.session_state.height), int(st.session_state.width)],
        "seed": int(st.session_state.seed),
        **exposure,
        "timeline": {
            "start_epoch_utc": st.session_state.start_epoch_utc,
            "cadence_s": float(st.session_state.cadence_s),
            "frame_count": int(st.session_state.frame_count),
            "integration_samples": int(st.session_state.integration_samples),
        },
        "camera": {"pixel_pitch_um": float(st.session_state.pixel_pitch_um)},
        "optics": {
            "focal_length_m": float(st.session_state.focal_length_m),
            "aperture_m": float(st.session_state.aperture_m),
            "throughput": float(st.session_state.throughput),
            "quantum_efficiency": float(st.session_state.quantum_efficiency),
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
        "template": {"path": st.session_state.template_path},
        "geometry": {
            "camera_to_inertial": yaml.safe_load(
                st.session_state.camera_to_inertial
            )
        },
        "spice": {
            "meta_kernel": st.session_state.meta_kernel,
            "observer": st.session_state.observer,
            "camera_frame": st.session_state.camera_frame,
            "inertial_frame": st.session_state.inertial_frame,
            "aberration": st.session_state.aberration,
            "epoch_utc": st.session_state.epoch_utc,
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
        if "sweep_ms" in raw:
            st.session_state.exposure_mode = "扫描"
            raw_exposure = raw["sweep_ms"]
        else:
            st.session_state.exposure_mode = "序列"
            raw_exposure = raw.get("sequence_ms", raw.get("seconds", [5]))
    else:
        st.session_state.exposure_mode = "单值"
    st.session_state.exposure_values = (
        ",".join(str(value) for value in raw_exposure)
        if isinstance(raw_exposure, list)
        else str(raw_exposure)
    )
    timeline = data.get("timeline", {})
    st.session_state.start_epoch_utc = timeline.get(
        "start_epoch_utc",
        data.get("spice", {}).get("epoch_utc", "2022-09-26T23:14:00Z"),
    )
    st.session_state.cadence_s = timeline.get("cadence_s", 0.1)
    st.session_state.frame_count = timeline.get(
        "frame_count",
        len(raw_exposure) if isinstance(raw_exposure, list) else 1,
    )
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
                "spice_target": target.get("target", ""),
                "direction": (
                    yaml.safe_dump(target.get("direction"), flow_style=True).strip()
                    if target.get("direction") is not None
                    else ""
                ),
                "trajectory": (
                    yaml.safe_dump(target.get("trajectory"), flow_style=True).strip()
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
    st.session_state.meta_kernel = spice.get(
        "meta_kernel",
        str(PACKAGE_ROOT.parent / "output" / "spice_kernels" / "dart_v04.tm"),
    )
    st.session_state.observer = str(spice.get("observer", "-135"))
    st.session_state.camera_frame = spice.get("camera_frame", "DART_DRACO")
    st.session_state.inertial_frame = spice.get("inertial_frame", "J2000")
    st.session_state.aberration = spice.get("aberration", "LT+S")
    st.session_state.epoch_utc = spice.get(
        "epoch_utc", "2022-09-26T23:14:00"
    )
    st.session_state.template_path = ""
    st.session_state.catalog_mode = data.get("catalog", {}).get("mode", "none")
    st.session_state.catalog_count = data.get("catalog", {}).get("count", 20)
    st.session_state.catalog_mag_min = 10.5
    st.session_state.catalog_mag_max = 14.5
    st.session_state.catalog_path = ""
    observability = data.get("observability", {})
    st.session_state.detection_product = observability.get(
        "detection_product",
        "detector_float",
    )
    st.session_state.detection_threshold_snr = observability.get(
        "detection_threshold_snr",
        5.0,
    )
    st.session_state.camera_to_inertial = "[[1, 0, 0], [0, 1, 0], [0, 0, 1]]"


st.set_page_config(page_title="DART 图像仿真器", layout="wide")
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

if "targets_table" not in st.session_state:
    _apply_preset(PRESETS["短曝光 5 ms"])
if "input_mode" not in st.session_state:
    st.session_state.input_mode = "direct"
if "task_profile" not in st.session_state:
    st.session_state.task_profile = "DART"

with st.sidebar:
    st.subheader("运行控制")
    st.selectbox(
        "任务能力",
        ["DART", "仅仿真"],
        key="task_profile",
    )
    preset_name = st.selectbox("预设", list(PRESETS), key="preset_name")
    if st.button("载入预设", use_container_width=True):
        _apply_preset(PRESETS[preset_name])
        st.session_state.input_mode = (
            "spice" if preset_name == "SPICE 多目标" else "preset"
        )
        st.rerun()
    st.selectbox(
        "输入模式",
        ["direct", "physical", "preset", "template", "spice"],
        key="input_mode",
    )
    output_dir = st.text_input(
        "输出目录",
        "output/dart_image_simulator_gui/run",
    )
    validate_clicked = st.button("校验配置", use_container_width=True)
    run_clicked = st.button("运行仿真", type="primary", use_container_width=True)

st.title("DART/DRACO 图像仿真工作台")
st.caption("浮点场景、可调曝光、多目标、星表、PSF、探测器响应与 SPICE 几何统一入口")

tab_labels = ["相机与曝光", "PSF 与探测器", "多目标", "模板、星表与 SPICE"]
if st.session_state.task_profile == "DART":
    tab_labels.append("真实 RAW")
workbench_tabs = st.tabs(tab_labels)
camera_tab, psf_tab, target_tab, external_tab = workbench_tabs[:4]
raw_tab = workbench_tabs[4] if len(workbench_tabs) == 5 else None

with camera_tab:
    c1, c2, c3 = st.columns(3)
    c1.number_input("图像宽度", min_value=16, max_value=4096, step=16, key="width")
    c2.number_input("图像高度", min_value=16, max_value=4096, step=16, key="height")
    c3.number_input("随机种子", min_value=0, step=1, key="seed")
    c1.selectbox("曝光模式", list(EXPOSURE_LABELS), key="exposure_mode")
    c2.text_input("曝光值 / ms（逗号分隔）", key="exposure_values")
    c3.number_input("像元尺寸 / um", min_value=0.1, format="%.4f", key="pixel_pitch_um")
    c1.text_input("首帧历元 UTC", key="start_epoch_utc")
    c2.number_input("帧间隔 / s", min_value=0.000001, key="cadence_s")
    c3.number_input("批量帧数", min_value=1, step=1, key="frame_count")
    c1.number_input(
        "曝光内积分采样数",
        min_value=1,
        step=1,
        key="integration_samples",
    )
    c1.number_input("焦距 / m", min_value=0.001, format="%.7f", key="focal_length_m")
    c2.number_input("口径 / m", min_value=0.001, format="%.5f", key="aperture_m")
    c3.number_input("通光效率", min_value=0.001, max_value=1.0, key="throughput")
    c3.number_input("量子效率", min_value=0.001, max_value=1.0, key="quantum_efficiency")

with psf_tab:
    left, middle, right = st.columns(3)
    left.selectbox(
        "PSF 模型",
        ["gaussian_integrated", "gaussian_elliptical", "moffat", "airy", "motion"],
        key="psf_model",
    )
    left.number_input("sigma / pixel", min_value=0.05, key="sigma_px")
    left.number_input("sigma x / pixel", min_value=0.05, key="sigma_x_px")
    left.number_input("sigma y / pixel", min_value=0.05, key="sigma_y_px")
    middle.number_input("Moffat alpha / pixel", min_value=0.05, key="alpha_px")
    middle.number_input("Moffat beta", min_value=1.01, key="beta")
    middle.number_input("旋转角 / deg", key="angle_deg")
    middle.number_input("拖影 dx / pixel", key="motion_dx")
    middle.number_input("拖影 dy / pixel", key="motion_dy")
    right.number_input("增益 / e-/DN", min_value=0.01, key="gain")
    right.number_input("读出噪声 / e-", min_value=0.0, key="read_noise")
    right.number_input("暗电流 / e-/pixel/s", min_value=0.0, key="dark_current")
    right.number_input("偏置 / DN", key="bias")
    right.number_input("行固定图样 / DN", min_value=0.0, key="row_fpn")
    right.number_input("上下半帧偏置 / DN", min_value=0.0, key="row_half_offset")
    right.number_input("列固定图样 / DN", min_value=0.0, key="column_fpn")
    right.number_input("PRNU", min_value=0.0, max_value=1.0, format="%.5f", key="prnu")
    right.number_input(
        "热像元比例", min_value=0.0, max_value=1.0, format="%.6f", key="hot_fraction"
    )
    right.number_input("饱和 DN", min_value=1.0, key="saturation")
    right.checkbox("ADC 量化", key="quantize")

with target_tab:
    st.session_state.targets_table = st.data_editor(
        st.session_state.targets_table,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "kind": st.column_config.SelectboxColumn(
                "类型", options=["target", "star"]
            ),
            "model": st.column_config.SelectboxColumn(
                "位置来源",
                options=["fixed_pixel", "pixel_trajectory", "inertial_direction", "spice"],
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
        key="targets_editor",
    )

with external_tab:
    e1, e2, e3 = st.columns(3)
    e1.text_input("模板 FITS", key="template_path")
    e2.selectbox(
        "星表模式",
        ["none", "random_pixel", "csv_pixel"],
        key="catalog_mode",
    )
    e3.text_input("投影星表 CSV", key="catalog_path")
    e1.number_input("随机星数", min_value=0, max_value=10000, key="catalog_count")
    e2.number_input("最亮星等", key="catalog_mag_min")
    e3.number_input("最暗星等", key="catalog_mag_max")
    e1.selectbox(
        "检测产品",
        ["scene_float", "detector_float", "raw_dn"],
        key="detection_product",
    )
    e2.number_input(
        "检测阈值 / SNR",
        min_value=0.1,
        key="detection_threshold_snr",
    )
    st.text_input(
        "相机到惯性系 3×3 矩阵（YAML）",
        key="camera_to_inertial",
    )
    st.divider()
    st.text_input("SPICE meta-kernel", key="meta_kernel")
    s1, s2, s3 = st.columns(3)
    s1.text_input("观测器", key="observer")
    s2.text_input("相机坐标系", key="camera_frame")
    s3.text_input("惯性坐标系", key="inertial_frame")
    s1.text_input("光行差修正", key="aberration")
    s2.text_input("历元 UTC", key="epoch_utc")
    if st.button("检查 SPICE 内核"):
        try:
            report = parse_meta_kernel_paths(st.session_state.meta_kernel)
            if report.missing:
                st.error(f"缺少 {len(report.missing)} 个内核文件")
                st.code("\n".join(str(path) for path in report.missing))
            else:
                st.success(f"内核完整：{len(report.resolved)} 个文件")
        except Exception as exc:
            st.error(str(exc))

if raw_tab is not None:
    with raw_tab:
        st.caption(
            "输入浏览 PNG 时优先读取同名 FITS。输出是恢复估计，不是真实无噪声真值。"
        )
        raw_input_path = st.text_input(
            "DART RAW FITS 或同名浏览 PNG",
            str(
                Path(
                    r"E:\Datasets\DART\data_dracoraw\approach\2022\240"
                )
                / "dart_0399345229_14197_02_raw.png"
            ),
            key="raw_input_path",
        )
        raw_output_dir = st.text_input(
            "RAW 输出目录",
            "output/dart_image_simulator_raw/gui_run",
            key="raw_output_dir",
        )
        r1, r2, r3 = st.columns(3)
        raw_preset = r1.selectbox(
            "恢复强度",
            ["conservative", "standard", "strong"],
            index=1,
            key="raw_preset",
        )
        raw_gain = r2.number_input(
            "增益 / e-/DN",
            min_value=0.01,
            value=15.0,
            key="raw_gain",
        )
        raw_bit_depth = r3.selectbox(
            "权威 DN 位深",
            [8, 10, 12, 14, 16, 32],
            index=4,
            key="raw_bit_depth",
        )
        raw_clicked = st.button(
            "处理 RAW",
            type="primary",
            use_container_width=True,
        )
        if raw_clicked:
            try:
                requested = Path(raw_input_path)
                scientific_source = resolve_authoritative_raw_path(requested)
                raw_input = load_raw_input(
                    scientific_source,
                    capabilities=TaskCapabilities(
                        simulation=True,
                        spice=True,
                        real_raw=True,
                    ),
                    fits_metadata={
                        "product_role": "raw_dn",
                        "gain_e_per_dn": raw_gain,
                        "bit_depth": raw_bit_depth,
                        "orientation": "detector_native",
                        "instrument": "DRACO",
                    },
                )
                restored = process_raw_service(raw_input, preset=raw_preset)
                raw_written = write_products(
                    restored.data["result"],
                    raw_output_dir,
                )
                st.session_state.last_raw_paths = raw_written.data["paths"]
                st.session_state.last_raw_quality = restored.data["quality_report"]
                if requested != scientific_source:
                    st.info(f"浏览 PNG 已映射到科学 FITS：{scientific_source}")
                st.success("RAW 恢复完成；产品已标注为 estimate，truth_available=false。")
            except Exception as exc:
                st.error(str(exc))
        last_raw_paths = st.session_state.get("last_raw_paths")
        last_raw_quality = st.session_state.get("last_raw_quality")
        if last_raw_paths:
            preview_path = Path(last_raw_paths["preview"])
            if preview_path.is_file():
                st.image(str(preview_path), caption="保星去噪估计预览")
        if last_raw_quality:
            st.json(last_raw_quality)

try:
    mapping = _config_mapping()
    normalized = prepare_config(mapping, base_dir=PACKAGE_ROOT)
    yaml_text = yaml.safe_dump(mapping, sort_keys=False, allow_unicode=True)
    config_error = None
except Exception as exc:
    normalized = None
    yaml_text = yaml.safe_dump(_config_mapping(), sort_keys=False, allow_unicode=True)
    config_error = str(exc)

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
if run_clicked:
    if config_error:
        st.error(config_error)
    else:
        with st.spinner("正在仿真并写出产物..."):
            simulated = simulate_service(mapping, base_dir=PACKAGE_ROOT)
            result = simulated.data["result"]
            paths = write_products(result, output_dir).data["paths"]
            st.session_state.last_result = result
            st.session_state.last_paths = paths

result = result or st.session_state.get("last_result")
paths = paths or st.session_state.get("last_paths")

st.divider()
left, right = st.columns([1.45, 1])
with left:
    st.subheader("图像与真值")
    if result:
        frame = result.frames[0]
        lo, hi = np.percentile(frame.image, [1, 99.9])
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.imshow(frame.image, cmap="gray", vmin=lo, vmax=hi, origin="upper")
        for truth in frame.targets:
            if truth.kind == "target":
                ax.plot(truth.x, truth.y, marker="+", ms=12, mew=1.5)
                ax.text(truth.x + 3, truth.y + 3, truth.name, fontsize=8)
        ax.set_xlabel("x / pixel")
        ax.set_ylabel("y / pixel")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    else:
        st.info("校验配置后点击“运行仿真”生成图像。")
with right:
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
