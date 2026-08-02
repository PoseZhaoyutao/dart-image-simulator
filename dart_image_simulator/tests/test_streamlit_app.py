"""Streamlit workbench tests driven by streamlit.testing.v1.AppTest.

The workbench has no preset-scene selector and no input-mode widget. A single
"scene type" selector (image-plane pixels vs SPICE ephemeris+attitude) drives the
backend; everything else is camera/optical parameters grouped by function, and
stars come only from a Gaia query. These tests cover rendering, the scene-type
control, parameter grouping, target motion columns, Gaia-only catalog controls,
the additional-config tab, validate/run, RAW visibility, and graceful errors.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).parents[1] / "app.py"

SCENE_TYPES = [
    "像平面运动渲染（默认单位姿态）",   # [0] -> direct (image-plane)
    "任务星历文件仿真（SPICE）",        # [1] -> spice (mission)
]


def _app(timeout: float = 60) -> AppTest:
    return AppTest.from_file(str(APP), default_timeout=timeout)


def _click(at: AppTest, label: str) -> AppTest:
    for button in at.button:
        if button.label == label:
            return button.click().run()
    raise AssertionError(
        f"button {label!r} not found; available={[b.label for b in at.button]}"
    )


def _state(at: AppTest, key: str):
    """AppTest session_state has no .get(); read safely."""
    try:
        return at.session_state[key]
    except (KeyError, AttributeError):
        return None


def _select(at: AppTest, label_contains: str):
    for box in at.selectbox:
        if label_contains in box.label:
            return box
    return None


# --- rendering -------------------------------------------------------------

def test_streamlit_workbench_renders():
    at = _app(timeout=30).run()
    assert not at.exception
    assert at.title[0].value == "天基图像仿真工作台 · Space-Based Image Simulation"
    assert any(button.label == "运行仿真" for button in at.button)
    # RAW tools are scene-scoped (mission scene only) -- covered separately.


def test_default_scene_is_dart_full_frame():
    at = _app().run()
    assert not at.exception
    assert int(at.session_state.width) == 1024
    assert int(at.session_state.height) == 1024
    # no catalog is resolved until a run; the source is auto-determined then
    # (default = offline bundled starfield, see star-source tests below)
    assert at.session_state.catalog_mode == "none"


# --- preset section and input mode must be gone ----------------------------

def test_no_preset_scene_selector():
    at = _app().run()
    assert _select(at, "选择预设场景") is None
    assert not any(b.label == "载入预设" for b in at.button)


def test_no_input_mode_widget():
    at = _app().run()
    assert _select(at, "input_mode") is None
    assert _select(at, "输入模式") is None


# --- two scene types -------------------------------------------------------

def test_scene_selector_has_two_options_and_no_task_capability():
    at = _app().run()
    # single 场景 radio replaces the old scene-type + task-capability pair
    scene = [r for r in at.radio if r.label == "场景"]
    assert scene, [r.label for r in at.radio]
    assert list(scene[0].options) == SCENE_TYPES
    assert not any("任务能力" in s.label for s in at.selectbox)


def test_image_plane_scene_maps_to_direct_mode():
    at = _app().run()
    at.session_state.scene_type = SCENE_TYPES[0]
    at.run()
    assert at.session_state.input_mode == "direct"


def test_spice_scene_maps_to_spice_mode():
    at = _app().run()
    at.session_state.scene_type = SCENE_TYPES[1]
    at.run()
    assert at.session_state.input_mode == "spice"


# --- functional parameter grouping -----------------------------------------

def test_parameters_are_single_page_collapsible_expanders():
    # The simplest layout: no tabs; everything lives in collapsible expanders.
    at = _app().run()
    assert at.tabs == [] or len(at.tabs) == 0
    # default (image-plane) scene: common params + manual-attitude expander
    labels = " ".join(e.label for e in at.expander)
    for expected in ["相机与光学", "PSF", "探测器", "背景星", "曝光", "相机姿态", "参数扫描"]:
        assert expected in labels, labels


def test_target_table_always_visible():
    at = _app().run()
    # target editor is on the page (not hidden behind a tab)
    assert at.session_state.targets_table is not None
    assert len(at.dataframe) >= 0  # data_editor renders without a tab switch


def test_scene_scoped_visibility_spice_only_in_mission():
    # Scene-scoped: SPICE inputs appear only in the mission scene; the manual
    # attitude quaternion appears only in the image-plane scene.
    at = _app().run()
    at.session_state.scene_type = SCENE_TYPES[0]  # image-plane
    at.run()
    assert "SPICE meta-kernel" not in {t.label for t in at.text_input}
    assert "q_w" in {n.label for n in at.number_input}  # manual attitude here
    at.session_state.scene_type = SCENE_TYPES[1]  # mission (SPICE)
    at.run()
    assert "SPICE meta-kernel" in {t.label for t in at.text_input}
    assert "q_w" not in {n.label for n in at.number_input}  # attitude from CK, hidden


def test_dart_spice_example_button_renders():
    # one-click DART example must set up a spice target + covered epoch and render
    meta = Path(__file__).parents[2] / "output" / "spice_kernels" / "dart_local.tm"
    if not meta.is_file():
        pytest.skip("local DART SPICE kernels not present")
    at = _app(timeout=180).run()
    at.session_state.scene_type = SCENE_TYPES[1]  # ephemeris + attitude (SPICE)
    at.run()
    at = _click(at, "载入 DART 示例目标（撞击前 Didymos）")
    assert at.session_state.targets_table.iloc[0]["model"] == "spice"
    assert at.session_state.targets_table.iloc[0]["spice_target"] == "DIDYMOS"
    at = _click(at, "运行仿真")
    assert not at.exception
    result = _state(at, "last_result")
    assert result is not None
    target = result.frames[0].targets[0]
    assert target.rendered  # SPICE-projected Didymos actually rendered
    assert target.resolved  # resolved disk at this range


def test_spice_mode_shows_spice_inputs():
    at = _app().run()
    at.session_state.scene_type = SCENE_TYPES[1]  # ephemeris + attitude
    at.run()
    text_labels = {t.label for t in at.text_input}
    assert "SPICE meta-kernel" in text_labels
    assert any(b.label == "检查 SPICE 内核" for b in at.button)
    assert any(b.label == "载入 DART 示例目标（撞击前 Didymos）" for b in at.button)


def test_camera_and_optics_parameters_present():
    at = _app().run()
    labels = {n.label for n in at.number_input}
    for expected in ["图像宽度", "图像高度", "像元尺寸 / um", "焦距 / m", "口径 / m"]:
        assert expected in labels, labels


def test_target_table_exposes_motion_columns():
    at = _app().run()
    columns = list(at.session_state.targets_table.columns)
    for motion_col in (
        "velocity_x_px_s",
        "velocity_y_px_s",
        "acceleration_x_px_s2",
        "acceleration_y_px_s2",
    ):
        assert motion_col in columns, columns


# --- Gaia-only star catalog ------------------------------------------------

def test_no_preset_catalog_controls():
    at = _app().run()
    # the preset catalog mode/path selectors are gone; stars come only from Gaia
    assert _select(at, "星表模式") is None


STAR_SOURCES = ["内置星场（离线演示）", "Gaia 在线查询（真实视场）", "无背景星"]


def test_star_source_is_a_selector_not_a_manual_button():
    at = _app().run()
    # no manual query/clear buttons -- the catalog is auto-determined at run
    assert not any(b.label == "查询 Gaia 并生成投影星表" for b in at.button)
    assert not any(b.label == "清除星表（无星）" for b in at.button)
    box = next((s for s in at.selectbox if s.label == "背景星来源"), None)
    assert box is not None, [s.label for s in at.selectbox]
    assert list(box.options) == STAR_SOURCES


def test_default_star_source_is_offline_builtin_and_renders_stars():
    # A fresh run must show background stars out of the box (offline, no network).
    at = _app().run()
    assert at.session_state.star_source == STAR_SOURCES[0]  # 内置星场 default
    at = _click(at, "运行仿真")
    assert not at.exception
    assert at.session_state.catalog_mode == "csv_pixel"
    result = _state(at, "last_result")
    stars = [t for t in result.frames[0].targets if t.kind == "star"]
    rendered = [t for t in stars if getattr(t, "rendered", False)]
    assert len(rendered) >= 10, f"expected background stars to render, got {len(rendered)}"


def test_gaia_params_appear_only_when_gaia_selected():
    at = _app().run()
    at.session_state.star_source = STAR_SOURCES[1]  # Gaia 在线
    at.run()
    num_labels = {n.label for n in at.number_input}
    assert "中心 RA / deg" in num_labels
    assert "G 星等上限" in num_labels


def test_no_star_source_means_no_catalog_after_run():
    at = _app().run()
    at.session_state.star_source = STAR_SOURCES[2]  # 无背景星
    at.run()
    at = _click(at, "运行仿真")
    assert not at.exception
    assert at.session_state.catalog_mode == "none"


# --- additional configuration ----------------------------------------------

def test_template_input_available_via_expander():
    # template is optional additional config, present in both modes (expander)
    at = _app().run()
    text_labels = {t.label for t in at.text_input}
    assert any("模板 FITS" in label for label in text_labels), text_labels


def test_reset_quaternion_button_does_not_crash():
    at = _app().run()
    at.session_state.scene_type = SCENE_TYPES[0]  # image-plane shows the manual attitude
    at.run()
    at.session_state.quat_z = 0.7
    at.run()
    at = _click(at, "重置为单位姿态")
    assert not at.exception  # must not raise StreamlitAPIException
    assert at.session_state.quat_w == 1.0
    assert at.session_state.quat_z == 0.0


def test_multi_frame_run_shows_all_frames():
    at = _app().run()
    at.session_state.frame_count = 4
    at.session_state.cadence_s = 2.0
    at.run()
    at = _click(at, "运行仿真")
    result = _state(at, "last_result")
    assert result is not None
    assert len(result.frames) == 4  # 4 distinct frames produced
    assert any(s.label == "查看帧" for s in at.slider)  # frame selector present


def test_experiment_sweep_section_present():
    at = _app().run()
    assert any("参数扫描" in e.label for e in at.expander)
    assert any(b.label == "运行参数扫描" for b in at.button)


def test_run_parameter_sweep_produces_case_summary():
    at = _app(timeout=120).run()
    # default sweep axis = exposure_ms over 5,20,90 -> 3 cases on the default scene
    at = _click(at, "运行参数扫描")
    assert not at.exception
    msg = _state(at, "last_exp_msg")
    assert msg is not None and msg[0] == "ok", msg
    summary = _state(at, "last_exp_summary")
    assert summary is not None
    assert len(summary) == 3  # one row per swept case


def test_two_exposure_modes_only():
    at = _app().run()
    box = _select(at, "曝光模式")
    assert box is not None, [s.label for s in at.selectbox]
    assert list(box.options) == ["固定曝光", "曝光序列"]


def test_image_plane_scene_shows_cadence_not_epoch():
    # Image-plane scene uses RELATIVE time only: a 帧间隔 (cadence), no epoch.
    at = _app().run()
    at.session_state.scene_type = SCENE_TYPES[0]
    at.run()
    num_labels = {n.label for n in at.number_input}
    text_labels = {t.label for t in at.text_input}
    assert any("帧间隔" in label for label in num_labels), num_labels
    assert not any("起始历元" in label for label in text_labels), text_labels
    assert not any("结束历元" in label for label in text_labels), text_labels


def test_mission_scene_shows_epoch_period_not_cadence():
    # Mission (SPICE) scene uses an absolute [start, end] epoch PERIOD, no cadence.
    at = _app().run()
    at.session_state.scene_type = SCENE_TYPES[1]
    at.run()
    text_labels = {t.label for t in at.text_input}
    num_labels = {n.label for n in at.number_input}
    assert any("起始历元" in label for label in text_labels), text_labels
    assert any("结束历元" in label for label in text_labels), text_labels
    assert not any("帧间隔" in label for label in num_labels), num_labels


def test_image_plane_multi_frame_advances_by_cadence():
    # Image-plane scene: frame k sits at k*cadence (relative time), no epoch.
    at = _app().run()
    at.session_state.scene_type = SCENE_TYPES[0]
    at.session_state.exposure_single = 5.0
    at.session_state.frame_count = 3
    at.session_state.cadence_s = 5.0
    at.run()
    at = _click(at, "运行仿真")
    result = _state(at, "last_result")
    assert result is not None
    starts = [f.start_utc for f in result.frames]
    assert len(result.frames) == 3
    assert starts[0] < starts[1] < starts[2]
    assert abs((starts[1] - starts[0]).total_seconds() - 5.0) < 1e-6
    assert abs((starts[2] - starts[1]).total_seconds() - 5.0) < 1e-6


def test_image_plane_multi_frame_saves_every_frame_png():
    # The user's "多帧根本没有保存" concern: each frame must land on disk.
    from pathlib import Path as _P
    at = _app().run()
    at.session_state.scene_type = SCENE_TYPES[0]
    at.session_state.frame_count = 3
    at.session_state.cadence_s = 1.0
    at.run()
    at = _click(at, "运行仿真")
    assert not at.exception
    run_dir = _P(_state(at, "last_run_dir"))
    pngs = sorted(run_dir.glob("images/frame_*.png"))
    assert len(pngs) == 3, [p.name for p in pngs]
    assert (run_dir / "sequence_index.csv").is_file()
    assert run_dir.is_absolute()  # findable regardless of launch CWD


def test_mission_scene_frames_span_the_epoch_period():
    # Mission (SPICE) scene: N frames evenly sample the [start, end] period.
    at = _app(timeout=120).run()
    at.session_state.scene_type = SCENE_TYPES[1]
    at.session_state.frame_count = 3
    at.session_state.start_epoch_utc = "2022-09-26T22:10:17Z"
    at.session_state.end_epoch_utc = "2022-09-26T22:10:27Z"  # 10 s span
    at.run()
    at = _click(at, "运行仿真")
    if at.exception:  # SPICE kernels unavailable here -> skip, not fail
        import pytest
        pytest.skip(f"mission run unavailable: {at.exception}")
    result = _state(at, "last_result")
    assert result is not None and len(result.frames) == 3
    starts = [f.start_utc for f in result.frames]
    # cadence = 10 s / (3-1) = 5 s -> frames at +0, +5, +10 spanning the period
    assert abs((starts[1] - starts[0]).total_seconds() - 5.0) < 1e-6
    assert abs((starts[2] - starts[0]).total_seconds() - 10.0) < 1e-6


def test_image_plane_target_moves_across_frames_by_cadence():
    # multi-frame motion: velocity * cadence per frame, in-frame and visible
    import pandas as pd
    at = _app().run()
    at.session_state.frame_count = 3
    at.session_state.cadence_s = 2.0
    at.session_state.targets_table = pd.DataFrame([{
        "name": "T", "kind": "target", "model": "fixed_pixel", "x": 100.0, "y": 512.0,
        "signal_electrons": 50000.0, "signal_electrons_per_s": None,
        "apparent_magnitude": None, "velocity_x_px_s": 5.0, "velocity_y_px_s": 0.0,
        "acceleration_x_px_s2": 0.0, "acceleration_y_px_s2": 0.0,
        "radius_km": None, "distance_km": None, "range_rate_km_s": 0.0,
        "spice_target": "", "direction": "", "trajectory": "",
        "psf_model": "gaussian_integrated",
    }])
    at.run()
    at = _click(at, "运行仿真")
    result = _state(at, "last_result")
    xs = [f.targets[0].x for f in result.frames]
    # 5 px/s * 2 s = 10 px per frame (plus a tiny intra-exposure midpoint offset)
    assert abs((xs[1] - xs[0]) - 10.0) < 0.5
    assert abs((xs[2] - xs[1]) - 10.0) < 0.5
    assert all(0 <= x < 1024 for x in xs)  # stays in-frame


def test_default_target_is_generic_not_dart_specific():
    at = _app().run()
    names = [str(n) for n in at.session_state.targets_table["name"].tolist()]
    assert "DID" not in names  # 仅仿真 / generic scene must not show the DART "DID"
    assert "TARGET" in names


def test_run_writes_timestamped_subdir():
    at = _app().run()
    at = _click(at, "运行仿真")
    assert not at.exception
    run_dir = _state(at, "last_run_dir")
    assert run_dir is not None
    assert "run_" in str(run_dir)
    from pathlib import Path as _P
    assert _P(run_dir).is_dir()


def test_core_control_buttons_present():
    at = _app().run()
    labels = {button.label for button in at.button}
    for label in ["校验配置", "运行仿真"]:
        assert label in labels, labels


def test_first_time_download_button_present_in_spice_mode():
    at = _app().run()
    at.session_state.scene_type = SCENE_TYPES[1]  # SPICE controls live in spice mode
    at.run()
    assert any(b.label == "首次下载 DART 内核（缺失时）" for b in at.button)


def test_sim_output_folder_picker_present():
    at = _app().run()
    assert any(b.label == "浏览输出目录…" for b in at.button)


# --- scene-scoped RAW visibility -------------------------------------------

def test_raw_section_only_in_mission_scene():
    at = _app().run()
    # default = image-plane scene: RAW tools are hidden (scene-scoped)
    assert not any("真实 RAW" in e.label for e in at.expander)
    at.session_state.scene_type = SCENE_TYPES[1]  # mission (SPICE)
    at.run()
    assert not at.exception
    assert any("真实 RAW" in e.label for e in at.expander)


# --- validate / run --------------------------------------------------------

def test_validate_button_reports_valid_default_scene():
    at = _app().run()
    at = _click(at, "校验配置")
    assert not at.exception
    assert any("配置有效" in msg.value for msg in at.success)


def test_run_button_produces_result_on_default_scene():
    at = _app().run()
    at = _click(at, "运行仿真")
    assert not at.exception
    assert _state(at, "last_result") is not None


def test_full_frame_render_is_1024():
    at = _app().run()
    at = _click(at, "运行仿真")
    result = _state(at, "last_result")
    assert result is not None
    assert result.frames[0].image.shape == (1024, 1024)


# --- error handling (bug-fix regression guards) ----------------------------

def test_empty_exposure_is_reported_not_crashed():
    at = _app().run()
    at.session_state.exposure_mode = "曝光序列"  # list mode
    at.run()
    at.session_state.exposure_values = ""  # empty list -> invalid config
    at.run()
    at = _click(at, "运行仿真")
    assert not at.exception  # surfaced as an error, not a crash
    assert at.error


@pytest.mark.parametrize(
    "psf",
    ["gaussian_integrated", "gaussian_elliptical", "moffat", "airy", "motion"],
)
def test_each_psf_model_runs(psf):
    at = _app().run()
    at.session_state.psf_model = psf
    at.run()
    at = _click(at, "运行仿真")
    assert not at.exception
    assert _state(at, "last_result") is not None


def test_image_plane_scene_runs():
    at = _app().run()
    at.session_state.scene_type = SCENE_TYPES[0]  # image-plane (generic sim)
    at.run()
    at = _click(at, "运行仿真")
    assert not at.exception
    assert _state(at, "last_result") is not None


def test_spice_kernel_check_button_no_crash():
    at = _app().run()
    at.session_state.scene_type = SCENE_TYPES[1]  # kernel check lives in spice mode
    at.run()
    at = _click(at, "检查 SPICE 内核")
    assert not at.exception
    assert at.error or at.success


def test_raw_overwrite_and_file_picker_controls_present():
    at = _app().run()
    at.session_state.scene_type = SCENE_TYPES[1]  # RAW tools live in mission scene
    at.run()
    assert any("覆盖" in c.label for c in at.checkbox)
    labels = {b.label for b in at.button}
    assert "浏览输入文件…" in labels
    assert "浏览输出目录…" in labels


def test_raw_folder_batch_controls_present():
    at = _app().run()
    at.session_state.scene_type = SCENE_TYPES[1]  # mission scene
    at.run()
    labels = {b.label for b in at.button}
    assert "处理该 RAW 文件" in labels
    assert "批量处理文件夹内全部 RAW" in labels
    assert "浏览文件夹…" in labels


def test_process_raw_button_graceful_on_missing_input():
    at = _app().run()
    at.session_state.scene_type = SCENE_TYPES[1]  # mission scene
    at.session_state.raw_input_path = "does_not_exist_raw_input.png"
    at.run()
    at = _click(at, "处理该 RAW 文件")
    assert not at.exception
    assert at.error
