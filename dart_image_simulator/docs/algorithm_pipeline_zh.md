# 底层算法梳理：浮点真值星图仿真管线

本文件梳理仿真核心（`dart_sim`）的底层算法，与前端无关。核心始终生成**浮点真值**，
整数/显示产品由其量化得到，绝不反过来。

## 0. 总体设计：仅两种仿真模式，其余均为共同参数

空间信息（目标在像面的位置与运动）**只由两种模式之一**产生：

1. **星历 + 姿态模式**：由探测器星历、目标星历与相机姿态文件（SPK/CK/FK/IK）几何投影
   得到目标像面位置与帧间运动（`input_mode: spice`）。
2. **像平面手动模式**：直接在像平面输入目标位置坐标与运动方向（速度/加速度），人工
   制造空间信息（`input_mode: direct`，`fixed_pixel`/`pixel_trajectory`）。

除“空间信息来源”外的一切都是**两模式共享的共同参数**：相机像幅与像元、光学（焦距/口径/
效率）、探测器与噪声/FPN、PSF、曝光与时间线、SNR 渲染判据、Gaia 星表。也就是说两种模式
只在“目标位置/运动如何确定”上不同，其余完全一致。

> 说明：配置层的 `physical`/`template`/`preset` 不是独立的场景模式，只是**提供共同参数**的
> 便捷方式（由星等算电子数 / 继承真实帧元数据 / 载入现成 YAML），可用于上述任一模式。

## 1. 浮点真值与 PSF（AI 评价用）

- 点源由解析 PSF 渲染到 `float64` 全幅：积分高斯（`erf` 像素积分）、椭圆高斯、Moffat、
  Airy、运动模糊、实测 PSF。中心为**亚像素浮点**坐标，flux 归一化。
- 三类产品：`scene_float`（电子）→ `detector_float`（DN，含噪声/FPN，未量化）→
  `raw_dn`（饱和+量化整数）。**AI 评价真值用 `scene_float`/浮点中心**，不是整数像素。
- 为什么必须浮点：见 `examples/figure_psf_float_vs_int.py`。把中心四舍五入到整数像素后，
  强度加权质心误差呈 ±0.5px 锯齿（RMS≈0.29px），而浮点真值误差≈0。整数化会抹掉
  被评价算法所依赖的亚像素信息。

## 2. SNR 渲染判据（星等 × 曝光）

- `snr.snr_budget` 在电子域计算孔径 SNR：源电子、天光、暗电流×曝光、读出方差、残余
  FPN、量化方差，按所选产品（scene/detector/raw）逐项加入。
- `snr.magnitude_exposure_grid` 给出 SNR(星等, 曝光) 网格；`limiting_magnitude` 给极限星等。
- 渲染判据：`detectable = saturated or snr ≥ 阈值(默认5)`。低于阈值的源**记录但不渲染**
  （“信噪比过低无法成像”）。目标与恒星统一适用。见 `examples/figure_starfield_pipeline.py` 面板 A。

## 3. 两种模式的实现与星表（共同输入）

- **模式 1 · 星历 + 姿态**：`geometry.project_los`（−Z 视轴）用相机姿态把目标/恒星视线
  投影到像面，逐帧逐积分子样本采样真实几何。本地 `output/spice_kernels/dart_local.tm`
  （LSK/PCK/FK/IK/SCLK + 269 日 SPK + 重建 CK `dart_2022_246_2022_269_rec_v02.bc` 与 spc CK）
  已可加载并覆盖撞击前 21:58–23:14 窗口。**与真实 DRACO 帧对比已验证**：SPK 的 Didymos 方向
  与帧头 `REL_A_*` 真值相差中位 ~5.5″；锁定跟踪帧上 SPICE 投影落点与星上目标像素 `DID_X/DID_Y`
  相差约 6.8 px（见 `examples/figure_dart_spice_overlay.py`）。离轴帧误差变大主要来自重建 CK 与
  星上实时姿态的滚转差（与 ~16.9° 滚转结论一致），非仿真器投影错误。注意 `dart_v04.tm` 为完整
  官方 MK，引用大量本地未随附的内核，预检会报缺失。
- **模式 2 · 像平面手动**：直接给定像素坐标，并以速度/加速度给出运动方向（见第 4 节），
  不依赖内核。
- **Gaia 星表（两种模式共用的背景星来源）**：`gaia.query_gaia_cone`（同步 TAP）锥形检索真实
  Gaia 星，`project_to_pixels` 以切平面投影到像面，再逐颗按第 2 节 SNR 判据决定是否渲染。
  全帧示例见 `examples/figure_gaia_fullframe.py`。

> 与真实 90 ms DART 帧的辐射/探测器响应对比（中位数、鲁棒噪声、列/行结构、>10σ 亮点数）已通过
> `examples/simulate_full_frame_90ms.py` 验证，统计相差约 1 DN 量级，详见该脚本输出。

## 4. 时序仿真、拖尾与条纹（smear）

- 时间线 `build_timeline` 按 [起始, 结束] 历元逐帧推进（`cadence = (end−start)/(N−1)`）。
  SPICE 目标因每帧历元不同而真实移动；像面目标按 `x(t)=x0+v·t+½a·t²` 移动。
- **帧内拖尾/条纹**：`integration_samples ≥ 2` 时在单次曝光内对目标位置采样并累加，
  拖尾长度 ≈ 角速度 × 曝光时间。见面板 C：1 ms→近点，100 ms→长条纹。
- 运动模糊也可由 `motion` PSF 直接给定单帧拖影核。

## 5. 曝光-噪声关系

- 光子噪声 `√(信号+暗)` 与暗电流 `dark×曝光` **随曝光减小**；读出噪声与 FPN/偏置为
  **与曝光无关的底噪**。因此曝光越短噪声越小；当传感器读出/FPN 很小时，极短曝光几乎无噪点
  （见面板 B：理想传感器曲线趋零，DART 标定传感器保留 FPN 底噪）。

## 6. 目标角尺寸：点目标 ↔ 分辨成像（接近变大）

- 仿真器按 `角半径(px) = (半径/距离)/像元角分辨率` 计算目标角尺寸（`dart_sim.extended`）。
  超过约 `RESOLVED_THRESHOLD_PX≈0.75` 像素时，渲染**限暗+相位照明的分辨圆面**
  (`render_resolved_body`) 而非点 PSF；远距离仍为点。距离来源：显式 `distance_km`，
  或 SPICE 模式下由星历得到（不额外查询）。
- **接近过程**：`range_rate_km_s`（负=接近）让距离逐帧演化，目标随距离缩小而**变大**，
  并按平方反比**变亮**；横向漂移用 `velocity_x/y_px_s`。这解决了“近撞击历元却仍是点目标”
  与“1 小时内无变化”两个问题：静止目标不会凭空运动，接近过程的主变化是变大。
  见 `examples/figure_resolved_progression.py`（120000 km 点 → 400 km 充满画面）。

## 7. 参数扫描（实验子系统）

- `dart_sim.experiments` 以一份**基线配置 × 若干扫描轴**做笛卡尔积，逐例后端仿真并汇总。
  轴为 `{name, path, values, target?}`：全局参数路径见 `GLOBAL_SWEEP_PATHS`（曝光/相机/光学/
  探测器/PSF/可观测性），逐目标参数见 `TARGET_SWEEP_PATHS`（星等/距离/距离变化率/速度等，需指定目标名）。
- 入口：`run_experiment(spec|yaml, output_dir)`、`dart-sim experiment run --config <yaml> --output-dir <dir>`、
  GUI“实验扫描”页（以当前场景为基线、选参数路径与取值、一键运行）。
- 产物：`case_summary.csv`（每例渲染/可探测/SNR/角半径等汇总）、`snr_diagnostics.csv`（逐帧逐目标真值）、
  `failed_cases.csv`、`experiment_manifest.json` 与逐例完整产物；输出目录要求为空，避免覆盖。

## 复现

```powershell
python examples/figure_psf_float_vs_int.py        # 浮点 vs 整数 PSF 质心误差
python examples/figure_starfield_pipeline.py      # SNR 热力图 / 曝光-噪声 / 时序拖尾
python examples/figure_gaia_fullframe.py          # Gaia 全帧渲染 + SNR 判据真值叠加（需联网）
python examples/figure_resolved_progression.py    # 点目标 → 分辨圆面（接近变大）
python examples/figure_dart_spice_overlay.py       # 星历+姿态投影 vs 真实 DRACO 帧（需本地内核+E:数据）
dart-sim experiment run --config configs/experiments/range_magnitude_camera_sweep.yaml `
  --output-dir output/exp_range_mag_camera   # 后端参数扫描示例
```

产物写入 `output/backend_showcase/`（图）与所选实验目录（扫描汇总）。
