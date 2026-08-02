# 天基图像仿真 Space-Based Image Simulation 使用说明书（DART/DRACO 参考任务）

版本：0.3.0  
日期：2026-06-12  
软件名称：天基图像仿真（Space-Based Image Simulation）。Python 包标识 `dart_sim`，命令行 `dart-sim`。DART/DRACO 为内置参考任务，其他任务通过显式任务/仪器配置接入。  
适用范围：小天体光学导航、小目标检测、浮点训练样本生成、整帧相机响应研究和 DART/DRACO RAW 恢复。

## 第 1 页：软件定位、边界与快速开始

本工具位于独立目录 `dart_image_simulator/`，采用“共享核心 + 双管线”设计：

1. 正向仿真管线生成理想电子场景、含噪浮点探测器图和权威整数 RAW。
2. 真实 RAW 管线读取 DART/DRACO 科学产品，执行标定、条纹校正和保星去噪。
3. Python、CLI 和中文 Streamlit GUI 共用 `dart_sim.services`，不重复实现科学公式。

本工具不导入、不修改以下既有 ADSUNet 文件：

- `adsunet/dart_raw_simulator.py`
- `adsunet/tycho2_catalog.py`
- `adsunet/build_sim_candidate_dataset.py`

安装与验证：

```powershell
cd dart_image_simulator
python -m pip install -e ".[gui,spice]"
python -m pytest tests -q
```

最短仿真流程：

```powershell
dart-sim validate-config configs/short_exposure.yaml
dart-sim simulate --config configs/short_exposure.yaml --output-dir output/short
dart-sim inspect output/short/fits/raw_dn/frame_0000_raw_dn.fits
```

启动中文 GUI：

```powershell
streamlit run app.py
```

权威规则：FITS 承载科学数组；PNG/TIFF 仅为显示拉伸。`preview` 不能作为科学输入，真实 RAW 恢复结果也不能被称为物理真值。

GUI 设计：取消“预设场景”选择器与“输入模式”控件，改为**两种场景类型**——“像面坐标指定”（直接给定像素，映射到 `direct`）与“星历 + 姿态文件（SPICE）”（映射到 `spice`）；其余全部为按功能分组的相机/光学/曝光/探测器参数（相机与光学、曝光与时间线、PSF、探测器与检测、多目标与运动、星表（Gaia）、附加配置）。星表只来自 Gaia 在线查询，不使用任何预置或随机星表。曝光仅两种模式（固定曝光、曝光序列），均按 [起始, 结束] 历元逐帧推进时间，因此连续生成时 SPICE 投影目标会真实移动。相机姿态以四元数给定，默认 `(1,0,0,0)` 单位姿态（相机系与 J2000 对齐）。每次运行写入带时间戳的独立子目录（绝不覆盖历史运行）。首次下载缺失 SPICE 内核（`dart-sim fetch dart-spice`，GUI 中为“首次下载 DART 内核”按钮）；目标与恒星统一按 SNR 判定是否生成；真实 RAW 整文件夹批量处理与同文件夹顺序输出（绝不覆盖原图）；原生文件/文件夹选择窗口。

![天基图像仿真：共享核心 + 双管线架构](figures/pipeline.png)

![中文 Streamlit 工作台与仿真结果](figures/gui_workbench.png)

<!-- PAGE -->

## 第 2 页：输入模式、配置层级与路径语义

配置/CLI 层公开五种输入模式，模式只规定主要数据来源，多目标和可调曝光是所有模式的公共能力。GUI 工作台把它们收敛为两类场景：“像面坐标指定” → `direct`，“星历 + 姿态文件（SPICE）” → `spice`；`physical`、`preset`、`template` 仍可在 YAML/CLI 中使用。

| 模式 | 主要输入 | 典型用途 |
|---|---|---|
| `direct` | 像素坐标、轨迹、电子数 | 单元测试、训练样本 |
| `physical` | 星等、光学、探测器 | 灵敏度和曝光设计 |
| `preset` | 已发布 YAML | 复现实验与教学 |
| `template` | FITS 元数据 | 继承尺寸、曝光和窗口 |
| `spice` | SPK/CK/FK/IK/SCLK/LSK/PCK | 星历、姿态、安装关系 |

直接像素输入：

```yaml
input_mode: direct
dimensions: [256, 256]
exposure_ms: 5
targets:
  - name: DID
    model: fixed_pixel
    x: 128.25
    y: 130.75
    signal_electrons: 1200
```

物理光度输入：

```yaml
input_mode: physical
exposure_ms: 100
optics:
  aperture_m: 0.20828
  throughput: 0.5
  quantum_efficiency: 0.5
targets:
  - name: faint_target
    model: fixed_pixel
    x: 500.2
    y: 410.8
    apparent_magnitude: 11.0
```

模板模式只继承元数据，默认不复制模板像素：

```yaml
input_mode: template
template:
  path: data/reference.fits
```

配置按“任务 < 仪器 < 场景 < 显式覆盖”合并。每个 YAML 中的相对路径都以该 YAML 所在目录解析；内存字典含相对路径时必须提供 `base_dir`。`${PROJECT_ROOT}` 只在显式声明 `project_root` 后展开，禁止依赖进程当前目录。

推荐分层入口：

```yaml
mission_config: ../missions/dart.yaml
instrument_config: ../instruments/draco.yaml
input_mode: preset
```

<!-- PAGE -->

## 第 3 页：相机、光学、浮点光度与 SNR

内部统一单位：

- 焦距和口径：m；
- 像元尺寸：um；
- 曝光时间：s，YAML 可使用 ms；
- 信号：electron 或 electron/s；
- 像面位置：连续 pixel；
- 探测器输出：DN。

点源期望电子数为：

\[
N_e=F_0\,10^{-0.4m}\,A\,T\,QE\,t
\]

其中 \(F_0\) 为零星等光子通量，\(m\) 为视星等，\(A\) 为有效集光面积，\(T\) 为总透过率，\(QE\) 为量子效率，\(t\) 为曝光时间。

孔径测光 SNR 在电子域统一计算：

\[
\mathrm{SNR}=
\frac{N_s}{
\sqrt{N_s+n_{\rm ap}(N_{\rm sky}+N_{\rm dark}+\sigma_{\rm read}^2)
+\sigma_{\rm quant}^2+\sigma_{\rm fpn}^2}}
\]

`detection_product` 决定噪声预算：

- `scene_float`：理想光学场景；
- `detector_float`：加入暗电流、读噪声和残余固定图样；
- `raw_dn`：再加入 ADC 量化方差。

默认可见性判据为 `SNR >= 5`。当前 DRACO 配置的验证结果约为：

| 曝光 | SNR=5 极限星等 |
|---:|---:|
| 1 ms | 6.84 |
| 100 ms | 11.84 |

该结果说明可见星数必须由相机、光学、曝光和 SNR 联合决定，不能使用固定“最大星等”硬裁剪。

该判据同时作用于**背景恒星与任务目标**：无论目标来自轨道+姿态投影（`spice`/`inertial_direction`）还是直接像素+星等（`direct`），SNR 低于阈值或落在视场外的源都会被记录但不渲染，即“信噪比过低则无法生成实际点；满足判据才生成”。

生成分析产品：

```powershell
dart-sim snr plot `
  --config configs/instruments/draco.yaml `
  --output-dir output/observability
```

输出包括 `snr_grid.csv`、`snr_heatmap.png` 和 `limiting_magnitude.json`。

![星等-曝光-SNR 热力图](figures/snr_heatmap.png)

<!-- PAGE -->

## 第 4 页：PSF 函数、曝光积分与运动模糊

所有 PSF 都必须有限、非负、归一化；当核完整落在图像内时，总电子数守恒。支持：

| 模型 | 关键参数 | 用途 |
|---|---|---|
| `gaussian_integrated` | `sigma_px` | 像素积分圆高斯 |
| `gaussian_elliptical` | `sigma_x_px`、`sigma_y_px`、`angle_deg` | 像差、失焦 |
| `moffat` | `alpha_px`、`beta` | 长翼 PSF |
| `airy` | 波长、焦距、口径、像元 | 衍射尺度 |
| `measured` | FITS/NPY/PNG/TIFF 核、参考原点、像元尺度 | 实测 PSF |
| `motion` | 基础 PSF、`motion_dx_px`、`motion_dy_px` | 曝光拖影 |

椭圆高斯示例：

```yaml
psf:
  model: gaussian_elliptical
  sigma_px: 1.0
  sigma_x_px: 1.6
  sigma_y_px: 0.8
  angle_deg: 25
```

实测 PSF 示例：

```yaml
psf:
  model: measured
  measured_path: calibration/draco_psf.fits
  measured_origin_x: 16.2
  measured_origin_y: 15.8
  measured_source_pixel_scale: 0.5
  measured_target_pixel_scale: 1.0
  measured_interpolation: linear
  measured_negative_policy: clip
```

曝光内积分通过 `integration_samples` 控制。每个子样本在自己的历元查询目标位置、星表位置和相机姿态，然后加权累积，避免对快速运动目标只取曝光中点。

```yaml
timeline:
  integration_samples: 9
  integration_rule: midpoint
```

同一目标同一帧只允许一种拖影后端：逐样本渲染或轨迹核卷积，不能重复注入运动模糊。

![内置 PSF 模型对比](figures/psf_models.png)

<!-- PAGE -->

## 第 5 页：多目标、批量时间线与 SPICE

曝光有两种模式：**固定曝光**（单一曝光时间、在 [起始, 结束] 历元间生成 N 帧）与**曝光序列**（逐帧不同曝光时间，帧数 = 列表长度）。两者都按时间线逐帧推进，因此连续生成时 SPICE 投影目标会真实移动；GUI 用“起始/结束历元”给出时间范围并据此换算帧间隔 `cadence_s`：

```yaml
exposure:
  sequence_ms: [1, 5, 20, 100]
timeline:
  start_epoch_utc: "2022-09-26T23:14:00Z"
  cadence_s: 0.2
  frame_count: 4
  integration_samples: 5
```

注意：曝光内积分采样数 `integration_samples ≥ 2` 时，运动目标会在单次曝光内产生与曝光时长成正比的拖影；因此**极短曝光下拖影几乎为零**，背景星也因 SNR 过低而很少出现，只有高信噪比目标可见。

手动运动目标可给出像素轨迹：

```yaml
targets:
  - name: target_a
    model: pixel_trajectory
    trajectory:
      - [0, 100.2, 110.4]
      - [1, 101.0, 110.7]
      - [2, 102.1, 111.1]
  - name: target_b
    model: fixed_pixel
    x: 180.5
    y: 90.25
    apparent_magnitude: 9.2
```

目标像面位置来源：`fixed_pixel`/`pixel_trajectory` 为你直接给定的像素坐标（可在画面任意位置，不会自动居中）；`inertial_direction`/`spice` 由相机姿态与目标方向/轨道投影得到。真实任务中相机跟踪主目标，因此主目标接近但不一定恰在画面中心；其精确位置来自真实星历与姿态，而非固定居中。

**像面运动（姿态固定时目标移动）**：`fixed_pixel` 目标可加 `velocity_x_px_s`/`velocity_y_px_s` 与 `acceleration_x_px_s2`/`acceleration_y_px_s2`，在相机姿态保持不变时让目标沿像面按 `x(t)=x0+v·t+½a·t²` 移动。跨帧漂移以固定参考历元 `reference_epoch_utc` 计时（GUI 在“多目标与运动”页填入速度后会自动锚定到首帧历元，否则每帧都从零计时而不漂移）。GUI 默认开机即载入 DART 1024×1024 整帧场景。

```yaml
targets:
  - name: DID
    model: fixed_pixel
    x: 636.0
    y: 360.0
    signal_electrons: 30000
    velocity_x_px_s: 5.0
    velocity_y_px_s: 2.0
    reference_epoch_utc: 2022-09-26T23:14:00Z
```

SPICE 模式按每一帧和每个曝光子样本读取探测器星历、目标星历、安装矩阵和 CK 姿态。多个 SPICE 目标可以与手动目标共存：

```yaml
input_mode: spice
spice:
  meta_kernel: ${PROJECT_ROOT}/output/spice_kernels/dart_v04.tm
  observer: "-135"
  camera_frame: DART_DRACO
  inertial_frame: J2000
  aberration: LT+S
targets:
  - name: didymos
    model: spice
    target: "920065803"
  - name: dimorphos
    model: spice
    target: "120065803"
  - name: calibration_point
    model: fixed_pixel
    x: 512
    y: 512
```

运行前必须预检：

```powershell
python tools/spice_preflight.py `
  --meta-kernel D:\Project\SmallTargetDetect\output\spice_kernels\dart_v04.tm
```

`SPICE-E002` 表示 meta-kernel 引用的外部 kernel 缺失。程序列出每个最终绝对路径，不会静默使用固定姿态或虚构星历。DART 之外的任务必须修改自己的任务文件、NAIF ID、frame chain、历元和内核清单。

若本地缺少 SPICE 内核，可执行首次下载，自动获取最小 DART 内核集并生成本地 meta-kernel：

```powershell
dart-sim fetch dart-spice --dest output/spice_kernels
```

GUI 中对应“首次下载 DART 内核（缺失时）”按钮；下载完成后会自动填入本地 meta-kernel 路径。大型行星历和重建 CK 不随包发布，按需获取。

<!-- PAGE -->

## 第 6 页：Tycho-2 星表、历元传播与可见星筛选

完整 Tycho-2 数据不随开源仓库发布，由用户在本地构建只读 SQLite 缓存：

```powershell
dart-sim catalog build `
  --source-root E:\Datasets\Tycho2\I_259 `
  --pattern "tyc2.dat.[0-9][0-9]" `
  --output output/catalogs/tycho2.sqlite
```

导出亮度子表：

```powershell
dart-sim catalog subset `
  --cache output/catalogs/tycho2.sqlite `
  --max-mag 13 `
  --output output/catalogs/tycho2_mag13.csv
```

星表处理顺序固定为：

1. 从 J2000 按自行传播到当前帧历元；
2. 在惯性系进行视场粗筛；
3. 通过当前相机姿态投影连续像素坐标；
4. 从星等计算期望电子数；
5. 使用共享 SNR 模型判定可见性；
6. 仅渲染 `detectable=true` 的恒星。

每一帧的恒星表至少记录：

- catalog ID；
- 当前历元 RA/Dec；
- 原始和转换后星等；
- 连续像素坐标；
- 期望电子数、SNR 和饱和状态；
- 是否进入视场、是否渲染、拒绝原因。

短曝光毫秒级图像通常只保留目标亮点、少量高 SNR 恒星和微弱噪声；约 100 ms 时，更多弱星跨过阈值，整帧结构接近附件类 DART 图像。这个变化来自曝光和光学参数，不是人为改变随机星数量。

**本工具不生成随机杂散星**：星点严格来自星表。配置/CLI 层支持投影像素 CSV（`catalog.mode: csv_pixel`）与本地 Tycho-2 缓存；**GUI 工作台只通过 Gaia 在线查询获取星表，不使用任何预置或随机星表**。是否成像一律由统一 SNR 模型判定。

**Gaia 星表导入（GUI 唯一星表来源）**：在“星表（Gaia）”页填入视场中心 RA/Dec、锥半径和 G 星等上限，程序通过 `astroquery.gaia`（同步 TAP 查询）检索真实 Gaia 星，并按当前相机几何（像元/焦距决定的角分辨率）以切平面投影到像面，生成 `csv_pixel` 星表；“清除星表（无星）”可恢复到无星。命令行对应 `dart-sim catalog gaia --ra ... --dec ... --output gaia.csv`。投影后的星点是否成像仍由统一 SNR 模型判定。astroquery 需与启动 Streamlit 的解释器在同一环境（`pip install -e ".[gui]"`）。

![仿真星图示例：预置投影星表 + 按 SNR 判定的目标](figures/starmap_example.png)

缓存元数据包含源文件 SHA-256、解析器版本、BT/VT 转换版本、记录数和科学哈希，以便复现和重新构建。

<!-- PAGE -->

## 第 7 页：浮点仿真产品、FITS、标准图像与查看方法

每帧产生三个分层科学产品：

| 产品 | 类型与单位 | 含义 |
|---|---|---|
| `scene_float` | float32 FITS，electron | 理想光学电子场景 |
| `detector_float` | float32 FITS，DN | 含随机探测器效应，未量化 |
| `raw_dn` | 整数 FITS，DN | 饱和、ADC 裁剪和量化后的权威 RAW |

目录结构：

```text
run/
|-- fits/
|   |-- scene_float/frame_0000_scene_float.fits
|   |-- detector_float/frame_0000_detector_float.fits
|   |-- raw_dn/frame_0000_raw_dn.fits
|   |-- scene_float_cube.fits
|   |-- detector_float_cube.fits
|   `-- raw_dn_cube.fits
|-- images/frame_0000.png
|-- images/frame_0000.tiff
|-- truth/targets.csv
|-- truth/stars.csv
|-- sequence_index.csv
`-- summary.json
```

PNG 和 TIFF 都是显示拉伸，不是权威 `raw_dn`。查看 FITS：

```powershell
python examples/view_fits.py `
  output/run/fits/detector_float/frame_0000_detector_float.fits
```

Python 示例：

```python
from astropy.io import fits
import matplotlib.pyplot as plt
import numpy as np

path = "output/run/fits/scene_float/frame_0000_scene_float.fits"
image = fits.getdata(path).astype(np.float32)
lo, hi = np.percentile(image[np.isfinite(image)], [1, 99.9])
plt.imshow(image, cmap="gray", origin="upper", vmin=lo, vmax=hi)
plt.colorbar(label="electron")
plt.show()
```

浮点训练应读取 `scene_float` 或 `detector_float`，并明确记录训练任务使用的产品角色。需要模拟相机 ADC 时使用 `raw_dn`。

![分层科学产品：scene_float / detector_float / raw_dn](figures/detector_products.png)

<!-- PAGE -->

## 第 8 页：Python API、CLI、GUI 与批量运行

推荐 Python 服务接口：

```python
from dart_sim.services import simulate, write_products

service = simulate(
    "configs/scenes/dart_manual_multi_target.yaml",
)
result = service.data["result"]
paths = write_products(result, "output/manual_sequence").data["paths"]
print(service.data["config_hash"])
print(paths["sequence_index"])
```

完整 CLI 命令树：

```text
validate-config
catalog build
catalog subset
catalog gaia
snr plot
simulate
raw process
raw process-folder
fetch dart-spice
inspect
gui
```

批量仿真：

```powershell
dart-sim simulate `
  --config configs/scenes/dart_manual_multi_target.yaml `
  --output-dir output/manual_batch
```

启动 GUI：

```powershell
dart-sim gui --port 8501
# 或
streamlit run app.py
```

中文工作台按功能分组，避免混淆：

1. 侧栏“场景类型”二选一（像面坐标指定 / 星历 + 姿态文件 SPICE）、任务能力、输出目录、校验与运行；
2. 相机与光学（像幅、像元、焦距、口径、效率）；
3. 曝光与时间线（固定曝光/曝光序列两种模式、起止历元、积分采样）；
4. PSF；探测器与检测（噪声、检测产品、SNR 阈值）；
5. 多目标与运动表（像素坐标、速度/加速度，或 SPICE/方向投影）；
6. 星表（Gaia）：仅 Gaia 在线查询；
7. 附加配置：相机姿态四元数、模板 FITS、SPICE 内核预检与首次下载；
8. 仿真结果（可逐帧查看）、带时间戳的独立输出目录、FITS 下载与 YAML 导出；
9. DART 任务专属的真实 RAW 页。

GUI 的 YAML 可交给 CLI 复现。命令行会写出 `normalized_config.json` 和 `run_provenance.json`，用于记录配置哈希和产品角色。

<!-- PAGE -->

## 第 9 页：真实 DART RAW 标定与保星去噪

真实 RAW 页只在任务能力包含 `real_raw=true` 时显示。输入必须是权威 DART FITS，或具有同名科学 FITS 的 PDS 浏览 PNG。普通拉伸 PNG 会被 `RAW-E002` 拒绝。

一键命令：

```powershell
dart-sim raw process `
  --input E:\Datasets\DART\data_dracoraw\approach\2022\240\dart_0399345229_14197_02_raw.png `
  --preset standard `
  --output-dir output/dart_raw_restored
```

不覆盖原图、同文件夹顺序输出与整文件夹批处理：单文件处理默认把结果写入输入所在文件夹的 `processed/<文件名>/` 子目录，**原始图像绝不被修改**；重复处理按文件名形成独立子目录顺序累积。批量处理整个文件夹内的全部 RAW：

```powershell
dart-sim raw process-folder --input-dir E:\Datasets\DART\data_dracoraw\approach\2022\240
```

默认输出为该文件夹下的 `processed/` 子目录，每个输入文件一个子目录。GUI 真实 RAW 页提供“浏览输入文件 / 输出目录 / 文件夹”原生选择窗口，以及“批量处理文件夹内全部 RAW”按钮。

也可运行示例：

```powershell
python examples/process_dart_raw.py `
  --mission dart `
  --input E:\Datasets\DART\data_dracoraw\approach\2022\240\dart_0399345229_14197_02_raw.png `
  --output-dir output/dart_raw_restored
```

当输入上述 PNG 时，程序自动使用同名 FITS。该科学产品曝光为 `90.003543 ms`。当前标准档真实样例：

| 指标 | 数值 |
|---|---:|
| 输入稳健噪声 | 20.7564 DN |
| 半帧列纹和行偏置校正后 | 约 1.48 DN |
| 保星去噪估计 | 约 0.69 DN |

可选标定顺序为：

\[
I_{\rm cal}=\frac{I_{\rm raw}-B-Dt}{F}
\]

其中 \(B\) 为偏置，\(D\) 为每秒暗场，\(F\) 为平场。坏点由有效掩膜标记，并用局部中位数填补显示值。

输出全部位于 `estimates/`：

```text
estimates/
|-- calibrated_raw.fits
|-- denoised_estimate.fits
|-- residual.fits
|-- valid_mask.fits
|-- quality_report.json
|-- provenance.json
`-- denoised_estimate.png
```

FITS 明确写入 `PRODUCT_ROLE=estimate`、`TRUTHAVL=F`；JSON 写入 `truth_available=false`。它是“无噪声估计”，不是物理无噪声真值。

![真实 DART RAW 的保星去噪估计](figures/raw_denoised.png)

<!-- PAGE -->

## 第 10 页：训练清单、设计规格、故障排查与开源规范

### ADSUNet 兼容训练清单

建议数据清单至少包含：

```csv
image_path,product_role,target_truth,star_truth,valid_mask,label_role,truth_available
fits/detector_float/frame_0000_detector_float.fits,detector_float,truth/targets.csv,truth/stars.csv,,simulation_truth,true
```

规则：

- `scene_float` 可用于理想浮点训练；
- `detector_float` 可用于含噪浮点训练；
- `raw_dn` 用于量化 RAW 任务；
- `denoised_estimate` 只能作为恢复估计；
- preview 不能作为科学输入或训练真值；
- 恢复估计不能作为默认训练真值；
- 若研究明确允许使用恢复估计，必须标注 `label_role=restoration_estimate` 和 `truth_available=false`。

### 设计规格摘要

1. 配置来源、最终路径、随机种子、版本和输入哈希均进入溯源。
2. 手动、RA/Dec、SPICE 目标共享同一时间线和曝光积分。
3. 星表可见性、极限星等、GUI 数值和实际渲染共用一个 SNR 实现。
4. 理想真值、浮点探测器图、整数 RAW、显示图和真实恢复估计严格分层。
5. SPICE 缺核、frame chain 或历元覆盖不足时显式失败。
6. 完整 Tycho-2 和任务 kernel 由用户本地准备，不进入开源仓库。

规范工程源见：

`docs/superpowers/specs/2026-06-11-dart-simulator-observability-raw-pipelines-design.md`

### 常见错误

| 代码/现象 | 原因 | 处理 |
|---|---|---|
| `CFG-E002` | 内存配置相对路径无基准 | 传入 `base_dir` |
| `SPICE-E001` | meta-kernel 不存在 | 检查最终绝对路径 |
| `SPICE-E002` | 引用 kernel 缺失 | 补齐预检列出的文件 |
| `RAW-E001` | 当前任务无真实 RAW 能力 | 使用 DART 任务配置 |
| `RAW-E002` | PNG 非权威 DN 或元数据不足 | 使用科学 FITS |

发布前执行：

```powershell
python -m pytest dart_image_simulator/tests -q
powershell -ExecutionPolicy Bypass -File `
  dart_image_simulator/tools/run_gui_smoke.ps1 `
  -Port 8517 `
  -OutputDir output/dart_image_simulator_examples/gui_validation
```

项目采用 BSD-3-Clause。新增 PSF、任务或 RAW 处理器必须包含公共 API 文档、单位说明、确定性测试、错误诊断、样例配置和可复现输出。
