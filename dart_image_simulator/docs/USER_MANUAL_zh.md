# DART/DRACO 浮点图像仿真器使用说明书

版本：0.1.0  
日期：2026-06-11  
适用范围：小天体光学导航、小目标检测、浮点训练样本生成、相机整帧响应研究。

## 1. 软件边界与总体流程

本工具位于 `dart_image_simulator/`，与原有 ADSUNet 仿真和训练代码完全
隔离，不导入也不修改 `adsunet/dart_raw_simulator.py`、
`adsunet/tycho2_catalog.py` 和 `adsunet/build_sim_candidate_dataset.py`。

统一数据流为：

```text
YAML / Python / GUI
  -> prepare_config（模板、星表、惯性方向、SPICE 归一化）
  -> Simulator（浮点场景、PSF、曝光积分）
  -> detector（噪声、固定图样、ADC）
  -> FITS / PNG / TIFF / truth CSV / summary JSON
```

科学计算始终保留浮点坐标和浮点强度。只有用户启用 `quantize: true` 时，
探测器输出才执行 ADC 取整；FITS 仍以 float32 保存，便于训练和误差分析。

## 2. 安装与目录

```powershell
cd D:\Project\SmallTargetDetect\dart_image_simulator
python -m pip install -e ".[gui,spice]"
python -m pytest tests -q
```

主要入口：

- `dart_sim.prepare_config`：统一输入归一化；
- `dart_sim.Simulator`：多目标浮点仿真；
- `dart_sim.io.write_run`：标准化输出；
- `dart-sim`：命令行；
- `streamlit run app.py`：GUI；
- `tools/spice_preflight.py`：SPICE 内核完整性检查。

## 3. 五种输入模式

### 3.1 direct

直接输入像素坐标、轨迹和电子数，适合可控单元测试及训练集生成。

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

### 3.2 physical

输入焦距、口径、通光效率、量子效率和视星等。电子数按零等星光子通量、
口径面积和曝光时间计算。适合灵敏度与曝光设计。

### 3.3 preset

直接使用 `configs/` 中可复现 YAML。短曝光预设强调稀疏亮点；90 ms
预设强调整帧读出纹、微弱星和实际参考图像的统计形态。

### 3.4 template

从真实 FITS 继承图像尺寸和曝光等元数据。默认不复制模板像素，避免将真实
背景误当成仿真真值。

```yaml
input_mode: template
template:
  path: path/to/template.fits
```

### 3.5 spice

使用探测器/航天器星历、目标星历、安装矩阵、仪器模型和 CK 姿态。配置包括
meta-kernel、观测器、相机坐标系、惯性坐标系、光行差修正和 UTC 历元。

## 4. 相机、光学与曝光

核心单位固定如下：

| 参数 | 单位 |
|---|---|
| 焦距、口径 | m |
| 像元尺寸 | um |
| 曝光 | 配置可用 ms，内部统一 s |
| 目标位置 | pixel，允许小数 |
| 信号 | electron 或 electron/s |
| 输出科学图像 | DN，float32 |

DRACO 示例使用 1024×1024、13 um 像元、2.6283343 m 焦距和 0.20828 m
口径。`exposure_ms` 接受单值；`sequence_ms` 接受序列；`sweep_ms` 接受
显式列表或起止范围。

```yaml
exposure:
  sweep_ms: [1, 5, 20, 90]
```

多帧曝光共用相机与目标定义，随机种子按帧号递增，因此可复现且不会得到
完全相同的噪声帧。

## 5. PSF 模型

支持五类 PSF：

1. `gaussian_integrated`：对像元面积积分的圆对称高斯，推荐作为默认；
2. `gaussian_elliptical`：椭圆高斯，支持 x/y sigma 和旋转角；
3. `moffat`：适合具有长翼的成像系统；
4. `airy`：由波长、焦距、口径和像元尺寸推导尺度；
5. `motion`：曝光期间沿 dx/dy 累积的拖影高斯。

所有 PSF 都归一化为目标总电子数。目标可覆盖全局 PSF：

```yaml
psf:
  model: gaussian_integrated
  sigma_px: 1.15
targets:
  - name: moving_target
    model: fixed_pixel
    x: 400.2
    y: 500.8
    signal_electrons: 5000
    psf:
      model: motion
      sigma_px: 1.0
      motion_dx_px: 6
      motion_dy_px: 1
```

## 6. 探测器与整帧形态

探测器链依次包含光子泊松噪声、暗电流、PRNU、增益、偏置、行/列固定图样、
双读出半帧偏置、读出噪声、热像元、饱和和可选 ADC 量化。

90.003543 ms 预设针对附件 DART 帧进行了参数化校准：

| 指标 | 参考 | 仿真 |
|---|---:|---:|
| 中位数 / DN | 251 | 251 |
| 鲁棒噪声 / DN | 20.7564 | 20.7564 |
| 列中位数标准差 / DN | 12.7768 | 约 12.77 |
| 行中位数标准差 / DN | 9.3363 | 约 9.36 |
| 超过 10σ 的像素 | 22 | 22 |

这不是复制参考像素，而是以列 FPN、上下读出区域差、噪声和目标 PSF
复现相机整帧统计。短曝光预设关闭强读出结构，使图像主要保留目标亮点、
少量星与微弱噪声。

## 7. 多目标与星表

目标列表可同时包含：

- `fixed_pixel`：固定浮点坐标；
- `pixel_trajectory`：逐帧像素轨迹；
- `inertial_direction`：惯性方向加 3×3 相机安装/姿态矩阵；
- `spice`：由 SPICE 状态和 CK/FK/IK 投影。

`kind: target` 和 `kind: star` 决定真值分别写入 `targets.csv` 或
`stars.csv`。投影星表 CSV 最少需要 `name,x,y`，并建议提供
`apparent_magnitude`。

```yaml
catalog:
  mode: csv_pixel
  path: data/projected_tycho2.csv
```

无星表文件时可用固定种子的稀疏星场：

```yaml
catalog:
  mode: random_pixel
  count: 26
  magnitude_range: [8.5, 12.5]
  seed: 20260627
```

## 8. SPICE 接口

运行前先检查：

```powershell
python tools/spice_preflight.py --meta-kernel path/to/dart.tm
```

缺少任何 SPK、CK、FK、IK、SCLK、LSK、PCK 或 DSK 时，程序会列出绝对
路径并停止，不会悄悄退回虚构几何。完整配置示例：

```yaml
input_mode: spice
spice:
  meta_kernel: path/to/dart.tm
  observer: "-135"
  camera_frame: DART_DRACO
  inertial_frame: J2000
  aberration: LT+S
  epoch_utc: "2022-09-26T23:14:00"
  phase_law: lambert
targets:
  - name: DID
    model: spice
    target: "920065803"
    radius_km: 0.39
    albedo: 0.15
```

代码读取目标相对观测器状态，将惯性视线通过相机姿态变换投影到像面；若
目标给出半径和反照率但未给电子数或星等，还会利用目标至太阳几何、距离和
相位函数估算视星等。

## 9. Python、CLI 与 GUI

Python：

```python
from dart_sim import Simulator, prepare_config
from dart_sim.io import write_run

cfg = prepare_config("configs/long_exposure_90ms.yaml")
result = Simulator(cfg).run()
paths = write_run(result, "output/run_90ms")
```

CLI：

```powershell
dart-sim validate-config configs/short_exposure.yaml
dart-sim simulate --config configs/short_exposure.yaml --output-dir output/run
dart-sim inspect output/run/fits/frame_0000.fits
```

GUI：

```powershell
streamlit run app.py
```

工作台包含相机与曝光、PSF 与探测器、多目标、模板/星表/SPICE 四个页签；
可载入预设、编辑目标表、检查内核、校验配置、运行并下载 YAML 与 FITS。

## 10. 输出、查看与开源使用

标准输出：

```text
run/
|-- fits/frame_0000.fits
|-- images/frame_0000.png
|-- images/frame_0000.tiff
|-- truth/targets.csv
|-- truth/stars.csv
`-- summary.json
```

查看 FITS：

```powershell
python examples/view_fits.py output/run/fits/frame_0000.fits
```

或：

```python
from astropy.io import fits
import matplotlib.pyplot as plt

image = fits.getdata("output/run/fits/frame_0000.fits")
plt.imshow(image, cmap="gray", origin="upper")
plt.colorbar(label="DN")
plt.show()
```

注意：PNG/TIFF 使用百分位拉伸，只适合展示；训练、定量测光和误差统计应读取
FITS。发布数据集时应同时保存 YAML、随机种子、软件版本、kernel 清单与
SHA-256。项目采用 BSD-3-Clause，贡献代码需通过测试并说明坐标系和单位。
