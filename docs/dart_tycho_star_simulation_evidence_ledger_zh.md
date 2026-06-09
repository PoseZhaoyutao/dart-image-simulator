# DART/DRACO Tycho2 星图仿真证据记录

本记录用于后续论文团队写作前的证据整理，不是完整论文稿。

## 当前研究主张

面向小行星探测、飞掠、撞击等深空任务，可构建一种轻量、可配置、任务姿态/轨道可扩展的星图仿真工具。该工具在 DART/DRACO 场景中读入相机和光学系统参数、曝光时间、探测器噪声、目标像素或轨道几何，并可接入真实星表，使仿真图像同时具备：

- 浮点数级目标和星点质心真值；
- 与相机参数一致的信号电子数、DN、SNR 和 PSF；
- 可用于传统算法和学习算法公平训练/评价的 manifest；
- 可向星图识别、目标识别、目标跟踪、跨域训练和真实数据迁移扩展的统一接口。

## 已完成证据

### 1. SNR-曝光-星等热力图

命令：

```powershell
python scripts\plot_draco_snr_mag_exptime_heatmap.py --output-dir output\draco_snr_mag_exptime_heatmap --min-exposure-ms 0 --max-exposure-ms 1000 --min-mag 6 --max-mag 16
```

产物：

- `output/draco_snr_mag_exptime_heatmap/draco_snr_exposure_magnitude_heatmap.png`
- `output/draco_snr_mag_exptime_heatmap/draco_snr_exposure_magnitude_heatmap.svg`
- `output/draco_snr_mag_exptime_heatmap/draco_snr_exposure_magnitude_heatmap.pdf`
- `output/draco_snr_mag_exptime_heatmap/draco_snr_exposure_magnitude_grid.csv`

模型参数：

- aperture = 0.20828 m
- optical throughput = 0.5
- quantum efficiency = 0.5
- gain = 15 e-/DN
- read noise = 5 e-
- aperture pixels = 25

### 2. Tycho2 真实星表接入

输入星表：

- `E:/Datasets/Tycho2/I_259`

实现文件：

- `adsunet/tycho2_catalog.py`
- `adsunet/dart_raw_simulator.py`

能力：

- 解析 Tycho2 `tyc2.dat.00` 到 `tyc2.dat.19`；
- 使用 `BTmag/VTmag` 近似转换 Johnson V：`V = VT - 0.090 * (BT - VT)`；
- 使用 `pmRA/pmDE` 将 J2000 位置传播到 DART 拍摄年份；
- 使用 DART header 中 `BORERA/BOREDEC/PXMRAD/WINDOW*` 做切平面投影；
- 用 `cKDTree` 做球面邻域查询，避免每帧全表扫描；
- 将星点以积分高斯 PSF 写入图像；
- 输出 `simulated_star_manifest.csv` 保存每个星点的 RA/Dec、像素坐标、星等、SNR、电子数。

当前姿态边界：

- DART 官方 PDS/NAIF SPICE archive 提供 spacecraft orientation 相关 CK kernel；`dart_v03.tm`/`dart_v04.tm` meta-kernel 中列出覆盖终端段和撞击日的 DART CK 文件。
- 本地 `E:/Datasets/DART/spice_aux` 目前只有 FK/IK/SCLK/SPK/LSK/PCK 辅助文件，未包含 `.bc` CK；当前代码环境也尚未安装 `spiceypy`，所以本次 Tycho2 投影采用 header `BORERA/BOREDEC/PXMRAD/WINDOW*` + `roll = 0` 兜底近似。
- 后续应下载/整理完整 DART SPICE kernel 目录，并用 CK 解算每帧 DRACO 相机姿态，替换当前投影层；星表解析、光度模型、PSF 渲染和 manifest 标签层保持不变。

### 3. Tycho2-DART 小规模仿真实验

命令：

```powershell
python -m adsunet.dart_raw_simulator --output-dir output\dart_sim_did_only_tycho2_300_clean --max-frames 300 --targets DID --background-star-mode tycho2 --tycho2-dir E:\Datasets\Tycho2\I_259 --tycho2-cache-path output\tycho2_cache\tycho2_main_catalog.npz --tycho2-mag-limit 12.5 --template-background-weight 0.0 --preview-limit 12
```

结果：

- frames = 300
- DID labels = 300
- Tycho2 stars in FOV = 216
- frames with at least one Tycho2 star = 208
- mean Tycho stars/frame = 0.72
- max Tycho stars/frame = 2
- V magnitude range = 11.1248 to 11.5914
- SNR range = 0.3428 to 0.5250
- signal electrons range = 8.629 to 13.262

产物：

- `output/dart_sim_did_only_tycho2_300_clean/simulated_manifest.csv`
- `output/dart_sim_did_only_tycho2_300_clean/simulated_star_manifest.csv`
- `output/dart_sim_did_only_tycho2_300_clean/fits/`
- `output/dart_sim_did_only_tycho2_300_clean/xml/`
- `output/dart_sim_did_only_tycho2_300_clean/headers/`
- `output/dart_sim_did_only_tycho2_300_clean/preview/`

### 4. 验证

命令：

```powershell
python -m pytest tests/test_tycho2_catalog.py tests/test_dart_raw_simulator.py tests/test_raw_centroid_algorithms.py -q --basetemp output/tmp_pytest_tycho2_integrated
```

结果：

- 18 passed
- warning: `.pytest_cache` 写入权限，不影响实验产物。

## 论文应突出但仍需后续实验支撑的点

- 与 GalSim/ScopeSim 相比，本文工具不是泛天文成像库，而是面向深空小天体任务的任务级仿真器。
- 优势应定义为：配置简单、能读任务 header/姿态/轨道、能直接给出目标和星点浮点真值、能生成训练/测试 manifest、能服务检测-识别-跟踪-质心全链路评价。
- 跨域训练主张目前仍需实验：应训练仿真数据，测试真实 DART raw/cal patch，并报告域差距、仿真预训练收益、真实少样本微调收益。
- 官方图中大量微弱星点不应只用 Tycho2 解释；Tycho2 完整性约到 V~11-11.5，若要复现更暗背景星，应接入 Gaia 或加入经真实图像标定的暗星/噪声统计模型。
- 姿态建模不应写成“DART 缺少姿态文件”；官方 SPICE CK 已存在，当前限制只是本地原型尚未加载 CK。论文中应把 SPICE 姿态接入列为下一轮实验，而不是任务数据不可用。

## 下一步实验矩阵

1. 使用 Tycho2 背景重跑 DID-only 质心实验，验证真实星点干扰下的 constrained iterative PSF。
2. 下载/整理 DART 官方 CK 并接入 SPICE 姿态解算，比较 header boresight + roll 兜底投影与 CK 投影下的 Tycho2 星点位置和星图识别误差。
3. 接入 Gaia 或构建暗星统计扩展，比较 Tycho2-only、Gaia/暗星扩展、真实 raw/cal 的星点数量与 SNR 分布。
4. 训练仿真数据 ADSUNet，测试真实 DART raw/cal，报告跨域迁移误差。
5. 做星图识别：仿真星点 RA/Dec 到图像坐标匹配，评价识别率、误匹配率、定位误差。
6. 做目标识别/跟踪：DID-only、DID+DIM 两种任务分开评价。
