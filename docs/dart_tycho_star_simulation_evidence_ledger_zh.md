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

## 本轮已完成实验（2026-06-09，续作）

环境统一 `E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet python ...`。所有脚本复用既有渲染器与质心算法，不改科学模块。

### 实验 0 — 质心精度随 SNR/候选/PSF 失配退化
- 命令：`python scripts/exp0_centroid_snr_psf_sweep.py --trials 300`
- 产物：`output/exp0_centroid_snr_psf_sweep/`（`sweep_results.csv`、`fig_error_vs_snr.*`、`fig_constrained_conditions.*`、`summary.json`）
- 结果：仅读出/高 SNR/完美候选下 constrained PSF 中位 0.0010 px（复现 0.0015 px 理想角）；真实 Poisson+读出噪声把高 SNR 下限抬到 ~0.0094 px；误差随 ~1/SNR 退化，SNR≳12–15 即中位<0.1 px；SNR=5 中位 0.40 px / p95 4.1 px；Moffat 失配仅 ~1.2–1.7× 惩罚。

### 实验 9 — 终端序列跟踪稳定性
- 命令：`python scripts/exp9_tracking_analysis.py`（复用 `dart_sim_did_only_3000_clean_centroid_benchmark/raw_mask_centroid_per_frame.csv`）
- 产物：`output/exp9_tracking_analysis/`
- 结果（900 帧）：constrained PSF 中位 0.0018 px、p95 0.0096 px、97.1% 帧<1px、零丢失、相对原始候选 1353× 改进；single_gaussian_psf 中位 0.0027 px 但 57 次丢失（p95 14.7 px）——p95/丢失指标暴露隐藏失效。

### 实验 5 — SPICE 姿态：roll=0 兜底误差 + 板载-CK 一致性
- 下载 CK：`output/spice_kernels/ck/dart_2022_269_2022_269_spc_v04.bc`（撞击日 48s，11KB）、`dart_2022_246_2022_269_rec_v02.bc`（全程重建，~516MB）。
- 命令：`python scripts/exp5_spice_attitude_compare.py --max-frames 900 --ck output/spice_kernels/ck/dart_2022_246_2022_269_rec_v02.bc`
- 产物：`output/exp5_spice_attitude_compare/`
- 结果（867 帧）：板载 SOCQUAT 含约 16.9° 滚转（roll=0 丢弃之），忽略后 Tycho-2 星点错位中位 49.6 px/最大 104 px；SOCQUAT −Z 与 header 视轴偏置 0.297°（≈文档 0.3°）；板载-CK 仅差固定帧变换（roll 134.71°+视轴 0.297°，std<0.001°），即二者互相一致（终端 `DART_DRACO_TERMINAL` 切换帧约定）。
- 关键 header 字段：`ACQTM_ET`（J2000 ET）、`SOCQUATA/X/Y/Z`（cam→J2000 四元数）。

### 实验 7 — 星图识别可行性边界 + 匹配验证
- 命令：`python scripts/exp7_starid_feasibility.py`
- 产物：`output/exp7_starid_feasibility/`
- 结果：Tycho-2 在视场星点中位 SNR 0.52、SNR≥3 为 0；5 ms 单帧 SNR=5 极限星等仅 V≈8.58 → 弱星背景**曝光受限**，Gaia 亦不能单帧探测。匹配管线在 80 星/帧、20% 虚警下 100% 识别、0 误匹配。

### 实验 8 — DID+DIM 双目标可分辨性边界
- 命令：`python scripts/exp8_two_target_resolvability.py`
- 产物：`output/exp8_two_target_resolvability/`
- 结果（3000 帧，FWHM 2.71 px）：间距中位 5.05 px，DIM SNR 中位 30.9（≥11，100% 可探测），94.0% 帧可分辨；困难在 <FWHM 的 ~6% 近合并。

### 实验 4 / 4b — 跨域质心 + sim+real 联合训练（关键证据，已更正）
- **数据选择更正**：初版用 `adsunet_raw_patch_full`（较晚时段、候选误差 11.6 px 检测跟踪框、异表征）得到约 150× 域差，复核为**数据选择假象**（任务被 11.6 px 候选主导，连真训也只到 7.83 px）。
- 重建匹配真实集：`python scripts/build_real_269_candidate_patches.py` → `output/real_269_candidate_patches`（终端 269、128 px 预裁剪、候选误差 2.41 px、真实 Didymos 校验在标签 0.00 px、含时序邻帧）。
- 联合 manifest：`python scripts/exp4b_make_joint_manifest.py`（sim 2100 + real 5705）。
- 训练：sim-only（既有 `output/exp4_adsunet_sim_trained`）、real-only（`output/exp4b_adsunet_real_trained`）、joint（`output/exp4b_adsunet_joint`），均 40 epoch/shift-aug 16/RTX 5090。
- 评价：每模型 ×{sim test, real_269 test}，`evaluate_raw_centroid`；汇总 `python scripts/exp4b_joint_compare.py` → `output/exp4b_joint_comparison/`。
- 结果（network_weighted 中位，px）：sim-only 0.080/1.962；real-only 4.198/0.516；**joint 0.051/0.489**；传统 constrained-PSF 19.19\*/0.400；候选先验 2.41。
- 结论：sim→real 域差约 **25×**（非 150×）；**联合 sim+real 在两域同时最优**（仿真 0.051<0.080、真实 0.489<0.516），是“仿真数据有用”的正面证据；真实任务可学（real-only 0.52≪先验 2.41）。

### 实验 C — GalSim/ScopeSim 对比（已完成）
- 命令：`python scripts/expC_galsim_compare.py` → `output/expC_galsim_comparison/renderer_fidelity.json`。
- 背景：核心 GalSim 无 Windows 二进制（需 FFTW/Eigen 源码编译；jax-galsim 依赖核心 GalSim），本机无法安装；ScopeSim 0.11.4 已装（simcmp 环境）。
- 渲染保真：本文 erf 渲染器 vs GalSim 解析像素积分（`method='auto'`）逐像素最大差 1.1e-16（机器精度）；vs 光子打靶（`method='phot'`）逐像素 RMS 随 1/√N 收敛（1e4→3.4e-4，1e7→8.9e-6），质心一致 5e-4 px，通量守恒 1.0000。
- 能力配置：任务链评价覆盖 4/4 vs 0/4；生成 DRACO 浮点真值候选集 单命令 vs 自写脚本（+仪器包）。论文 3.9 节 + 表 5。

### 同一时刻仿真—真实对比图（已完成）
- 命令：`python scripts/fig_sim_vs_real_3d.py` → `output/paper_figures/fig_sim_vs_real_3d.png`（论文图 10）。
- 终端 269 段同一帧（stem dart_0401914836_30267_02）：仿真与真实点目标各给 2D 灰度图 + 3D 表面；均为紧致点目标叠加噪声底，真实背景纹理更强（对应残余域差）。

## 仍剩余（投稿前）
- 弱星保真（实验 6）：多帧叠加/更长有效曝光 + Gaia 或暗星统计；与真实 raw/cal 的星点数/SNR 分布 KS 对比。
- 少样本真实微调 / 进一步域对齐：把 sim-only→real 的 1.96 px 残余域差进一步压低。
- 完整双目标双质心解算（实验 8 的 ~6% 近合并）。
- 通用成像物理（剪切、像差、探测器效应）上与 GalSim/ScopeSim 的进一步对标（需 Linux 上安装核心 GalSim）。
