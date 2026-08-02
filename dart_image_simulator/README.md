# DART 图像仿真器 (dart-sim)

天基光学图像仿真系统，以 DART/DRACO 任务为参考任务，支持点目标与扩展目标的多帧成像链路仿真。

## 核心功能

- **物理一致的天空背景**：`sky_e_per_px_s` 参数在 scene 层注入天空电子，与目标源和暗电流合并后统一进行 Poisson 采样，避免重复噪声。
- **共享信号预算**：`signal_budget.py` 模块统一图像模拟与解析 SNR 的物理公式，确保两者使用完全相同的天空、暗电流、读出噪声和孔径参数。
- **确定性模式**：`deterministic=True` 时跳过 Poisson 采样和读出噪声，输出期望值，方差为零，用于调试和 SNR 验证。
- **三层探测器产品**：`scene_float`（电子）→ `detector_float`（浮点 DN）→ `raw_dn`（量化 DN），各层单位明确。
- **运行可追溯性**：每次运行生成唯一 `run_id`，记录配置 SHA-256、各图层 SHA-256、Gaia 查询溯源，保存后自动校验文件完整性。
- **安全保存**：运行与保存分离，每次保存使用 UUID 命名的独立目录，绝不静默覆盖。
- **GUI 显示控制**：支持自动/锁定首帧/手动三种显示范围模式，实时显示 vmin/vmax。

## 快速开始

```bash
# 安装
pip install -e ".[gui]"

# 启动 GUI
streamlit run app.py

# 命令行运行
dart-sim simulate --config configs/your_config.yaml --output output/

# 运行测试
python -m pytest tests/ -v
```

## 数据流

```
scene_float (e-) ──→ [sky + source 叠加] ──→ [Poisson(源+天空+暗电流)] ──→ electrons
    ├── stochastic:  [gain + bias + FPN + read_noise] ──→ detector_float (DN) ──→ [quantize] ──→ raw_dn
    └── deterministic: [gain + bias 仅] ──→ detector_float (DN, 方差=0) ──→ [quantize] ──→ raw_dn
```

## 关键参数

| 参数 | 单位 | 默认值 | 说明 |
|------|------|--------|------|
| `sky_e_per_px_s` | e-/px/s | 0.0 | 天空背景电子率，0 时关闭 |
| `deterministic` | bool | False | 确定性模式，跳过所有随机噪声 |
| `aperture_pixels` | px | 25.0 | 测光孔径像素数 |
| `detection_mode` | - | deterministic | 检测模式：deterministic / probabilistic |
| `phase_law` | - | lambert | 相位定律：lambert / linear_mag / hg |

## 项目结构

```
dart_image_simulator/
├── app.py                    # Streamlit GUI 入口
├── dart_sim/
│   ├── signal_budget.py      # 共享信号预算（天空/暗电流/方差/SNR）
│   ├── simulator.py          # 多目标浮点图像仿真器
│   ├── detector.py           # 探测器链路（Poisson → gain → bias → noise → ADC）
│   ├── snr.py                # 解析 SNR 预算
│   ├── photometry.py         # 视星等与电子数转换
│   ├── io.py                 # FITS/PNG/CSV 写入 + run_manifest.json
│   ├── gaia.py               # Gaia 星表查询与投影
│   └── services.py           # 服务层（配置校验/仿真/保存）
├── tests/                    # 250+ 测试
├── configs/                  # YAML 配置示例
└── pyproject.toml
```

## 测试

```bash
python -m pytest tests/ -v --ignore=tests/test_streamlit_app.py
```

测试覆盖：天空背景物理一致性、Poisson 方差验证、Monte Carlo SNR 与解析 SNR 对比、固定 seed 重复性、保存哈希校验、Gaia 查询溯源、配置哈希稳定性等。

## 许可证

见 [LICENSE](LICENSE)。
