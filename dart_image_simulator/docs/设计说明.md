# DART 仿真器观测能力与 RAW 双管线扩展设计

日期：2026-06-11

状态：已完成用户分节确认与五轮书面规格复核

## 1. 目的与范围

本设计扩展 `dart_image_simulator/`，使其成为可独立开源、可教学复现的
DART/DRACO 图像仿真与真实 RAW 处理工具。扩展重点包括：

- 修复 SPICE 配置相对路径依赖启动目录的问题；
- 支持手动、SPICE 及混合来源的多目标单帧和时序仿真；
- 用统一相机、光学和曝光模型计算星等、电子数、SNR 与可见恒星；
- 提供 Tycho-2 本地缓存构建器和可发布的 DART 示例子星表；
- 严格区分理想浮点真值、含噪探测器图、量化 RAW 和显示预览；
- 为配置了真实图像能力的任务提供 DART RAW 校正与保星去噪；
- 通过同一服务层向中文 Streamlit GUI、CLI 和 Python API 提供能力；
- 更新约 10 页中文说明书，包含公式、接口、示例和故障排查。

本设计是
`docs/superpowers/specs/2026-06-10-dart-image-simulator-design.md`
的增量规格。原规格未被本设计明确替代的约束继续有效。

## 2. 边界与非目标

### 2.1 代码边界

以下现有 ADSUNet 文件仅作为算法与参数来源，不得修改，也不得被新包导入：

- `adsunet/dart_raw_simulator.py`
- `adsunet/tycho2_catalog.py`
- `adsunet/build_sim_candidate_dataset.py`

所有科学实现均限制在独立的 `dart_image_simulator/` 包中。允许写入范围为：

- `dart_image_simulator/**`；
- `docs/superpowers/specs/**` 和后续对应计划文档；
- 仓库级 `.github/workflows/**`，仅用于该独立包的 CI；
- `CLAUDE.md`，仅追加经验证的共享记忆。

必要的参考算法应重构为独立实现，并注明公式来源和单位。不得修改其他科学模块。

受保护文件基准 SHA-256：

- `adsunet/dart_raw_simulator.py`：
  `D6CD2EA41D7A586116F0B0F4801114A61BB1F1C17F90CD305542B0D9590344C1`
- `adsunet/tycho2_catalog.py`：
  `7AEB0FA9EB9158DFEFDCEE041AC5533B17C1432725F39FFF2BB01721B2BF7DE4`
- `adsunet/build_sim_candidate_dataset.py`：
  `21062219497AFB162306FE212F179F5B05828A986A6F6DF4977C879091AF0256`

### 2.2 数据边界

- 不在开源仓库提交完整 Tycho-2 原始数据或大型缓存。
- 不在开源仓库提交完整 DART SPICE 任务核树。
- 不把真实 RAW 去噪结果称为物理真值。
- 不在 SPICE 核缺失或覆盖不足时静默使用固定姿态或虚构星历。
- 不通过手工固定星等上限来决定可见星；可见性必须来自统一光度与 SNR 模型。

### 2.3 本期非目标

- 不实现在线星表或 SPICE 核自动下载服务。
- 不建立通用插件式工作流图。
- 不训练新的深度去噪网络。
- 不保证所有航天任务开箱即用；非 DART 任务通过明确任务配置接入。

## 3. 总体架构

采用“共享核心 + 双科学管线”：

```text
                         +-----------------------+
                         | 任务、仪器、场景配置  |
                         +-----------+-----------+
                                     |
             +-----------------------+-----------------------+
             |                                               |
  +----------v-----------+                        +----------v-----------+
  | 正向成像仿真管线     |                        | 真实 RAW 恢复管线    |
  | 星表/目标/SPICE/PSF  |                        | 标定/条纹/背景/去噪  |
  +----------+-----------+                        +----------+-----------+
             |                                               |
             +-----------------------+-----------------------+
                                     |
                 +-------------------v-------------------+
                 | FITS I/O、产品清单、可视化、质量统计 |
                 +-------------------+-------------------+
                                     |
                  +------------------+------------------+
                  | Python API | CLI | 中文 Streamlit  |
                  +-------------------------------------+
```

共享核心负责：

- 配置模型、路径解析和任务能力声明；
- 相机、光学、光度与 SNR；
- PSF 和曝光积分；
- FITS、标准图像、表格和溯源信息；
- 中文错误、预检和输出产品命名。

正向仿真与真实 RAW 恢复分别建模、分别测试，不以模式分支混入同一个大型处理器。

## 4. 配置分层与路径规则

### 4.1 配置层次

建议配置结构：

```text
dart_image_simulator/configs/
|-- missions/
|   `-- dart.yaml
|-- instruments/
|   `-- draco.yaml
|-- scenes/
|   |-- dart_manual_multi_target.yaml
|   |-- dart_spice_sequence.yaml
|   `-- dart_mixed_sequence.yaml
`-- catalogs/
    `-- dart_tycho2_subset.yaml
```

- 任务配置：NAIF ID、坐标系、SPICE 根目录、目标别名和任务能力。
- 仪器配置：口径、焦距、像元、透过率、QE、增益、噪声、位深及 PSF。
- 场景配置：观测历元、曝光、帧间隔、时长、目标列表、星表和输出。
- 星表配置：缓存位置、历元、自行字段、通带转换和筛选策略。

配置合并顺序为：

```text
内置模式默认值 < 任务配置 < 仪器配置 < 场景配置 < CLI/GUI 显式覆盖
```

最终归一化配置必须写入每次运行目录。

### 4.2 路径语义

所有配置文件中的普通相对资源路径均相对于**声明该字段的配置文件所在目录**
解析，而不是相对于 Python、CLI 或 Streamlit 的当前工作目录。配置合并前，
每层先依据自己的来源目录完成路径规范化，因此被引用配置中的路径不会错误地改用
顶层场景配置目录。

为引用仓库中不位于配置目录树下的开发数据，允许显式根标记：

```yaml
project_root: ../../..
spice:
  meta_kernel: "${PROJECT_ROOT}/output/spice_kernels/dart_v04.tm"
```

`project_root` 本身相对于声明它的配置文件目录解析；`${PROJECT_ROOT}` 仅在配置
加载器中展开。已安装的开源包配置不得依赖仓库根，必须使用包内路径、绝对路径或
用户显式数据根。禁止隐式搜索父目录猜测项目根。

内存字典必须携带来源信息，使用以下任一机制：

- `ConfigSource(data, base_dir, source_name)`；
- 或加载阶段先将路径规范化为绝对路径，再传入服务层。

不允许将无来源字典默认绑定到 `Path.cwd()`。若调用方直接传入包含相对路径的
无来源字典，应返回稳定配置错误，要求提供 `base_dir`。

这条规则修复以下错误：

```text
[Errno 2] No such file or directory:
D:\Project\output\spice_kernels\dart_v04.tm
```

对应 DART 任务配置使用 `${PROJECT_ROOT}` 后，正确解析应指向：

```text
D:\Project\SmallTargetDetect\output\spice_kernels\dart_v04.tm
```

修复路径后，预检仍须继续检查 meta-kernel 引用的每个任务核。当前本地任务核树
不完整时，运行必须列出缺失核，不得把“meta-kernel 文件存在”等同于“SPICE
场景可运行”。

SPICE 加载器不得依赖进程工作目录解释 meta-kernel 内部路径。预检应解析
`PATH_SYMBOLS`、`PATH_VALUES` 和 `KERNELS_TO_LOAD`，以 meta-kernel 所在目录
为基准生成绝对路径清单；实际加载使用临时生成的绝对路径 meta-kernel，运行结束
后清理。原始任务核文件保持只读。无法安全解析的 meta-kernel 返回
`SPICE-E003`，不得退回 `chdir` 方式。

## 5. 输入与多目标模型

### 5.1 正向仿真输入

系统支持三种目标来源，且可在同一场景混合：

1. `manual_pixel`：给定浮点像素位置和像面运动模型。
2. `manual_sky`：给定 RA/Dec、参考历元和天球运动模型。
3. `spice`：给定目标 NAIF ID，由 SPICE 获取星历和相机姿态。

多目标是场景的基本能力，而不是独立模式。目标数量不由 API 固定限制。

场景级几何契约独立于目标列表，至少包含 observer、惯性参考系、相机 frame、
姿态来源、像面约定和像差改正。目标只声明自己的来源及光度，不得自行改变场景
observer 或相机 frame。

统一目标记录至少包含：

```yaml
name: dimorphos
enabled: true
source: spice
naif_id: "120065803"
reference_epoch_utc: "2022-09-26T23:14:00"
photometry:
  mode: reflected_sphere
  radius_m: 80.0
  geometric_albedo: 0.15
psf_override: null
on_geometry_error: fail_run
```

手动目标可使用：

- 初始像素或 RA/Dec；
- 参考历元；
- 速度和可选加速度；
- 固定星等、电子率或随时间变化的亮度模型；
- 全局 PSF 或逐目标 PSF。

SPICE 目标可使用多个 NAIF ID。每个目标独立输出位置、距离、距离率、相位角、
电子数、SNR、视场状态和错误状态。

### 5.2 几何错误策略

逐目标支持：

- `fail_frame`：终止当前帧并按任务策略决定是否继续后续帧；
- `fail_run`：终止整个任务；
- `skip_target`：记录错误并跳过该目标；
- `mark_invalid`：输出 `valid=false`、空几何字段和错误代码，不渲染且不称为真值。

默认值为 `fail_run`。策略必须写入运行溯源信息。批量任务还需声明
`on_frame_error: continue|fail_run`，避免 `fail_frame` 行为含糊。

### 5.3 真实 RAW 输入

真实 RAW 管线接受：

- DART 原始 PNG 或 FITS；
- 可选偏置、暗场、平场和坏点表；
- 任务声明的窗口、方向、位深、无效值及标定参数。

原始输入只读保存，不被覆盖。

PNG 只有在任务配置声明其为**无损原始 DN 容器**，并给出位深、DN 映射、窗口、
方向和标定元数据来源时才允许进入 RAW 管线。普通 8/16 位显示拉伸 PNG、缺少
映射元数据的 PNG 和本工具生成的 `preview` 必须以 `RAW-E002` 拒绝。FITS 同样
需要通过 `BUNIT`、位深、窗口及任务头关键字校验。

## 6. 时间轴与批量生成

### 6.1 统一时间定义

配置使用：

- `start_epoch_utc`：首帧曝光开始时刻；
- `duration_s` 或 `frame_count`；
- `exposure_s`、曝光序列或曝光扫描；
- `cadence_s`：相邻帧曝光开始时刻间隔；
- `integration_samples`：曝光内姿态和位置采样数。

每帧记录曝光开始、曝光中点和曝光结束时刻。SPICE 几何、手动运动和星表自行
传播使用同一时间轴。

第 \(i\) 帧曝光开始时刻定义为
\(t_i=t_0+i\,cadence_s\)，曝光结束为 \(t_i+exposure_i\)。`duration_s`
定义为从首帧曝光开始到所有帧中最晚曝光结束的总观测跨度：

\[
duration_s=\max_i(i\,cadence_s+exposure_i)
\]

若同时给出 `duration_s` 和 `frame_count`，必须在 1 微秒容差内满足该公式。
若仅给 duration，则只生成曝光结束不晚于 `t_0+duration_s` 的完整帧。默认禁止
曝光重叠，即 `exposure_i <= cadence_s`；只有显式
`allow_overlapping_exposures: true` 时允许重叠。

曝光扫描默认在同一个参考历元重复同一场景，每个曝光值是独立试验，不推进
cadence。若用户需要随时间推进且逐帧曝光不同，应使用 `exposure_sequence_s`。

### 6.2 曝光积分

曝光期间在子区间中点采样目标位置、星点位置和相机姿态，默认使用等权矩形积分；
可选梯形积分必须包含端点并记录权重。所有权重之和为 1。由此形成：

- 目标线性或非线性运动拖尾；
- 相机姿态变化造成的全场星点拖尾；
- 曝光变化引起的信号、背景、暗电流和饱和变化。

允许固定曝光、逐帧曝光序列和曝光扫描，例如：

```yaml
exposure_sweep_ms: [1, 5, 10, 50, 100]
```

毫秒级或约 100 ms 时显示多少恒星，不由预设数量控制，而由光度、投影和 SNR
共同决定。

运动拖尾只允许两种互斥后端：

- `sampled_render`：逐时间样本渲染基础 PSF 后加权累加；
- `trajectory_kernel`：静态基础 PSF 与已归一化轨迹核卷积。

同一源同一帧不得同时使用两种后端。

### 6.3 可复现性

每个任务记录：

- 全局随机种子；
- 每帧派生种子；
- 归一化配置；
- 包版本、Git 提交和依赖版本；
- 输入文件校验值。

同一配置、数据和版本应生成数值一致或在声明容差内一致的结果。

## 7. 光度、SNR 与可见星

### 7.1 电子数模型

点源电子数统一为：

\[
N_e = F_0 10^{-0.4m} A T QE\,t
\]

其中：

- \(F_0\)：指定通带零星等光子通量，单位为
  photons m\(^{-2}\) s\(^{-1}\)；
- \(m\)：与仪器通带兼容的视星等；
- \(A\)：有效集光面积；
- \(T\)：总光学透过率；
- \(QE\)：有效量子效率；
- \(t\)：曝光时间。

支持光谱响应表时，应对光谱、透过率和 QE 进行统一波长网格积分。所有单位必须
显式记录。

### 7.2 SNR 模型

默认孔径测光 SNR：

\[
\mathrm{SNR} =
\frac{N_s}{
\sqrt{
N_s+
n_{\mathrm{ap}}(N_{\mathrm{sky}}+N_{\mathrm{dark}})
+n_{\mathrm{ap}}\sigma_{\mathrm{read}}^2+
\sigma_{\mathrm{quant}}^2+
\sigma_{\mathrm{fpn}}^2
}}
\]

定义：

- \(N_{s,total}\)：曝光内该源的总期望电子数；
- \(EE\)：所选孔径内 PSF 包围能量比例；
- \(N_s=EE\,N_{s,total}\)：孔径内源电子数；
- \(N_{\mathrm{sky}}\)、\(N_{\mathrm{dark}}\)：每像素期望电子数；
- \(\sigma_{\mathrm{read}}\)：每像素读噪声标准差，单位 e-；
- \(\sigma_{\mathrm{quant,ap}}^2\)：孔径总量化方差，单位 e-\(^2\)；
- \(\sigma_{\mathrm{fpn,ap}}^2\)：仅在统计模型中启用的孔径总 FPN 方差。

\(n_{\mathrm{ap}}\) 由 PSF 与测光孔径设置确定。公式中的所有量统一在电子域。
分析 SNR 只计算**期望信号与期望方差**，不抽样随机噪声。探测器管线仅在生成
`detector_float`/`raw_dn` 时对每种随机效应采样一次。检测 SNR 根据所选检测
产品选择噪声预算：

- `scene_float`：只含源与光学背景的光子统计期望；
- `detector_float`：增加暗电流、读噪声和标定后残余 PRNU/FPN 的统计模型；
- `raw_dn`：再增加 ADC 量化方差，均匀量化近似为每像素 \(q^2/12\)。

配置字段 `detection_product` 的允许值为上述三种产品，默认
`detector_float`。可见星判定、极限星等、SNR 图、GUI 数值和实际渲染筛选必须
共用该字段，不得各自使用隐式默认值。

量化在图像链中只执行一次，但其**预期方差**仍可进入 `raw_dn` 的分析 SNR，这不
属于重复注入。确定性行列 FPN 不得近似成独立白噪声；只有仪器配置给出标定后残余
RMS 或协方差模型时才进入 SNR。PRNU 使用源强相关的残余比例模型，并与已显式
渲染的固定 PRNU 图分开命名和记录。

若 ADC 步长为 \(q_{DN}\) DN，增益为 \(g\) e-/DN，则
\(q_e=q_{DN}g\)。对未饱和且像素量化误差近似独立的孔径，
\(\sigma_{\mathrm{quant,ap}}^2=n_{\mathrm{ap}}q_e^2/12\)。包含饱和像素的源标记
`snr_valid=false`，不得继续使用线性 SNR 近似。若其未饱和期望信号已超过
检测阈值且预计在 `raw_dn` 饱和，则仍判定为可检测并渲染，同时记录
`detectable=true`、`saturated=true`、`snr_valid=false`；饱和标记优先于
`SNR >= 5` 的普通分支。

### 7.3 星表构建与传播

提供：

- Tycho-2 固定宽度文件解析；
- BT/VT 到近似 Johnson V 的可追溯转换；
- J2000 到观测历元的自行传播；
- ICRS 到探测器连续坐标投影；
- 本地压缩缓存和轻量 DART 示例子星表导出。

完整缓存由用户本地构建。缓存元数据必须包含 Tycho-2 数据版本、原始文件哈希、
解析器模式版本、BT/VT 转换公式版本、创建时间和记录数。任一关键元数据不匹配时
缓存失效并重建；构建使用临时文件和原子替换，避免中断后留下半成品。

开源包只在完成再分发核查后附带小型 DART 示例子星表。其清单固定记录数据版本、
权威来源 URL、引用、许可依据、观测历元、视场/星等裁剪规则和文件 SHA-256。
若再分发依据不能确认，则发布生成脚本和测试用合成星表，不提交真实子星表。

### 7.4 可见星筛选

处理顺序固定为：

1. 历元传播；
2. 视场粗筛；
3. 连续像面投影；
4. 电子数计算；
5. SNR 计算；
6. 可见性判定；
7. PSF 渲染。

默认确定性阈值为 `SNR >= 5`。可选概率检测模式根据检测概率曲线保留临界弱星，
但必须记录所用模型和随机种子。

每帧输出星表至少含：

- catalog ID；
- RA/Dec 和观测历元；
- 原始及转换后星等；
- 连续像素坐标；
- 预计电子数和 SNR；
- 是否在视场、是否渲染及未渲染原因。

### 7.5 SNR 分析产品

提供：

- 星等—曝光—SNR 网格 CSV；
- SNR 热力图；
- SNR=3、5、10 等值线；
- 给定相机和曝光下的极限星等；
- 曝光与可见恒星数量曲线；
- 仿真图和星表位置叠加图。

GUI、CLI、星表工具和仿真器必须调用同一光度与 SNR 实现。

## 8. PSF 与探测器产品

### 8.1 PSF 接口

内置模型：

- 像素积分圆高斯；
- 旋转椭圆高斯；
- Moffat；
- 光学参数驱动的 Airy；
- 实测 FITS/NPY/图像核；
- 随像面位置变化的插值 PSF；
- 基础 PSF 与曝光轨迹卷积的运动拖尾 PSF。

PSF 核必须非负、有限、归一化，并在支撑区完全位于图像内时满足能量守恒。
截边损失应在真值表中记录。每个目标可继承全局 PSF 或显式覆盖。

实测核必须分别声明“核参考原点”和原始像元尺度，并记录其通量质心相对参考原点
的偏移；二者不要求相同。重采样到探测器尺度时采用通量守恒插值；
负值默认裁剪为零后重新归一化，也可配置为报错。空间变化 PSF 在标定节点间对
归一化核插值，再执行非负检查和重新归一化。核全零、中心缺失或像元尺度无效时
拒绝运行。

### 8.2 正向仿真产品

本增量规格将基础规格中的 `science_float` 与 `raw_like` 明确迁移为更细的产品：

| 基础规格名称 | 新名称 | 兼容策略 |
|---|---|---|
| `science_float` | `detector_float` | 读取旧文件时接受；新写出只使用新名称 |
| `raw_like` | `raw_dn` | 读取旧文件时接受；新写出只使用新名称 |
| 无 | `scene_float` | 新增理想电子域真值 |

在一个次要版本周期内，Python 结果对象提供只读弃用属性
`science_float -> detector_float` 和 `raw_like -> raw_dn`，访问时发出
`DeprecationWarning`。文件名和 FITS `PRODTYPE` 不写旧名称。

每帧至少产生以下逻辑产品：

| 产品 | 数据类型 | 含义 |
|---|---|---|
| `scene_float` | float32 FITS，e- | 无随机探测器噪声的理想光电子真值 |
| `detector_float` | float32 FITS，DN | 含散粒、暗电流、读噪和配置 FPN，未量化 |
| `raw_dn` | 整数 FITS，DN | 增益、偏置、饱和、量化和哨兵后的权威 RAW |
| `preview` | PNG/JPEG | 仅用于查看的显示拉伸 |
| `target_mask` | FITS/PNG | 目标实例或语义掩膜 |
| `star_mask` | FITS/PNG | 渲染恒星掩膜 |
| `valid_mask` | FITS/PNG | 有效像素与窗口掩膜 |

探测器链及产品截取点固定为：

1. 将目标、恒星、天空背景和杂散光转换为逐像素期望光电子；
2. 写出 `scene_float`，它包含上述理想光学场景，不含暗电流、PRNU、热/坏点、
   读噪声、增益、偏置、FPN、饱和、量化或哨兵；
3. 对期望光电子施加固定 PRNU/死像元响应，并抽样光子散粒噪声；
4. 加入暗电流及热像元并抽样其散粒噪声；
5. 加入读噪声；
6. 按 e-/DN 增益转换到浮点 DN，加入偏置、行列 FPN 和读出分区偏差；
7. 写出 `detector_float`，它可超出 ADC 范围，尚未饱和裁剪、取整或写入哨兵；
8. 执行模拟饱和、ADC 裁剪与量化，并写入无效/窗口外哨兵；
9. 写出整数 `raw_dn`。

每种随机效应在第 3 至第 5 步只采样一次。坏点响应图属于第 3/4 步的探测器效应，
而坏点哨兵只在第 8 步写入。

FITS 是唯一权威科学图像格式。TIFF 与 PNG 都是显示产品：TIFF 为 16 位显示
拉伸，PNG 为 8 位显示拉伸；二者不得承载权威 `raw_dn`。`preview` 不能作为
科学输入或训练真值。显示拉伸不得修改科学数组。

### 8.3 FITS Cube 与批量索引

时序任务可输出：

- 单帧 FITS；
- 按产品分组的 FITS Cube；
- 每帧目标表和恒星表；
- 总索引 CSV；
- 可选 GIF/MP4 检查动画。

文件名包含任务、UTC 历元、曝光、帧号和产品类型。冲突时默认报错，只有显式
`overwrite: true` 才允许覆盖。

## 9. 真实 DART RAW 恢复管线

### 9.1 能力开关

任务配置声明：

```yaml
capabilities:
  simulation: true
  spice: true
  real_raw: true
```

只有 `real_raw: true` 的任务在 GUI 中显示真实 RAW 页面。对
`real_raw: false` 的任务，CLI 返回中文能力说明，而不是尝试套用 DART 参数。

### 9.2 处理阶段

真实 RAW 恢复流程：

1. 读取并识别格式、尺寸、位深、窗口、方向和无效值；
2. 可选偏置、暗场、平场及坏点校正；
3. 估计并校正列条纹、行偏置和读出分区差异；
4. 估计低频背景和杂散光；
5. 执行保星去噪；
6. 生成处理前后、残差和质量统计；
7. 保存参数、任务配置和软件版本。

输出：

- `calibrated_raw`：完成仪器校正但未强去噪的数据；
- `denoised_estimate`：对潜在无噪声场景的恢复估计；
- `residual`：输入或标定图与去噪估计之差；
- `quality_report`：背景、稳健噪声、条纹强度、亮点保持率等。

恢复产品 FITS 与清单必须写入：

```text
HIERARCH PRODUCT_ROLE = 'estimate'
TRUTHAVL               = F
HIERARCH SOURCE_ROLE   = 'real_observation'
```

`residual` 明确定义为 `calibrated_raw - denoised_estimate`，单位与
`calibrated_raw` 相同。恢复产品保存于 `estimates/`，不得写入 `truth/`，数据集
导出器默认排除它们作为训练标签。只有显式 `allow_estimate_as_label` 才可选择，
并在清单中标记。

### 9.3 预设与保真约束

提供“保守”“标准”“强去噪”三个中文预设。默认使用“标准”。

三个预设必须使用不同参数，并满足强度单调关系：噪声抑制强度
`保守 < 标准 < 强去噪`，点源保护强度
`保守 > 标准 > 强去噪`。配置和质量报告记录实际参数，不允许三个名称映射到同一
实现参数。

保星约束至少检查：

- 注入弱星的通量保持率；
- 点源峰值和质心偏移；
- 空白背景噪声下降；
- 条纹强度下降；
- 残差中是否出现明显点源负影。

没有干净真实真值时，质量报告不得宣称恢复结果等于真实无噪声图像。

## 10. API、CLI 与中文 GUI

### 10.1 服务层

GUI 和 CLI 仅做输入收集、调用与展示，不复制科学计算。基础规格中的稳定入口
继续保留：

```python
from dart_sim import SimulationConfig, Simulator, load_config

config = load_config(path)
result = Simulator(config).run()
```

`load_config(path)` 以配置文件目录为来源；mapping 输入必须调用
`load_config(mapping, base_dir=...)` 或传入 `ConfigSource`。直接构造
`SimulationConfig` 时所有路径必须已是绝对路径。

新增能力作为稳定辅助 API：

```python
validate_config(...)
build_catalog(...)
analyze_snr(...)
process_real_raw(...)
write_products(...)
```

单帧和时序仍由 `Simulator.run()` 根据配置分派，避免另建不兼容模拟器。每个服务
返回结构化结果和诊断，不依赖终端文本解析。

### 10.2 CLI

目标命令：

```powershell
dart-sim validate-config configs/scenes/dart_spice_sequence.yaml
dart-sim catalog build --mission dart
dart-sim catalog subset --mission dart --config ...
dart-sim snr plot --instrument draco --config ...
dart-sim simulate --config ...
dart-sim raw process --mission dart --input image.png
dart-sim inspect --input output.fits
dart-sim gui
```

CLI 参数可覆盖配置，但覆盖结果必须写入归一化配置。

稳定模块调用仍为 `python -m dart_sim.cli ...`，安装后同时提供 `dart-sim`。
退出码：0 成功，1 配置或科学校验失败，2 缺少外部数据或任务核，3 I/O 失败，
4 运行期 SPICE 或数值错误。旧命令若存在别名，只能转发到这些稳定命令。

### 10.3 Streamlit GUI

GUI 默认使用中文标识，页面按任务能力动态显示：

- 任务与运行模式；
- 相机与光学；
- 多目标表格管理；
- 星表与 SNR；
- SPICE 文件与覆盖预检；
- 单帧及批量仿真；
- 结果查看与下载；
- 真实 RAW 处理，仅对支持任务显示。

目标表格支持添加、复制、删除、启用和逐目标 PSF。SPICE 目标与手动目标可同时
存在。运行页显示当前帧、进度、逐目标状态、随机种子和可取消状态。

界面不显示无效能力，不要求用户理解内部 Python 路径语义。

GUI 导出单个 YAML 时默认写入规范化绝对路径，确保保存到任意目录后由 CLI 运行
仍与 GUI 等价。另提供“导出可移植任务包”，将允许复制的配置与小型输入复制到
同一目录树，并把路径重写为相对导出 YAML 的路径；大型星表和 SPICE 核只写显式
数据根占位及清单，不复制。测试必须把导出 YAML 移动到另一目录后用 CLI 加载，
并比较规范化配置哈希。

## 11. 诊断与错误契约

运行前预检：

- 配置结构和路径；
- meta-kernel 及其全部引用文件；
- LSK/SCLK/SPK/CK/FK/IK/PCK 依赖；
- SPK/CK 覆盖时间；
- NAIF ID、参考系、安装矩阵和相机几何；
- 星表缓存和观测历元；
- 输出目录、权限和空间；
- FITS 单位、数据类型和头关键字。

错误包含稳定代码、中文信息、原始配置值、解析基准、最终路径及建议。例如：

```text
[SPICE-E002] 未找到任务内核文件
配置值：output/spice_kernels/dart_v04.tm
解析基准：D:\Project\SmallTargetDetect
最终路径：D:\Project\SmallTargetDetect\output\spice_kernels\dart_v04.tm
建议：检查 missions/dart.yaml 中的 kernels_root。
```

主要错误族：

- `CFG-*`：配置、单位、合并和路径；
- `SPICE-*`：核文件、ID、坐标系和覆盖；
- `CAT-*`：星表格式、缓存和历元；
- `PHOT-*`：光度、通带和 SNR；
- `PSF-*`：PSF 参数、归一化和插值；
- `RAW-*`：真实 RAW 格式和标定；
- `IO-*`：FITS、图像、表格和覆盖冲突。

Python API 抛出带错误代码和上下文的类型化异常；CLI 和 GUI 将其转为中文诊断。

SPICE 覆盖区间为首帧曝光开始至所有帧最晚曝光结束，并包含所有曝光内积分采样
时刻。
预检逐项验证：

- observer 和每个目标在所需 SPK 段中的覆盖；
- 相机姿态所需 CK 对象和完整 FK frame chain；
- SCLK/LSK 时间转换；
- IK 相机参数；
- Sun、目标和 observer 在相位角、太阳距离与反射光度调用中的状态覆盖；
- 每个目标、每帧和每个采样时刻的覆盖状态。

对于 `LT`、`LT+S` 等像差修正，预检通过无副作用 facade 执行与正式运行相同的
状态和姿态调用，覆盖光行时修正后的实际求值历元，而不仅检查观测历元端点。缺失
文件、缺失对象、frame chain 和时间覆盖不足分别报告，不合并成一个“加载失败”。

## 12. 测试与验收

### 12.1 单元与契约测试

- 路径解析不受工作目录影响；
- 无来源相对路径字典被拒绝；
- meta-kernel 存在但引用核缺失时预检失败并列全缺失项；
- PSF 能量、中心、FWHM、椭率、旋转角和拖尾长度；
- 星等到电子数线性随曝光变化；
- SNR 基准点和极限星等；
- Tycho-2 解析、自行传播和投影；
- 手动、SPICE 和混合多目标；
- 固定种子可复现；
- FITS 往返、单位、位深、头信息和 Cube；
- CLI、GUI 状态和 Python API 配置一致。

固定数值容差：

- 完整在帧内的解析 PSF 相对通量误差不超过 `1e-6`；
- 解析对称 PSF 的请求中心与通量加权质心偏差不超过 `1e-3 pixel`；非对称实测
  核验证参考原点映射，不强制其通量质心等于参考原点；
- 解析高斯 FWHM 相对误差不超过 `0.5%`；
- 线性轨迹拖尾长度估计误差不超过 `0.05 pixel`；估计量定义为沿轨迹方向的二阶
  中心矩扣除基础 PSF 方差后
  \(\hat L=\sqrt{12\max(0,\sigma_{\parallel}^2-\sigma_{PSF,\parallel}^2)}\)；
- FITS float32 往返使用 `rtol=1e-6, atol=1e-6`；
- 相同 NumPy 版本和固定种子下数组完全相等；跨平台只要求上述数值容差。

### 12.2 时序与集成测试

- 手动匀速和加速目标在多帧中的位置；
- SPICE 多目标在同一历元的投影；
- 匀速 2 pixel 曝光轨迹按上述二阶矩估计得到 `2.0 +/- 0.05 pixel`，并独立验证
  轨迹首末采样点位移为 2 pixel；
- 曝光从 10 ms 加倍至 20 ms 时，期望源电子数为 `2.0 +/- 1e-12` 倍；
- 无背景、源散粒主导夹具的 SNR 比为 `sqrt(2)`，相对误差不超过 `1e-6`；
- 目标出入视场和逐目标错误策略；
- 小尺寸完整仿真运行，不依赖大型外部数据；
- 完整 DART 核可用时执行标记的 SPICE 集成测试，否则明确跳过原因。

### 12.3 真实 RAW 测试

- 已知偏置、暗场、平场和坏点的合成恢复；
- 合成行列条纹校正；
- 注入弱星的通量、质心和峰值保持；
- 64x64 固定注入夹具使用随机种子 `20260611`、背景 250 DN、Gaussian 读噪声
  20 DN、列偏置 RMS 10 DN、8 个 FWHM=2 pixel 且输入 SNR 为 10 至 50 的星点；
  空白区掩膜排除所有星点中心 4 FWHM 半径，稳健噪声定义为
  `1.4826 * median(abs(x - median(x)))`；
- “保守/标准/强去噪”的空白区稳健噪声下降分别至少为 10%/20%/30%，SNR>=10
  星点孔径通量保持率分别位于 `[0.95,1.05]`、`[0.90,1.10]`、
  `[0.80,1.20]`，质心偏移上限分别为 0.05/0.10/0.20 pixel；三者残差点源峰值
  分别不超过输入峰值的 10%/20%/35%；
- DART 参考图像的只读烟雾测试和统计报告。

### 12.4 验收标准

1. 从仓库根目录和其他启动目录运行同一 SPICE 配置，解析路径一致。
2. 当前不完整 DART 核树返回中文预检报告，不再出现裸
   `FileNotFoundError`。
3. 手动和 SPICE 均可配置多个目标，并可在同一时序中混合。
4. 可见恒星由统一 SNR 模型确定；GUI、CLI、图表与仿真结果一致。
5. 单帧和批量任务均输出明确分层的科学产品。
6. 真实 RAW 页面只对声明支持的任务显示。
7. `dart_image_simulator/tests` 全部通过；实施开始时记录的现有测试节点均不得
   回归失败，不以固定测试数量作为长期契约。
8. 三个受保护 ADSUNet 文件的校验值保持不变。

本地基础命令：

```powershell
E:\Anaconda3\Scripts\conda.exe run -n dart-adsunet `
  python -m pytest dart_image_simulator/tests -q
```

不依赖外部数据的测试必须始终运行。完整 Tycho-2、DART SPICE 核和真实 RAW
测试分别使用 `external_catalog`、`spice_integration` 和 `dart_real_data`
marker；只有对应数据预检返回稳定“缺少外部数据”状态时才可 skip，并在输出中
列出缺失路径。数据存在但格式、覆盖或数值不符时必须 fail。

## 13. 开源交付

交付内容：

- 独立 Python 包、类型化公共 API 和中文错误；
- 任务、仪器、场景和星表配置模板；
- Tycho-2 缓存及 DART 子星表构建工具；
- 小型可再分发示例星表；
- CLI、中文 Streamlit GUI 和查看示例；
- FITS、TIFF/PNG、CSV 和动画输出示例；
- 测试、CI、许可证、`CITATION.cff`、贡献指南和变更日志；
- 约 10 页中文说明书。

说明书章节：

1. 系统定位与安装；
2. 架构和输入模式；
3. 任务、相机与光学配置；
4. 光度、SNR 和可见星；
5. PSF 与曝光积分；
6. SPICE、多目标和观测历元；
7. 批量时序与输出产品；
8. GUI、CLI 与 Python API 示例；
9. DART 真实 RAW 校正与保星去噪；
10. 故障排查、验证、许可和复现。

文档示例必须可执行，并覆盖：

- 手动多目标单帧；
- SPICE 多目标序列；
- 手动与 SPICE 混合目标；
- 曝光扫描和 SNR 图；
- FITS 查看和标准图像查看；
- DART RAW 一键处理；
- SPICE 核缺失的中文诊断。

## 14. 实施顺序约束

后续实施计划应按以下依赖顺序拆分：

1. 配置来源与路径解析回归修复；
2. 中文预检和任务能力模型；
3. 统一光度/SNR 与星表构建；
4. 多目标时间轴和曝光积分；
5. PSF 与产品契约扩展；
6. 真实 DART RAW 恢复管线；
7. CLI 与中文 GUI 接入；
8. 示例、开源元数据和约 10 页说明书；
9. 全量测试、真实数据烟雾测试与视觉检查。

任何阶段都不得以修改受保护 ADSUNet 文件来缩短实现路径。
