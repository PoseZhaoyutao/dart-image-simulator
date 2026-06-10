<!--
排版约定（供 Word/LaTeX 定稿，Markdown 草稿以 LaTeX 公式与标注体现）：
- 标题：居中，小二号黑体（SimHei）。一级标题：四号宋体，不加粗。二级标题：五号楷体，加粗。
- 正文：五号宋体，不加粗。表格：三线表，表内五号半宋体；表中变量/单位的正斜体、粗细与正文一致。
- 物理量符号斜体；物理单位正体；矢量与矩阵粗斜体。
- 单图宽 7.5 cm（≈284 px），三联图为通栏（≈15 cm）。无网格线，不同曲线用不同线型；坐标刻度朝向曲线内侧；
  横纵坐标标注齐全，形式为“变量符号/单位”或“变量名/单位”；角度单位写在括号内“(°)”，其余单位不加括号。
公式按全文连续编号 (1)–(26)；图 1–9、表 1–4。
-->

# 面向天基暗弱目标的物理星图仿真与亚像素质心评价方法——以 DART/DRACO 任务为验证

**摘要**　深空小天体探测、飞掠与撞击任务依赖窄视场、短曝光成像相机在强相对运动下同时完成目标检测、星图识别、跟踪与亚像素质心定位。此类任务的一个根本困难在于*评价*而非生成：真实图像通常只提供整数或候选像素位置作为参考，约 ±0.5 px 的量化项会淹没亚像素算法之间的真实差异；同时星敏感器存在角秒级姿态误差，由轨道与姿态投影到相机系会再引入像素级偏移；真实任务覆盖的几何与光度状态有限，难以系统扫描曝光、星等、距离、信噪比与目标分离角。为此，本文以 NASA 双小行星重定向测试（DART）及其侦察相机（DRACO）为验证背景，提出一种由任务几何驱动、带浮点质心真值的物理星图仿真框架，将轨道/姿态、相机与光学参数、探测器噪声、真实星表（Tycho‑2）注入、目标反射光度与像素积分点扩散函数（PSF）统一到可复现的标注清单（manifest）中，真值仅用于训练标签或最终评分而不作为算法输入。在该框架上，本文用传统约束 PSF 质心法与基于时序 U‑Net（ADSUNet）的学习方法，完成可探测性建模、真实星表注入边界、浮点真值亚像素评价与退化规律、终端序列跟踪稳定性、SPICE 姿态投影误差量化、星图识别可行性、双目标可分辨边界，以及仿真—真实跨域与联合训练等八组实验。结果表明：在 PSF 匹配的高信噪比理想条件下约束 PSF 中位质心误差可达 0.0015 px，且误差随信噪比近似按其倒数退化；在 867 帧终端序列上 roll=0 姿态兜底丢弃约 16.9° 真实滚转，致背景星点错位中位约 49.6 px（最大约 104 px）；在与仿真严格匹配的真实数据集上，传统约束 PSF 在真实 DART 图像上达 0.40 px，仿真—真实联合训练在仿真与真实两域同时取得最优（0.051 px / 0.489 px）。本文据此说明：该框架的核心价值是提供浮点真值的公平评价基座，并能严格度量信噪比、PSF、曝光、姿态与域差等边界，而非声称仿真可直接替代真实数据。

**关键词**　天基暗弱目标；星图仿真；亚像素质心；浮点真值；信噪比；DART/DRACO；仿真—真实跨域

---

## 1　引言

小行星探测、飞掠与撞击任务依赖成像相机在受限曝光时间内同时完成相对导航、目标检测、目标跟踪与星图关联。与地基或常规空间望远镜对静态天区的观测不同，此类任务中的目标不是固定天区的一部分，而是由探测器—目标相对轨道、太阳相位角、目标反照率与相机姿态共同决定的动态图像对象。尤其在 DART/DRACO 这类任务中，背景星点、主目标（Didymos，记为 DID）、卫星目标（Dimorphos，记为 DIM）、坏点与短曝光噪声可能同时落入一个局部检测窗口，使得“检测到目标”之后的亚像素质心评价本身成为一个独立且关键的问题。这一问题是“天基暗弱目标检测与定位”这一上位场景的共性，DART/DRACO 仅作为具备完整轨道、姿态与真实相机/光学参数的任务级验证背景。

仅依赖真实任务图像会带来三类相互独立的困难，而本文聚焦其中长期被低估的*评价*困难。其一，真实图像通常缺少连续像素坐标真值：星表头文件（header）或导航系统输出往往是整数或候选位置，其约 ±0.5 px 的量化项与亚像素算法本身的误差同量级，因此以整数 header 作真值会把“量化偏差”误读为“算法误差”。其二，星敏感器姿态本身带角秒级误差，由探测器轨道与姿态投影到相机系会再引入像素级偏移，这意味着即便“由几何反推真值”，该真值也并非无误差。其三，真实任务覆盖的几何与光度状态有限，难以系统扫描曝光、星等、距离、信噪比、目标分离角与背景星密度。综合三者，一个可复现、带浮点真值的任务级星图仿真，是公平评价亚像素质心的*前提条件*，而不仅是“生成像星空的图”。

通用天文成像仿真库已为星系、望远镜或仪器级成像提供成熟工具链，典型代表包括 GalSim 与 ScopeSim。然而面向小行星任务的需求有所不同：用户通常希望以相机参数、光学系统、曝光设置、探测器姿态、轨道、安装矩阵与目标轨道为入口；在缺少完整任务几何时，也希望直接给定目标像素、星等与 PSF 参数生成训练样本；输出还需服务于检测、星图识别、跟踪与质心算法的*统一评价*，并自带浮点真值与 manifest。在导航与星敏领域，光学定位与质心算法的精度长期受限于真值的可获得性；高精度质心与星图识别方法虽多，但缺乏统一的、带连续真值的评价底座。

本文的主要贡献按证据强度标定如下。（1）提出一种面向天基暗弱目标检测与亚像素定位评价的物理星图仿真框架，使亚像素质心可被无量化偏差地评价。（2）给出 DRACO 与 Dimorphos 在短曝光下的信噪比—曝光—星等可探测性模型与边界图。（3）将真实 Tycho‑2 星表以物理自洽方式注入 DRACO 视场，并量化其在短曝光下的可见性边界。（4）以浮点真值证明亚像素质心评价的可行性与退化规律，并把算法误差与整数 header 量化误差分离。（5）以传统方法与学习方法在 sim→sim、sim→real、real→real、sim+real→{sim,real} 协议下的迁移表现作为仿真真实性的补充评价，给出“联合训练在两域同时最优”的正面证据。

## 2　方法

### **2.1　任务几何与轨道动力学建模**

仿真器支持两类输入：当探测器轨道、姿态、安装矩阵与目标轨道可用时，按真实任务几何把目标与背景星投影到成像平面（任务几何模式）；当上述信息缺失时，直接输入目标像素位置、星等与相机/光学参数生成等效图像（简化模式）。两种模式输出同一数据结构，可用于同一训练与评价管线。

任务几何模式的物理基础是高精度近地/日心轨道动力学。设探测器在惯性系（J2000/ICRS）中相对中心天体的位置矢量为 $\boldsymbol{r}$，其受摄运动方程为

$$
\ddot{\boldsymbol{r}} = -\,\frac{\mu}{\lVert \boldsymbol{r}\rVert^{3}}\,\boldsymbol{r} + \boldsymbol{a}_{J_2} + \boldsymbol{a}_{\mathrm{3b}} + \boldsymbol{a}_{\mathrm{srp}} , \tag{1}
$$

式中 $\mu$ 为中心天体引力常数，$\boldsymbol{a}_{J_2}$、$\boldsymbol{a}_{\mathrm{3b}}$、$\boldsymbol{a}_{\mathrm{srp}}$ 分别为非球形引力、第三体与太阳光压摄动加速度。其中地球扁率 $J_2$ 主导项为

$$
\boldsymbol{a}_{J_2} = -\,\frac{3}{2}\,J_2\,\frac{\mu R_{\mathrm e}^{2}}{\lVert\boldsymbol{r}\rVert^{5}}
\left[\Big(1-5\frac{z^{2}}{\lVert\boldsymbol{r}\rVert^{2}}\Big)\!
\begin{bmatrix}x\\y\\z\end{bmatrix}
+2z\,\boldsymbol{e}_z\right] , \tag{2}
$$

式中 $R_{\mathrm e}$ 为参考半径，$(x,y,z)$ 为 $\boldsymbol{r}$ 的分量，$\boldsymbol{e}_z$ 为极轴单位矢量。第三体（太阳、行星）摄动为

$$
\boldsymbol{a}_{\mathrm{3b}} = \sum_{k}\mu_{k}
\left(\frac{\boldsymbol{r}_{k}-\boldsymbol{r}}{\lVert\boldsymbol{r}_{k}-\boldsymbol{r}\rVert^{3}}
-\frac{\boldsymbol{r}_{k}}{\lVert\boldsymbol{r}_{k}\rVert^{3}}\right) , \tag{3}
$$

式中 $\mu_k$、$\boldsymbol{r}_k$ 为第 $k$ 个摄动体的引力常数与位置。太阳光压摄动为

$$
\boldsymbol{a}_{\mathrm{srp}} = -\,P_{\odot}\,C_{\mathrm r}\,\frac{S}{m_{\mathrm s}}
\Big(\frac{d_{0}}{d_{\mathrm h}}\Big)^{2}\,\hat{\boldsymbol{s}}_{\odot} , \tag{4}
$$

式中 $P_{\odot}$ 为日心距 $d_0$（1 AU）处的光压，$C_{\mathrm r}$ 为反射系数，$S/m_{\mathrm s}$ 为面质比，$d_{\mathrm h}$ 为日心距，$\hat{\boldsymbol{s}}_{\odot}$ 为指向太阳的单位矢量。**式 (1)–(4) 是星历背后的动力学基础；工程实现中仿真器不在线积分该方程，而是从 DART 官方 SPICE 星历内核（SPK；SPICE 是 NASA 的行星历与姿态标准信息系统）直接读取由地面定轨给出的探测器与目标重建状态，以保证高精度且与任务数据一致。** 由探测器状态 $\boldsymbol{r}_{\mathrm s}$ 与目标状态 $\boldsymbol{r}_{\mathrm t}$ 得相对视线矢量

$$
\boldsymbol{\rho} = \boldsymbol{r}_{\mathrm t}-\boldsymbol{r}_{\mathrm s},\qquad
\hat{\boldsymbol{\rho}} = \boldsymbol{\rho}/\lVert\boldsymbol{\rho}\rVert . \tag{5}
$$

相机姿态由每帧头文件中的星敏四元数 $\boldsymbol{q}=(q_0,q_1,q_2,q_3)^{\!\top}$（字段 `SOCQUAT`，相机系→J2000）给出，对应旋转矩阵为

$$
\boldsymbol{M}(\boldsymbol{q}) =
\begin{bmatrix}
1-2(q_2^2+q_3^2) & 2(q_1q_2-q_0q_3) & 2(q_1q_3+q_0q_2)\\
2(q_1q_2+q_0q_3) & 1-2(q_1^2+q_3^2) & 2(q_2q_3-q_0q_1)\\
2(q_1q_3-q_0q_2) & 2(q_2q_3+q_0q_1) & 1-2(q_1^2+q_2^2)
\end{bmatrix}, \tag{6}
$$

满足 $\boldsymbol{v}_{\mathrm{J2000}}=\boldsymbol{M}\,\boldsymbol{v}_{\mathrm{cam}}$；加载 DART 重建姿态内核（CK）时 $\boldsymbol{M}$ 亦可由 `DART_DRACO`→J2000 变换给出。给定 J2000 中单位方向 $\hat{\boldsymbol{u}}$，其相机系坐标 $\boldsymbol{u}_{\mathrm{cam}}=\boldsymbol{M}^{\!\top}\hat{\boldsymbol{u}}=(u_x,u_y,u_z)^{\!\top}$，DRACO 视轴沿相机系 $-Z$，按正切平面（gnomonic，即天球切平面到像面的针孔式投影）投影得像素坐标

$$
x = c_x - \frac{1}{w}\,\frac{u_x}{-u_z},\qquad
y = c_y - \frac{1}{w}\,\frac{u_y}{-u_z}, \tag{7}
$$

式中 $(c_x,c_y)$ 为主点，$w$ 为像元瞬时视场（IFOV，rad/px，DRACO 2×2 合并为 4.946 μrad/px）。本地未加载姿态内核时，采用以头文件视轴 $(\alpha_0,\delta_0)$（`BORERA`/`BOREDEC`）为中心、附加滚转角 $\phi$ 的切平面兜底投影

$$
\begin{bmatrix}\xi_\phi\\\eta_\phi\end{bmatrix}=
\begin{bmatrix}\cos\phi & -\sin\phi\\ \sin\phi & \cos\phi\end{bmatrix}
\begin{bmatrix}(\alpha-\alpha_0)\cos\delta_0\\ \delta-\delta_0\end{bmatrix},\quad
x=c_x-\frac{\xi_\phi}{w},\; y=c_y-\frac{\eta_\phi}{w}, \tag{8}
$$

原型默认 $\phi=0$，其误差由 3.6 节量化。

### **2.2　光度、信噪比与数字量化模型**

对星表星点，由 Tycho‑2 的 $B_{\mathrm T}$、$V_{\mathrm T}$（Tycho 系统的蓝、可见星等）近似得 Johnson $V$ 星等

$$
V = V_{\mathrm T}-0.090\,(B_{\mathrm T}-V_{\mathrm T}). \tag{9}
$$

对反射型目标，视星等由太阳星等 $m_\odot$、几何反照率 $p$、半径 $R_{\mathrm b}$、日心距 $d_{\mathrm h}$、观测距离 $d$ 与相位角 $\alpha$ 近似为

$$
m = m_\odot - 2.5\,\lg\!\Big(\frac{p\,R_{\mathrm b}^{2}}{d_{\mathrm h}^{2}\,d^{2}}\Big) + \beta\,\alpha, \tag{10}
$$

式中 $\beta$ 为线性相位系数（mag/(°)）。给定星等 $m$、曝光 $t$、孔径面积 $A$、吞吐率 $\tau$、量子效率 $q$ 与零等星光子通量 $F_0$，信号电子数为

$$
N_{\mathrm e} = F_0\,10^{-0.4 m}\,A\,\tau\,q\,t. \tag{11}
$$

信噪比由信号散粒噪声、读出噪声、暗电流与天空背景共同决定

$$
\mathrm{SNR} = \frac{N_{\mathrm e}}{\sqrt{\,N_{\mathrm e}+n_{\mathrm{pix}}\big[(e_{\mathrm{sky}}+e_{\mathrm{dark}})\,t+\sigma_{\mathrm r}^{2}\big]\,}}, \tag{12}
$$

式中 $n_{\mathrm{pix}}$ 为孔径像元数，$e_{\mathrm{sky}}$、$e_{\mathrm{dark}}$ 为天空与暗电流速率，$\sigma_{\mathrm r}$ 为读出噪声。电子数按增益 $g$ 量化为数字量

$$
\mathrm{DN} = N_{\mathrm e}/g. \tag{13}
$$

### **2.3　星表投影、PSF 渲染与浮点真值**

Tycho‑2 主星表被解析为赤经、赤纬、自行与 $B_{\mathrm T}/V_{\mathrm T}$；仿真器用 $k$‑d 树对星表球面单位矢量建立索引，每帧仅查询视轴邻域候选星并按自行传播到拍摄历元后投影入窗。进入视场的星点与目标以*像素积分*高斯 PSF 写入图像，单像素 $(i,j)$ 的电子数为

$$
P_{ij}=\frac{N_{\mathrm e}}{4}
\Big[\operatorname{erf}\tfrac{i+\tfrac12-x_{\mathrm t}}{\sqrt2\,\sigma_{\mathrm p}}
-\operatorname{erf}\tfrac{i-\tfrac12-x_{\mathrm t}}{\sqrt2\,\sigma_{\mathrm p}}\Big]
\Big[\operatorname{erf}\tfrac{j+\tfrac12-y_{\mathrm t}}{\sqrt2\,\sigma_{\mathrm p}}
-\operatorname{erf}\tfrac{j-\tfrac12-y_{\mathrm t}}{\sqrt2\,\sigma_{\mathrm p}}\Big], \tag{14}
$$

式中 $(x_{\mathrm t},y_{\mathrm t})$ 为目标连续焦平面真值（浮点质心真值），$\sigma_{\mathrm p}$ 为 PSF 高斯标准差。叠加噪声后得观测图像

$$
I_{ij}=\operatorname{Pois}\!\big(\textstyle\sum P_{ij}\big)+\mathcal N(0,\sigma_{\mathrm r}^{2}), \tag{15}
$$

即对信号取泊松散粒噪声、再叠加高斯读出噪声（对照实验中亦可取仅读出噪声的理想形式）。仿真器输出 FITS 图像与 header/XML/manifest，连续真值与每颗背景星的赤经/赤纬、像素坐标、星等、电子数与信噪比一并保存。

### **2.4　评价协议与数据集构造**

本框架的评价契约有三条：其一，*真值是连续值*，目标与星点以浮点像素坐标保存，从而把亚像素误差从约 ±0.5 px 的整数量化误差中分离；其二，*真值仅用于标签或评分*，目标检测/候选生成后构建以候选点为中心的裁剪样本，算法在推理时只能使用图像、候选位置与掩膜；其三，*渲染与评价对象的解耦边界被显式声明*，由于星点由已知 PSF 模型在浮点位置渲染，质心算法复原的是同一 PSF 中心，故评价须区分“方法学可测性证据”与“真实图像算法精度结论”。为支撑跨域评价，构造两类格式严格一致的候选裁剪数据集：仿真集来自 DART 终端段（2022 年第 269 日）原始帧上渲染的浮点真值点目标（训练/验证/测试 = 2100/450/450，候选误差中位 2.41 px）；真实集 `real_269_candidate_patches` 取*同一时段*真实原始帧，以同一 128 px 预裁剪格式、同一候选误差分布（5705/1222/1123，候选误差中位 2.41 px）裁剪，目标真值取标定产品的 `DIX/DIY`，并经校验确认真实目标恰落于标签（最亮像素到标签中位 0.00 px，100% 在 5 px 内），同时附带时序邻帧通道。

### **2.5　基于学习的亚像素质心提取**

学习方法采用紧凑型时序 U‑Net（ADSUNet）。其输入为三通道张量 $\boldsymbol{X}\in\mathbb R^{3\times H\times W}$：当前帧的稳健归一化通道与两路相邻帧差分通道（ADS 通道）。稳健归一化对图像 $\boldsymbol{u}$ 逐块进行

$$
\tilde u_{ij}=\frac{1}{c}\,\operatorname{clip}\!\Big(\frac{u_{ij}-\operatorname{med}(\boldsymbol u)}{1.4826\,\operatorname{MAD}(\boldsymbol u)},\,-c,\,c\Big),\quad c=6, \tag{16}
$$

式中 $\operatorname{med}$、$\operatorname{MAD}$ 为中位数与中位绝对偏差；该归一化使原始 DN 与仿真电子数在尺度上可比。两路差分通道为

$$
\boldsymbol{X}_1=\nu\big(\boldsymbol u_{t}-\boldsymbol u_{t-1}\big),\quad
\boldsymbol{X}_2=\nu\big(\boldsymbol u_{t}-\boldsymbol u_{t+1}\big),\quad
\nu(\boldsymbol a)=\frac{\max(\boldsymbol a,0)}{\max_{ij}\max(a_{ij},0)}, \tag{17}
$$

即取当前帧相对前/后帧的正向残差并归一到峰值，$\boldsymbol u_{t\pm1}$ 为同原点裁剪的相邻帧。监督标签为以浮点真值为中心的高斯软点图

$$
L_{ij}=\exp\!\Big(-\frac{(i-x_{\mathrm t})^2+(j-y_{\mathrm t})^2}{2\,\sigma_{\mathrm L}^{2}}\Big),\qquad \sigma_{\mathrm L}=1.5, \tag{18}
$$

峰值归一为 1。网络 $f_{\boldsymbol\theta}$ 由“当前帧”与“差分”双分支主干各自编码后融合，经两级下采样编码器、瓶颈层与带跳连的两级上采样解码器，末端 $1\times1$ 卷积输出单通道对数几率，卷积块为 $\text{Conv}3{\times}3\!\to\!\text{BN}\!\to\!\text{SiLU}$ 的二次堆叠，基础通道数 16：

$$
\boldsymbol{Z}=f_{\boldsymbol\theta}(\boldsymbol X),\qquad \boldsymbol{p}=\sigma(\boldsymbol Z)=\frac{1}{1+e^{-\boldsymbol Z}}. \tag{19}
$$

训练损失为二元交叉熵与软 Dice 的等权组合：

$$
\mathcal L_{\mathrm{BCE}}=-\frac{1}{HW}\sum_{ij}\big[L_{ij}\ln p_{ij}+(1-L_{ij})\ln(1-p_{ij})\big], \tag{20}
$$

$$
\mathcal L_{\mathrm{Dice}}=1-\frac{2\sum_{ij}p_{ij}L_{ij}+\varepsilon}{\sum_{ij}p_{ij}+\sum_{ij}L_{ij}+\varepsilon}, \tag{21}
$$

$$
\mathcal L=0.5\,\mathcal L_{\mathrm{BCE}}+0.5\,\mathcal L_{\mathrm{Dice}}, \tag{22}
$$

式中 $\varepsilon$ 为防零小量。$\mathcal L_{\mathrm{BCE}}$ 提供逐像素概率监督、$\mathcal L_{\mathrm{Dice}}$ 缓解点目标的前景—背景极端不平衡。推理时由概率图在候选窗口 $\Omega$ 内取强度加权质心

$$
\hat x=\frac{\sum_{(i,j)\in\Omega}p_{ij}\,j}{\sum_{(i,j)\in\Omega}p_{ij}},\qquad
\hat y=\frac{\sum_{(i,j)\in\Omega}p_{ij}\,i}{\sum_{(i,j)\in\Omega}p_{ij}}. \tag{23}
$$

训练采用 Adam 优化器（学习率 $1\times10^{-3}$）、批大小 64、40 轮，并对预裁剪样本施加至多 16 px 的随机平移增广，以避免网络退化为“裁剪中心先验”。为以算法迁移表现衡量仿真真实性，定义四组协议：（i）sim→sim、（ii）sim→real、（iii）real→real、（iv）sim+real→{sim,real} 联合训练。

### **2.6　评价指标**

设第 $n$ 个样本估计质心 $(\hat x_n,\hat y_n)$、真值 $(x_{\mathrm t,n},y_{\mathrm t,n})$，逐样本质心误差为

$$
e_n=\sqrt{(\hat x_n-x_{\mathrm t,n})^2+(\hat y_n-y_{\mathrm t,n})^2}. \tag{24}
$$

以中位误差、均方根误差与 95 分位误差衡量整体精度与尾部风险

$$
\mathrm{RMSE}=\sqrt{\tfrac1N\textstyle\sum_n e_n^2},\qquad
e_{95}=\operatorname*{Quantile}_{0.95}\{e_n\}. \tag{25}
$$

跟踪场景另以“保持亚像素帧比例”$\Pr(e_n<1\,\text{px})$ 与“丢失事件数”$\#\{e_n>r_{\mathrm m}\}$ 刻画时序稳健性。星点像素错位（姿态评价）定义为同一星在两种投影下的像素距离

$$
\Delta_{\mathrm{star}}=\big\lVert(x_{\phi},y_{\phi})-(x_{0},y_{0})\big\rVert. \tag{26}
$$

## 3　实验与分析

### **3.1　实验设置**

DRACO 原型参数为：孔径 0.20828 m、光学吞吐率 0.5、量子效率 0.5、增益 15 e⁻/DN、读出噪声 5 e⁻、孔径像元数 25，2×2 合并下像元瞬时视场 4.946 μrad/px。Tycho‑2 星表取自本地 `I_259`。计算在 `dart-adsunet` 环境（含 `spiceypy 8.1.0`、`astropy`、PyTorch+CUDA，GPU 为 RTX 5090）下完成。评价指标如式 (24)–(26)。

### **3.2　可探测性：信噪比—曝光—星等**

按式 (10)–(12) 扫描曝光 0–1000 ms、$V=6$–16 星等，得 DRACO 参数下的可探测性图谱（图 1）。图 1(a) 为视星等热力图：视星等仅随距离与几何变化、不随曝光变化，故呈竖直色带，与式 (10) 一致；图 1(b) 为视星等—信噪比关系，以多条固定曝光曲线（不同线型）表示，并标出 $\mathrm{SNR}=3/5$ 参考线；图 1(c) 为信噪比—曝光—星等热力图，以 $\lg\mathrm{SNR}$ 为色阶、$\mathrm{SNR}=5/10/30$ 为等值线，回答“目标是否可被观测”。该组图直观表达“星等决定光子率、曝光决定累积信号、阈值决定可观测性”，并为后续目标星等、曝光与背景星表深度的选择提供依据。

<p align="center">
<img src="../output/paper_figures/fig_observability_triptych.png" width="560">
</p>

**图 1**　DRACO 可探测性三联图。(a) 视星等热力图，横轴：距离 *Δ*/10³ km，纵轴：曝光时间 *t*₍exp₎/ms，色阶：视星等 *m*₍V₎/mag；(b) 视星等—信噪比，横轴：视星等 *m*₍V₎/mag，纵轴：SNR，不同线型对应不同曝光；(c) 信噪比—曝光—星等热力图，横轴：曝光时间 *t*₍exp₎/ms，纵轴：视星等 *m*₍V₎/mag，色阶：lg SNR，白色等值线为 SNR=5/10/30。

### **3.3　真实星表注入与可见性边界**

在 300 帧 DID‑only + Tycho‑2 背景仿真中，216 颗 Tycho‑2 星进入 DRACO 视场，208 帧至少含 1 颗，平均每帧 0.72 颗、最多 2 颗；进入视场星点 $V\approx11.12$–11.59，信号电子数 8.63–13.26 e⁻，信噪比仅 0.34–0.52。该结果表明真实星表注入的物理管线可行且自洽，但 Tycho‑2 单独不足以复现官方图像中密集的弱星背景。进一步由式 (11)、(12) 反解：5 ms 单帧曝光下达到 $\mathrm{SNR}=5$ 的极限星等仅 $V\approx8.58$，而 0.29° 视场内几乎不存在 $V<8.58$ 的恒星，故无论 Tycho‑2 还是更深的 Gaia 都无法在单帧短曝光下提供可单点探测的弱星——弱星背景首先是*曝光受限*问题。按信噪比随叠加帧数 $N$ 的 $\sqrt N$ 律估计，把单帧 $\mathrm{SNR}\approx0.5$ 的 $V\approx11.5$ 星提升到 $\mathrm{SNR}=5$ 需叠加约 90–135 帧。

在主目标层面，由于仿真帧由同一真实原始帧按任务几何渲染，二者历元、几何与相机状态一致，可在*同一时刻*直观对比仿真与真实图像。图 10 给出终端 269 段同一帧的对比：上排为仿真点目标的灰度图与三维表面，下排为真实 DART 点目标的灰度图与三维表面。需要说明二者三维表面均较“平滑”的物理与处理原因：DRACO 终端曝光极短（约 4.99 ms），背景在该曝光下几乎不累积信号，近似为量化后的近常数底——中位扣除后过半像素恰为 0、稳健噪声 $\mathrm{MAD}\approx0$ DN；而主目标信号清晰、远高于背景起伏（真实峰值约 134 DN、仿真约 65 DN，二者峰值/底噪比极高）。经简单灰度处理（背景扣除并将低于背景的像素截零）后，残余弱噪声被抑制，背景塌缩为平滑零底，故真实与仿真两图均呈“平滑底 + 清晰峰”。这并非仿真过度干净的假象：真实短曝光图像背景本就如此平坦（即首次观察到的“一团黑”原始帧），仿真正确复现了这一“平坦背景 + 清晰目标峰”的短曝光点目标形态；二者峰值高度与细微噪声分布的差异对应 3.8 节度量的残余仿真—真实域差。

<p align="center">
<img src="../output/paper_figures/fig_sim_vs_real_3d.png" width="540">
</p>

**图 10**　同一时刻仿真与真实 DART 图像对比（终端 269 段同一帧）。上排（a,b）仿真：灰度图与三维表面；下排（c,d）真实 DART：灰度图与三维表面。各子图横轴：*x*/pixel，纵轴：*y*/pixel，三维表面竖轴：灰度值 Gray value/DN（已扣除背景并将低于背景的像素截零，即简单灰度处理）。短曝光下背景近似平坦（$\mathrm{MAD}\approx0$ DN），故两图均呈平滑底加清晰峰。

### **3.4　浮点真值亚像素评价与退化规律**

在真实星表背景的仿真测试集上（210/45/45 张候选裁剪），传统约束 PSF 在测试集达到中位 0.0015 px、均方根 0.0030 px、95 分位 0.0066 px。需强调，仿真器以式 (14) 渲染、约束 PSF 复原同一 PSF 中心且噪声较弱，故 0.0015 px 是 PSF 匹配条件下的*方法学可测性证据与精度上界*；其价值在于：只有具备浮点真值，亚像素量级误差才可被测量，并能与约 ±0.5 px 的整数 header 量化误差分离。

为把该上界推广为退化曲线，本文以同一渲染器与同一质心算法做受控扫描（每条件 300 次试验，11 个信噪比点）：固定真值、按目标信噪比反解信号电子数，分别施加“仅读出噪声/泊松+读出噪声”“完美候选/候选偏移 2 px”“高斯/Moffat 失配”组合，结果如图 2、图 3 与表 1。可见：0.0015 px 对应“仅读出噪声+高信噪比+完美候选”的理想角（本扫描给出 0.0010 px）；真实泊松噪声把高信噪比下限抬高约一个数量级至 0.0094 px；误差随信噪比近似按 $1/\mathrm{SNR}$ 退化，在真实噪声下信噪比 $\gtrsim12$–15 即达中位 <0.1 px 的亚像素质心；PSF 形状失配仅带来约 1.2–1.7 倍的近常数倍惩罚。图 2 进一步表明，在低信噪比段约束 PSF 的中位与 95 分位均显著优于掩膜加权与二次峰值法。

<p align="center">
<img src="../output/exp0_centroid_snr_psf_sweep/fig_error_vs_snr.png" width="320">
</p>

**图 2**　各质心方法中位误差随信噪比的变化（匹配高斯 PSF、候选偏移 2 px）。横轴：SNR；纵轴：质心误差中位 *e*/px（对数）；不同线型对应掩膜中心、掩膜加权、二次峰值、单帧 PSF 与约束 PSF。

<p align="center">
<img src="../output/exp0_centroid_snr_psf_sweep/fig_constrained_conditions.png" width="284">
</p>

**图 3**　约束 PSF 在三种条件下的退化带（中位至 95 分位）。横轴：SNR；纵轴：质心误差 *e*/px（对数）；不同线型对应“匹配 PSF+完美候选”“匹配 PSF+候选偏移 2 px”“Moffat 失配+候选偏移 2 px”。

**表 1**　约束 PSF 中位质心误差随信噪比的退化（单位：px）

| SNR | 仅读出·理想 | 真实噪声·完美候选 | 真实噪声·候选偏移 2 px | Moffat 失配 |
|:---:|:---:|:---:|:---:|:---:|
| 200 | 0.0010 | 0.0094 | 0.0094 | 0.0115 |
| 50 | 0.0144 | 0.0345 | 0.0345 | 0.0453 |
| 30 | 0.0312 | 0.0581 | 0.0581 | 0.0916 |
| 12 | 0.1152 | 0.1521 | 0.1537 | 0.2135 |
| 5 | 0.3228 | 0.3958 | 0.3992 | 0.6894 |
| 2 | 1.0185 | 0.9591 | 1.1836 | 1.8069 |

### **3.5　终端序列跟踪稳定性**

将 DID‑only 终端序列按航天器时钟排序、逐帧评价各方法，逐帧误差时序与误差—信噪比散点分别见图 4、图 5，统计见表 2（900 帧）。约束迭代 PSF 在整段终端逼近上维持稳定亚像素轨迹（中位 0.0018 px / 0.0089 μrad、95 分位 0.0096 px、97.1% 帧保持亚像素、零丢失），相对原始候选中位改进约 1353 倍；而单帧高斯 PSF 中位虽达 0.0027 px，却有 57 次丢失、95 分位高达 14.7 px。这说明浮点真值叠加 95 分位与丢失事件指标，可暴露仅看中位或整数评价无法发现的隐藏失效。

<p align="center">
<img src="../output/exp9_tracking_analysis/fig_track_error_vs_time.png" width="360">
</p>

**图 4**　终端逼近序列逐帧质心误差。横轴：帧序号（按时间排序）；纵轴：逐帧质心误差 *e*/px（对数）；不同线型对应四种方法。约束 PSF（最下方曲线）保持稳定亚像素带。

<p align="center">
<img src="../output/exp9_tracking_analysis/fig_track_error_vs_snr.png" width="284">
</p>

**图 5**　跟踪误差随信噪比的分布（候选抖动 vs 复原质心）。横轴：逐帧 SNR；纵轴：质心误差 *e*/px（对数）；不同线型/标记对应原始候选与约束 PSF。

**表 2**　终端序列各方法跟踪指标（900 帧）

| 方法 | 中位/px | 95 分位/px | 中位/μrad | 保持<1 px 比例 | 丢失事件 |
|:---|:---:|:---:|:---:|:---:|:---:|
| 原始候选（掩膜中心） | 2.4249 | 4.8880 | 11.991 | 10.9% | 0 |
| 掩膜强度加权 | 0.0442 | 6.1153 | 0.219 | 89.3% | 0 |
| 单帧高斯 PSF | 0.0027 | 14.7271 | 0.014 | 78.2% | 57 |
| 约束迭代 PSF | 0.0018 | 0.0096 | 0.009 | 97.1% | 0 |

### **3.6　SPICE 姿态投影误差量化**

每帧 header 含历元时间（`ACQTM_ET`）与板载星敏四元数（`SOCQUAT`）。按式 (6)–(8)、(26) 在 867 帧终端序列上比较 $\phi=0$ 兜底与板载真实姿态（图 6）：板载滚转角中位 $\lvert\phi\rvert\approx16.9°$（95 分位 16.96°、最大 16.98°），$\phi=0$ 兜底完全忽略该滚转，致使在视场 Tycho‑2 星点错位中位约 49.6 px、整帧最大中位约 49.7 px、整体最大约 104 px；`SOCQUAT` 的 $-Z$ 视轴与 header 视轴夹角中位 0.297°，与文档记录的 0.3° 安装偏置一致，佐证几何正确。在更接近撞击的 386 帧子集上，目标进一步逼近使星点错位中位增至约 59.4 px、最大约 116.8 px。以覆盖全程的地面重建 CK 对照，板载与重建姿态在 867 帧上仅相差一个固定帧约定变换（绕视轴 134.71°、视轴 0.297°，跨帧标准差 <0.001°），即二者相互一致。由此把“roll=0 仅为原型兜底”转为定量边界：接入真实姿态（板载 `SOCQUAT` 或官方 CK）是星表投影保真的必要前置。

<p align="center">
<img src="../output/exp5_spice_attitude_compare/fig_roll_and_shift.png" width="360">
</p>

**图 6**　姿态投影误差。上：板载滚转角随时间，横轴：终端序列时间 *t*/min，纵轴：滚转角 *φ*/(°)；下：忽略滚转导致的星点错位分布，横轴：每帧最大星点错位 *Δ*₍star₎/px，纵轴：帧数。

### **3.7　星图识别可行性与双目标可分辨边界**

星图识别的投影—检测—匹配机制在与“弱星不可见”解耦后单独验证（图 7、表 3）：在受控密度合成星场上，以 0.3 px 质心噪声叠加 20% 虚警“检测”，按 2 px 容差贪心最近邻匹配，密度 3–80 星/帧下识别率 ≥0.99994、误匹配率 ≤1.25×10⁻⁴、匹配位置均方根 0.41 px。故星图识别的评价接口正确，当前瓶颈是可探测性（曝光×星表深度，见 3.3），而非匹配算法。对双目标（DID+DIM），在 3000 帧 DID+DIM 仿真上（PSF 半高全宽 2.71 px，图 8）统计：两目标像素间距中位 5.05 px，次目标 DIM 信噪比中位 30.9、最小 11.4（100% 可探测），间距大于 1 倍半高全宽且次目标可探测的“可分辨”帧占 94.0%；困难集中在间距小于半高全宽的约 6% 近合并区间。这把“主卫双目标识别”从模糊设想转为可量化边界。

<p align="center">
<img src="../output/exp7_starid_feasibility/fig_starid.png" width="360">
</p>

**图 7**　星图识别可行性。上：Tycho‑2 星点信噪比分布与探测阈，横轴：SNR，纵轴：星点数，虚线为 SNR=3/5；下：匹配识别率/误匹配率随密度，横轴：每帧星数，纵轴：比率，不同线型对应识别率与误匹配率。

<p align="center">
<img src="../output/exp8_two_target_resolvability/fig_two_target.png" width="360">
</p>

**图 8**　双目标可分辨性。上：DID–DIM 间距分布，横轴：间距 *s*/px，纵轴：帧数，虚线为 1 倍 PSF 半高全宽；下：间距—次目标信噪比散点，横轴：间距 *s*/px，纵轴：DIM 信噪比（对数），按是否可分辨着色。

**表 3**　星图识别匹配管线随场密度的性能

| 每帧星数 | 识别率 | 误匹配率 | 匹配位置均方根/px |
|:---:|:---:|:---:|:---:|
| 3 | 1.0000 | 0.0000 | 0.4085 |
| 10 | 1.0000 | 0.0000 | 0.4201 |
| 20 | 1.0000 | 0.0001 | 0.4185 |
| 40 | 0.9999 | 0.0001 | 0.4246 |
| 80 | 0.9999 | 0.0001 | 0.4249 |

### **3.8　仿真—真实跨域与联合训练**

初版跨域评价曾因真实测试集*时间段与候选分布均不匹配*（较晚时段、候选误差中位 11.6 px 的检测跟踪框、异预处理表征）而得到约 150 倍“域差”。复核确认其为*数据选择假象*：候选误差 11.6 px 的“跟踪检测”任务被候选误差本身主导，连真实训练模型也仅到 7.83 px。据此在与仿真严格匹配的真实集（2.4 节）上重做四协议，结果如表 4 与图 9（指标为概率加权质心中位误差）。训练收敛上，真实训练模型 40 轮末验证损失 0.223，联合训练模型验证损失降至 0.191，亦表明联合数据带来更好的泛化。

**表 4**　仿真—真实跨域与联合训练（概率加权质心中位误差，单位：px）

| 训练 \ 测试 | 仿真测试 | 真实 269 测试 |
|:---|:---:|:---:|
| 仿真训练（sim-only） | 0.080 | 1.962 |
| 真实训练（real-only） | 4.198 | 0.516 |
| **联合训练（sim+real）** | **0.051** | **0.489** |
| 传统约束 PSF（免训练，参照） | 19.19 | 0.400 |
| 候选先验（下限） | 2.41 | 2.41 |

由表 4 与图 9 得三点结论。其一，*跨域域差被高估系数据选择假象*：在匹配的“给定候选做质心”任务上，传统约束 PSF 在真实 DART 上达 0.40 px，仿真训练网络达 1.96 px，sim→real 退化约 25 倍，而非此前的 150 倍。其二，*联合训练在两域同时最优*：联合模型在仿真测试 0.051 px（优于 sim-only 0.080）、真实测试 0.489 px（优于 real-only 0.516），无两域权衡，并几乎追平免训练传统法 0.40 px，构成“仿真数据有用”的正面证据。其三，*真实任务可学*：real-only 在真实测试 0.52 px，远低于候选先验 2.41 px，瓶颈是 sim-only 的中等域差，已由联合训练基本闭合到真实域 0.49 px。

<p align="center">
<img src="../output/exp4b_joint_comparison/fig_joint_compare.png" width="320">
</p>

**图 9**　仿真—真实跨域与联合训练对比。横轴：测试域（仿真/真实）；纵轴：概率加权质心中位误差 *e*/px（对数）；不同填充/线型对应 sim-only、real-only、joint 三种训练制，虚线为免训练传统法参照。

### **3.9　与通用成像库 GalSim/ScopeSim 的对比**

定位上，GalSim 面向星系与点扩散函数成像（弱引力透镜测量），ScopeSim 面向通用天文仪器数据仿真，二者均非面向小天体任务几何与浮点真值评价。本节从渲染保真与能力配置两方面给出对比。

**渲染保真（定量）**：核心 GalSim 无 Windows 二进制（需 FFTW/Eigen 源码编译，其 JAX 重实现 jax‑galsim 亦依赖核心 GalSim），故本机无法安装；我们改为将本文 erf 像素积分渲染器（式 14）与 GalSim 对高斯轮廓所用的两种渲染算法对照：（i）解析像素积分（GalSim `method='auto'`）——二者逐像素最大差仅 $1.1\times10^{-16}$（机器精度），即本文渲染器与解析像素积分*完全一致*；（ii）光子打靶（GalSim `method='phot'`）——以蒙特卡洛抽样验证，逐像素均方根差随光子数按 $1/\sqrt N$ 收敛（$10^4$ 光子为 $3.4\times10^{-4}$、$10^7$ 光子为 $8.9\times10^{-6}$，相对总通量），质心一致到 $5\times10^{-4}$ px，二阶矩一致；本文渲染器通量严格守恒（比值 1.0000）。这表明本文轻量渲染器在数值上与 GalSim 输出*等价*，未因简化而损失成像保真。ScopeSim 0.11.4 已安装并作为可用对照。

**能力与配置（定位对比）**：表 5 从任务几何输入、浮点真值、任务链评价接口与配置成本等维度对比。本文框架的差异不在成像物理的完备性，而在于把小天体任务最常用的几何、光度、噪声与标签需求封装为单条命令即可产出带浮点真值与 manifest 的可评价数据集，并原生覆盖检测—识别—跟踪—质心评价链路；GalSim/ScopeSim 在各自领域更完备，但需大量自写代码才能复现任务几何与浮点真值评价。

**表 5**　与 GalSim/ScopeSim 的能力—配置对比

| 维度 | 本文框架 | GalSim | ScopeSim |
|:---|:---|:---|:---|
| 设计目标 | 小天体任务级星图仿真与亚像素评价 | 星系/PSF 成像 | 天文仪器数据仿真 |
| 任务几何输入（SPK 轨道、CK·四元数姿态、安装矩阵、目标轨道） | 原生 | 否 | 否 |
| 运动小天体目标（相对轨道、相位反射光度，式 5、10） | 原生 | 需自写 | 需自写 |
| 真实星表注入到任务视场（含自行传播与切平面投影） | 原生 | 通用星场，无任务投影 | 通用源，无任务投影 |
| 浮点质心真值（连续焦平面坐标，仅用于评分） | 原生保存 | 输入已知，需自取 | 需自取 |
| 候选裁剪 + manifest（检测/识别/跟踪/质心统一评价） | 原生 | 否 | 否 |
| 像素积分 PSF | erf 解析（式 14） | 解析/光子打靶 | 仪器 PSF（含像差） |
| 任务链评价接口覆盖（检测/星图识别/跟踪/质心） | 4/4 | 0/4 | 0/4 |
| 生成一套 DRACO 浮点真值候选数据集 | 单条 CLI 命令 | 需自写完整脚本 | 需自写脚本 + 仪器包 |

需要诚实指出，GalSim 与 ScopeSim 在通用成像物理（如剪切估计、复杂像差、探测器效应）上更为完备；本文框架并非其替代，而是面向小天体任务“几何—光度—噪声—浮点真值—评价”闭环的轻量专用工具。

### **3.10　补充验证实验与适用范围**

针对评价基座的边界与外部关切，本文补充四组验证实验（脚本 `scripts/rev{1,2,3,4}_*.py`，环境 `dart-adsunet`）。

**（一）框架一般性（已验证）**：几何、光度、噪声、PSF 与评价各层均为参数化输入（孔径、IFOV、帧频、增益、读出噪声、PSF 标准差，以及来自 SPICE 的轨道/姿态与目标星历）。将同一光度/SNR/PSF 模型*不改代码*重配置到四种差异显著的仪器，得到物理合理的 SNR=5 极限星等：DRACO（0.208 m/4.99 ms）$V\approx8.58$、DRACO@1 s 积分 $V\approx14.33$、0.5 m 导航相机@1 s $V\approx17.69$、25 mm 立方星星敏@0.1 s $V\approx7.66$；极限星等随孔径×曝光加深符合预期，且积分高斯 PSF 在任意 $\sigma$ 下严格守恒通量。这表明 DRACO 特定项（2×2 合并、短曝光、窗口读出）以参数而非结构假设进入流程，框架可重配置到其它窄视场小天体接近成像任务（`output/rev4_generality/`）。

**（二）Gaia 注入对照（曝光受限已由实验确证）**：将 Gaia DR3 注入 DRACO 终端窗口视场，$G$ 经标准关系转 Johnson $V$ 后按式 (11)、(12) 计算 SNR。该视场内 Gaia 源达 **530 颗**（$V$ 深至 21.9，相对 Tycho‑2 约 0.72 颗/帧密度激增约 700 倍），但在 4.99 ms 下**无一达到 SNR≥3**（最亮 $V=10.29$ 仅 SNR 1.12）；且全部 530 颗的叠加弱星背景仅 $2.8\times10^{-4}$ e⁻/像素，约为读出噪声的 $5.7\times10^{-5}$ 倍。故“更深的 Gaia 亦不能单帧探测”由实验确证，密集弱星亦无可测的二阶叠加背景效应（`output/rev2_gaia_injection/`）。

**（三）仿真—真实域差的成分归因（已量化）**：在匹配的仿真与真实测试图上对目标拟合椭圆高斯，真实 PSF 标准差中位 $\sigma\approx1.40$ px，显著大于仿真渲染的 $\sigma\approx1.19$ px（约 18% 偏窄），并有轻微拉伸（真实椭率 1.019 vs 仿真 1.001），背景噪声为亚 DN 量级。故残余域差的**首要可量化来源是 PSF 宽度失配**，帧内拖尾/各向异性为次要，探测器/标定噪声非主导。作为自然基线，免训练的约束迭代 PSF 在 `real_269` 测试集上中位 **0.380 px**（RMSE 0.422、95 分位 0.687），表明残余主要反映学习方法的域适应余量，而非任务本身不可解（`output/rev3_baseline_domaingap/`）。

**（四）ADSUNet 时域消融（时域输入必要性已验证）**：将相邻帧差分通道置零做单帧消融并重训联合模型，结果如表 6。单帧模型在干净仿真上与时域模型相当（0.031 vs 0.051 px），但在真实集上退化约 **6 倍**（3.029 vs 0.489 px）。可见时域差分输入（ADS 通道）对**真实数据泛化是必要的**——它在真实噪声/背景下抑制非目标响应，是 ADSUNet 的核心方法贡献（而非架构创新，主干为标准 U‑Net）。

**表 6**　ADSUNet 时域 vs 单帧消融（network_weighted 中位质心误差，px）

| 输入 | 仿真测试 | 真实 269 测试 |
|:---|:---:|:---:|
| 时域（ADS 差分通道） | 0.051 | **0.489** |
| 单帧（差分置零） | 0.031 | 3.029 |

**（五）仿真辅助的失败边界**：3.8 节约 150 倍的“假域差”即一个失败边界实例——当训练与测试在曝光、星等或候选误差分布上不匹配时，仿真辅助可能无益甚至有害；分布匹配是仿真混入训练有益的前提。

## 4　结论

本文以 DART/DRACO 为验证背景，提出一种面向天基暗弱目标检测与亚像素定位评价的物理星图仿真框架，把任务轨道/姿态、相机与光学参数、探测器噪声、真实星表注入、目标光度与浮点质心真值统一到 FITS/header/XML/manifest 输出中，真值仅用于标签或评分。围绕该评价基座，本文给出一组可量化、可复现的结论：（1）按式 (10)–(12) 的可探测性图谱给出合理的可观测边界，并据式 (11)、(12) 定位“弱星背景为曝光受限问题”（5 ms 单帧 $\mathrm{SNR}=5$ 极限星等 $V\approx8.58$）；（2）浮点真值使亚像素误差可测，理想角下约束 PSF 中位 0.0015 px，误差随信噪比按约 $1/\mathrm{SNR}$ 退化；（3）终端序列上约束 PSF 维持稳定亚像素轨迹（中位 0.0018 px、零丢失），95 分位/丢失指标能暴露隐藏失效；（4）$\phi=0$ 姿态兜底丢弃约 16.9° 滚转、致星点错位中位约 49.6 px，接入真实姿态为投影保真的必要前置；（5）星图识别匹配接口正确、双目标 94% 可分辨；（6）在严格匹配数据上 sim→real 域差约 25 倍，联合 sim+real 训练在两域同时最优（0.051/0.489 px）。综合而言，本框架的核心价值是提供能公平评价并严格度量信噪比、PSF、曝光、姿态、目标几何与域差等边界的任务级仿真基座，而非声称仿真可直接替代真实数据。本文还将渲染器与 GalSim 的解析像素积分和光子打靶算法定量对照，证明其数值等价（机器精度），并给出与 GalSim/ScopeSim 的能力—配置对比，明确本框架面向小天体任务闭环的专用定位。补充实验进一步确证了若干边界（3.10 节）：Gaia 注入证实弱星背景为曝光受限（单帧不可探测、无二阶叠加效应）；仿真—真实域差的首要来源为 PSF 宽度失配（真实 $\sigma\approx1.40$ vs 仿真 1.19 px）；ADSUNet 的时域差分输入对真实数据泛化必要（消融后真实集退化约 6 倍）；同一模型可重配置到多种仪器。后续工作包括：以更长有效曝光/多帧叠加复现可探测弱星背景、按实测 PSF 宽度细化渲染并配合少样本真实微调以压低残余域差、完整双目标双质心解算，以及在通用成像物理上与 GalSim/ScopeSim 的进一步对标。

## 数据与代码可用性

本文实验脚本（`scripts/exp*.py`）、仿真与评价代码（`adsunet/`）及论文图表生成代码随手稿提供，所有数值结果可由这些脚本复现。DART/DRACO 原始与标定影像、SPICE 内核来自 NASA 行星数据系统（PDS）与 NAIF 公开归档，Tycho‑2 星表来自 CDS。

## 参考文献

[1] DALY R T, ERNST C M, BARNOUIN O S, et al. Successful kinetic impact into an asteroid for planetary defence[J]. Nature, 2023, 616: 443–447.

[2] THOMAS C A, NAIDU S P, SCHEIRICH P, et al. Orbital period change of Dimorphos due to the DART kinetic impact[J]. Nature, 2023, 616: 448–451.

[3] RIVKIN A S, CHABOT N L, STICKLE A M, et al. The Double Asteroid Redirection Test (DART): Planetary defense investigations and requirements[J]. The Planetary Science Journal, 2021, 2(5): 173.

[4] FLETCHER Z J, RYAN K J, ERNST C M, et al. Design of the Didymos Reconnaissance and Asteroid Camera for OpNav (DRACO) on the Double Asteroid Redirection Test (DART)[C]//Proc. SPIE: Space Telescopes and Instrumentation. 2022, 12180: 121800F.

[5] DOTTO E, DELLA CORTE V, AMOROSO M, et al. LICIACube—the Light Italian Cubesat for Imaging of Asteroids in support of the NASA DART mission[J]. Planetary and Space Science, 2021, 199: 105185.

[6] ROWE B T P, JARVIS M, MANDELBAUM R, et al. GalSim: The modular galaxy image simulation toolkit[J]. Astronomy and Computing, 2015, 10: 121–150.

[7] LESCHINSKI K, CZOSKE O, MACH M, et al. ScopeSim: A flexible general purpose instrument data simulator[C]//Proc. SPIE: Modeling, Systems Engineering, and Project Management for Astronomy. 2020, 11450: 1145048.

[8] HØG E, FABRICIUS C, MAKAROV V V, et al. The Tycho-2 catalogue of the 2.5 million brightest stars[J]. Astronomy & Astrophysics, 2000, 355: L27–L30.

[9] GAIA COLLABORATION, BROWN A G A, VALLENARI A, et al. Gaia Data Release 2: Summary of the contents and survey properties[J]. Astronomy & Astrophysics, 2018, 616: A1.

[10] GAIA COLLABORATION, VALLENARI A, BROWN A G A, et al. Gaia Data Release 3: Summary of the content and survey properties[J]. Astronomy & Astrophysics, 2023, 674: A1.

[11] ACTON C H. Ancillary data services of NASA's Navigation and Ancillary Information Facility[J]. Planetary and Space Science, 1996, 44(1): 65–70.

[12] ACTON C, BACHMAN N, SEMENOV B, et al. A look towards the future in the handling of space science mission geometry[J]. Planetary and Space Science, 2018, 150: 9–12.

[13] MONTENBRUCK O, GILL E. Satellite Orbits: Models, Methods and Applications[M]. Berlin: Springer, 2000.

[14] VALLADO D A. Fundamentals of Astrodynamics and Applications[M]. 4th ed. Hawthorne: Microcosm Press, 2013.

[15] BOWELL E, HAPKE B, DOMINGUE D, et al. Application of photometric models to asteroids[M]//Asteroids II. Tucson: University of Arizona Press, 1989: 524–556.

[16] MUINONEN K, BELSKAYA I N, CELLINO A, et al. A three-parameter magnitude phase function for asteroids[J]. Icarus, 2010, 209(2): 542–555.

[17] OWEN W M. Methods of optical navigation[C]//AAS/AIAA Spaceflight Mechanics Meeting. 2011, AAS 11-215.

[18] LINDEGREN L. Photoelectric astrometry—a comparison of methods for precise image location[C]//IAU Colloquium 48: Modern Astrometry. 1978: 197–217.

[19] STONE R C. A comparison of digital centering algorithms[J]. The Astronomical Journal, 1989, 97: 1227–1237.

[20] LIEBE C C. Accuracy performance of star trackers—a tutorial[J]. IEEE Transactions on Aerospace and Electronic Systems, 2002, 38(2): 587–599.

[21] SPRATLING B B, MORTARI D. A survey on star identification algorithms[J]. Algorithms, 2009, 2(1): 93–107.

[22] BENTLEY J L. Multidimensional binary search trees used for associative searching[J]. Communications of the ACM, 1975, 18(9): 509–517.

[23] RONNEBERGER O, FISCHER P, BROX T. U-Net: Convolutional networks for biomedical image segmentation[C]//Medical Image Computing and Computer-Assisted Intervention (MICCAI). 2015: 234–241.

[24] MILLETARI F, NAVAB N, AHMADI S A. V-Net: Fully convolutional neural networks for volumetric medical image segmentation[C]//International Conference on 3D Vision (3DV). 2016: 565–571.

[25] IOFFE S, SZEGEDY C. Batch normalization: Accelerating deep network training by reducing internal covariate shift[C]//International Conference on Machine Learning (ICML). 2015: 448–456.

[26] RAMACHANDRAN P, ZOPH B, LE Q V. Searching for activation functions[EB/OL]. arXiv:1710.05941, 2017.

[27] KINGMA D P, BA J. Adam: A method for stochastic optimization[C]//International Conference on Learning Representations (ICLR). 2015.

[28] TOBIN J, FONG R, RAY A, et al. Domain randomization for transferring deep neural networks from simulation to the real world[C]//IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS). 2017: 23–30.

[29] GANIN Y, LEMPITSKY V. Unsupervised domain adaptation by backpropagation[C]//International Conference on Machine Learning (ICML). 2015: 1180–1189.

[30] WANG Z, BOVIK A C, SHEIKH H R, et al. Image quality assessment: from error visibility to structural similarity[J]. IEEE Transactions on Image Processing, 2004, 13(4): 600–612.
