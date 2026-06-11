"""Build the Chinese user manual as DOCX and a deterministic 10-page PDF."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "dart_image_simulator"
DOCX_OUT = ROOT / "output" / "doc" / "dart_image_simulator" / "dart_image_simulator_manual_zh.docx"
PDF_OUT = ROOT / "output" / "pdf" / "dart_image_simulator" / "dart_image_simulator_manual_zh.pdf"
FIG_LONG = ROOT / "output" / "dart_image_simulator_examples" / "long_exposure_90ms" / "reference_vs_simulation.png"
FIG_PSF = ROOT / "output" / "dart_image_simulator_examples" / "psf_comparison" / "psf_models.png"
FIG_SHORT = ROOT / "output" / "dart_image_simulator_examples" / "short_exposure" / "images" / "frame_0000.png"
FIG_GUI = ROOT / "output" / "playwright" / "dart_sim_gui_desktop.png"


PAGES = [
    {
        "title": "DART/DRACO 浮点图像仿真器",
        "subtitle": "输入输出规范、PSF、多目标、SPICE、CLI 与 Streamlit GUI 使用说明书",
        "paragraphs": [
            "版本 0.1.0｜2026-06-11",
            "适用于小天体光学导航、小目标检测、浮点训练数据生成和整帧相机响应研究。",
            "本软件在独立目录 dart_image_simulator 中实现，不修改原有 ADSUNet 仿真与训练文件。",
        ],
        "image": FIG_LONG,
    },
    {
        "title": "1  软件边界与统一数据流",
        "paragraphs": [
            "所有入口最终归一化为同一份不可变 SimulationConfig。Python、CLI 和 GUI 不各自实现仿真逻辑，因此相同 YAML、随机种子和软件版本应产生相同结果。",
            "浮点坐标与浮点电子数贯穿场景和 PSF 阶段；仅在探测器配置启用 quantize 时执行 ADC 取整。科学 FITS 始终以 float32 写出。",
        ],
        "bullets": [
            "prepare_config：处理模板、星表、惯性方向和 SPICE 几何。",
            "Simulator：执行多目标曝光积分与 PSF 叠加。",
            "detector：执行噪声、固定图样、增益、偏置、饱和和 ADC。",
            "write_run：写出 FITS、PNG、TIFF、目标/恒星真值与摘要。",
        ],
        "code": "YAML / Python / GUI\n  -> prepare_config\n  -> Simulator\n  -> detector\n  -> FITS + images + truth",
    },
    {
        "title": "2  输入模式与接口约束",
        "paragraphs": [
            "输入模式由 input_mode 指定。模板和 SPICE 模式会在仿真前显式校验依赖；不存在静默退回虚构几何的行为。",
        ],
        "table": [
            ["模式", "主要输入", "推荐用途"],
            ["direct", "浮点像素坐标、电子数", "算法单元测试、训练样本"],
            ["physical", "光学参数、星等、探测器", "灵敏度与曝光分析"],
            ["preset", "发布的 YAML 预设", "结果复现与教学"],
            ["template", "真实 FITS 元数据", "匹配尺寸、曝光与窗口"],
            ["spice", "SPK/CK/FK/IK/SCLK/LSK", "任务星历、安装矩阵与姿态"],
        ],
        "code": "input_mode: template\ntemplate:\n  path: path/to/template.fits",
    },
    {
        "title": "3  相机、光学与曝光",
        "paragraphs": [
            "长度单位固定为 m，像元尺寸为 um，配置曝光可用 ms，内部统一转换为 s；目标坐标为 pixel 且允许小数。DRACO 示例采用 1024×1024、13 um 像元、2.6283343 m 焦距和 0.20828 m 口径。",
            "曝光支持单值、序列和扫描。多帧共用场景定义，随机种子按帧号递增，以兼顾可复现性与帧间独立噪声。",
        ],
        "table": [
            ["配置形式", "示例", "内部结果"],
            ["exposure_ms", "5", "0.005 s 单帧"],
            ["sequence_ms", "[1, 5, 20]", "三帧序列"],
            ["sweep_ms", "[1, 5, 20, 90]", "显式曝光扫描"],
        ],
        "code": "exposure:\n  sweep_ms: [1, 5, 20, 90]",
        "image": FIG_SHORT,
    },
    {
        "title": "4  PSF 模型与浮点目标",
        "paragraphs": [
            "所有 PSF 都按总电子数归一化。gaussian_integrated 对像元面积积分，适合亚像素位置；椭圆高斯和 Moffat 用于非对称或长翼系统；Airy 尺度由波长、焦距、口径和像元尺寸计算；motion 在曝光期间累积轨迹。",
        ],
        "table": [
            ["模型", "关键参数", "典型用途"],
            ["gaussian_integrated", "sigma_px", "默认点目标"],
            ["gaussian_elliptical", "sigma_x/y、angle", "像差或失焦"],
            ["moffat", "alpha、beta", "长翼 PSF"],
            ["airy", "wavelength + optics", "衍射极限研究"],
            ["motion", "dx、dy、steps", "曝光拖影"],
        ],
        "image": FIG_PSF,
    },
    {
        "title": "5  探测器与 90 ms 整帧仿真",
        "paragraphs": [
            "探测器链包含光子泊松噪声、暗电流、PRNU、增益、偏置、行/列固定图样、上下半帧读出偏置、读出噪声、热像元、饱和与可选 ADC。",
            "90.003543 ms 预设采用参数化读出结构，而非复制参考图像像素。竖向列纹、上下读出区域差、稀疏异常亮点和目标 PSF 共同形成附件类整帧形态。",
        ],
        "table": [
            ["指标", "参考帧", "校准仿真"],
            ["中位数 / DN", "251", "251"],
            ["鲁棒噪声 / DN", "20.7564", "20.7564"],
            ["列中位数标准差 / DN", "12.7768", "约 12.77"],
            ["行中位数标准差 / DN", "9.3363", "约 9.36"],
            ["10σ 亮像素", "22", "22"],
        ],
        "image": FIG_LONG,
    },
    {
        "title": "6  多目标、轨迹与星表",
        "paragraphs": [
            "同一帧可包含任意数量目标和恒星。kind=target 写入 targets.csv，kind=star 写入 stars.csv。重叠目标仍分别保存浮点真值，并标记最近距离与 blended 状态。",
            "投影星表 CSV 至少包含 name、x、y；亮度可由 apparent_magnitude、signal_electrons 或 signal_electrons_per_s 给出。无外部星表时可生成固定种子的稀疏随机星场。",
        ],
        "code": "catalog:\n  mode: random_pixel\n  count: 26\n  magnitude_range: [8.5, 12.5]\n  seed: 20260627",
        "table": [
            ["位置模型", "输入"],
            ["fixed_pixel", "x、y"],
            ["pixel_trajectory", "frame、x、y 序列"],
            ["inertial_direction", "惯性三向量 + 3×3 变换"],
            ["spice", "目标 ID + 任务内核"],
        ],
    },
    {
        "title": "7  SPICE 星历、安装矩阵与姿态",
        "paragraphs": [
            "SPICE 模式读取观测器星历、目标星历、FK/IK 安装与仪器定义、CK 姿态、SCLK 和 LSK 时间系统。视线由惯性系转换到相机系，再按焦距和像元尺寸投影。",
            "若目标提供半径和反照率但未直接给亮度，程序会利用目标至太阳距离、观测距离、相位角和 Lambert/HG/线性相位律估算视星等。",
            "必须先运行 preflight。缺失内核会按绝对路径完整列出并终止。",
        ],
        "code": "python tools/spice_preflight.py --meta-kernel path/to/dart.tm\npython examples/simulate_spice_scene.py --config configs/spice_multi_target.yaml",
        "table": [
            ["字段", "示例"],
            ["observer", "-135"],
            ["camera_frame", "DART_DRACO"],
            ["inertial_frame", "J2000"],
            ["aberration", "LT+S"],
            ["epoch_utc", "2022-09-26T23:14:00"],
        ],
    },
    {
        "title": "8  Python API、CLI 与 Streamlit GUI",
        "paragraphs": [
            "三个入口共用 prepare_config 和 Simulator。GUI 是面向科研使用的紧凑工作台，包含相机/曝光、PSF/探测器、多目标、模板/星表/SPICE 四个页签，并提供配置校验、内核检查、运行、真值查看和文件下载。",
        ],
        "code": "from dart_sim import Simulator, prepare_config\nfrom dart_sim.io import write_run\n\ncfg = prepare_config('configs/long_exposure_90ms.yaml')\nresult = Simulator(cfg).run()\nwrite_run(result, 'output/run_90ms')\n\n# CLI\ndart-sim simulate --config configs/short_exposure.yaml --output-dir output/run\nstreamlit run app.py",
        "bullets": [
            "GUI 下载的 YAML 可直接交给 CLI 复现。",
            "SPICE 模式先检查 meta-kernel，再解析 UTC 与姿态。",
            "大尺寸整帧建议固定随机种子并记录软件版本。",
        ],
        "image": FIG_GUI,
    },
    {
        "title": "9  输出、查看、训练与开源规范",
        "paragraphs": [
            "FITS 是科学产品，PNG/TIFF 是经过百分位拉伸的显示产品，不能作为定量测光真值。训练程序应读取 float32 FITS，并结合 targets.csv、stars.csv 和 YAML 保留完整可追溯性。",
        ],
        "code": "run/\n|-- fits/frame_0000.fits\n|-- images/frame_0000.png\n|-- images/frame_0000.tiff\n|-- truth/targets.csv\n|-- truth/stars.csv\n`-- summary.json\n\npython examples/view_fits.py output/run/fits/frame_0000.fits",
        "bullets": [
            "发布数据时保存随机种子、配置、版本、kernel 清单和 SHA-256。",
            "新增 PSF 必须测试总通量归一化；新增噪声模型必须测试固定种子复现。",
            "不得提交受限任务内核或专有星表；只记录来源、下载步骤和校验值。",
            "项目采用 BSD-3-Clause，可用于教学、研究与二次开发。",
        ],
    },
]


def _docx_font(run, size: float = 10.5, bold: bool = False) -> None:
    run.font.name = "Microsoft YaHei"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    run.font.size = Pt(size)
    run.font.bold = bold


def _build_docx() -> None:
    DOCX_OUT.parent.mkdir(parents=True, exist_ok=True)
    document = Document()
    section = document.sections[0]
    section.page_height = Cm(29.7)
    section.page_width = Cm(21.0)
    section.top_margin = Cm(1.7)
    section.bottom_margin = Cm(1.6)
    section.left_margin = Cm(1.8)
    section.right_margin = Cm(1.8)
    styles = document.styles
    styles["Normal"].font.name = "Microsoft YaHei"
    styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    styles["Normal"].font.size = Pt(10.5)

    for page_index, page in enumerate(PAGES):
        title = document.add_paragraph()
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER if page_index == 0 else WD_ALIGN_PARAGRAPH.LEFT
        run = title.add_run(page["title"])
        _docx_font(run, 24 if page_index == 0 else 17, True)
        if page.get("subtitle"):
            subtitle = document.add_paragraph()
            subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
            _docx_font(subtitle.add_run(page["subtitle"]), 13)
        for text in page.get("paragraphs", []):
            paragraph = document.add_paragraph()
            paragraph.paragraph_format.space_after = Pt(6)
            _docx_font(paragraph.add_run(text), 10.5)
        for text in page.get("bullets", []):
            paragraph = document.add_paragraph(style="List Bullet")
            _docx_font(paragraph.add_run(text), 10)
        if page.get("table"):
            rows = page["table"]
            table = document.add_table(rows=len(rows), cols=len(rows[0]))
            table.style = "Table Grid"
            for r, values in enumerate(rows):
                for c, value in enumerate(values):
                    cell = table.cell(r, c)
                    cell.text = str(value)
                    for paragraph in cell.paragraphs:
                        for run in paragraph.runs:
                            _docx_font(run, 9, r == 0)
        if page.get("code"):
            paragraph = document.add_paragraph()
            paragraph.paragraph_format.left_indent = Cm(0.5)
            paragraph.paragraph_format.space_before = Pt(6)
            run = paragraph.add_run(page["code"])
            run.font.name = "Consolas"
            run.font.size = Pt(8.5)
        image = page.get("image")
        if image and Path(image).exists():
            document.add_picture(str(image), width=Inches(6.4))
            document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        footer = section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        footer.text = "DART/DRACO 浮点图像仿真器说明书"
        for run in footer.runs:
            _docx_font(run, 8)
        if page_index < len(PAGES) - 1:
            document.add_page_break()
    document.save(DOCX_OUT)


def _pdf_header_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("SimHei", 8)
    canvas.setFillColor(colors.HexColor("#526068"))
    canvas.drawString(18 * mm, 11 * mm, "DART/DRACO 浮点图像仿真器说明书")
    canvas.drawRightString(192 * mm, 11 * mm, f"第 {doc.page} 页 / 共 10 页")
    canvas.restoreState()


def _build_pdf() -> None:
    PDF_OUT.parent.mkdir(parents=True, exist_ok=True)
    pdfmetrics.registerFont(TTFont("SimHei", r"C:\Windows\Fonts\simhei.ttf"))
    styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "ChineseTitle",
        parent=styles["Title"],
        fontName="SimHei",
        fontSize=24,
        leading=31,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#182126"),
        spaceAfter=8,
    )
    heading = ParagraphStyle(
        "ChineseHeading",
        parent=styles["Heading1"],
        fontName="SimHei",
        fontSize=17,
        leading=23,
        textColor=colors.HexColor("#182126"),
        spaceAfter=8,
    )
    body = ParagraphStyle(
        "ChineseBody",
        parent=styles["BodyText"],
        fontName="SimHei",
        fontSize=10.3,
        leading=16,
        textColor=colors.HexColor("#263238"),
        spaceAfter=6,
    )
    bullet = ParagraphStyle(
        "ChineseBullet",
        parent=body,
        leftIndent=14,
        firstLineIndent=-9,
        bulletIndent=4,
    )
    code = ParagraphStyle(
        "Code",
        parent=body,
        fontName="Courier",
        fontSize=8,
        leading=11,
        leftIndent=8,
        borderColor=colors.HexColor("#b8c1c5"),
        borderWidth=0.5,
        borderPadding=6,
        backColor=colors.HexColor("#eef1f2"),
    )
    doc = SimpleDocTemplate(
        str(PDF_OUT),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=15 * mm,
        bottomMargin=17 * mm,
    )
    story = []
    for page_index, page in enumerate(PAGES):
        story.append(Paragraph(page["title"], title if page_index == 0 else heading))
        if page.get("subtitle"):
            subtitle = ParagraphStyle(
                "Subtitle",
                parent=body,
                fontSize=13,
                leading=19,
                alignment=TA_CENTER,
                textColor=colors.HexColor("#455a64"),
            )
            story.append(Paragraph(page["subtitle"], subtitle))
            story.append(Spacer(1, 8))
        for text in page.get("paragraphs", []):
            story.append(Paragraph(text, body))
        for text in page.get("bullets", []):
            story.append(Paragraph(text, bullet, bulletText="•"))
        if page.get("table"):
            rows = page["table"]
            table = Table(rows, repeatRows=1, hAlign="LEFT")
            table.setStyle(
                TableStyle(
                    [
                        ("FONTNAME", (0, 0), (-1, -1), "SimHei"),
                        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                        ("LEADING", (0, 0), (-1, -1), 12),
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263238")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#9aa7ad")),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0f3f3")]),
                        ("LEFTPADDING", (0, 0), (-1, -1), 5),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            story.extend([Spacer(1, 5), table, Spacer(1, 6)])
        if page.get("code"):
            escaped = (
                page["code"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br/>")
            )
            story.append(Paragraph(escaped, code))
        image = page.get("image")
        if image and Path(image).exists():
            max_width = 170 * mm
            max_height = 95 * mm
            figure = Image(str(image))
            scale = min(max_width / figure.imageWidth, max_height / figure.imageHeight)
            figure.drawWidth = figure.imageWidth * scale
            figure.drawHeight = figure.imageHeight * scale
            story.extend([Spacer(1, 6), figure])
        if page_index < len(PAGES) - 1:
            story.append(PageBreak())
    doc.build(story, onFirstPage=_pdf_header_footer, onLaterPages=_pdf_header_footer)


def main() -> int:
    _build_docx()
    _build_pdf()
    print(DOCX_OUT)
    print(PDF_OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
