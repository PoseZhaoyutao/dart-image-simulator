"""Build the Chinese manual from its maintained Markdown source."""

from __future__ import annotations

from dataclasses import dataclass
import html
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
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
SOURCE = PACKAGE / "docs" / "USER_MANUAL_zh.md"
DOCX_OUT = (
    ROOT
    / "output"
    / "doc"
    / "dart_image_simulator"
    / "dart_image_simulator_manual_zh.docx"
)
PDF_OUT = (
    ROOT
    / "output"
    / "pdf"
    / "dart_image_simulator"
    / "dart_image_simulator_manual_zh.pdf"
)
PAGE_MARKER = "<!-- PAGE -->"
IMAGE_RE = re.compile(r"^!\[(?P<caption>.*)]\((?P<path>.*)\)$")


@dataclass(frozen=True)
class Element:
    kind: str
    value: object


def _flush_paragraph(buffer: list[str], elements: list[Element]) -> None:
    if buffer:
        elements.append(Element("paragraph", " ".join(part.strip() for part in buffer)))
        buffer.clear()


def _parse_table(lines: list[str], start: int) -> tuple[list[list[str]], int]:
    rows = []
    index = start
    while index < len(lines) and lines[index].strip().startswith("|"):
        cells = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
        if not all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
            rows.append(cells)
        index += 1
    return rows, index


def _parse_page(text: str) -> list[Element]:
    lines = text.strip().splitlines()
    elements: list[Element] = []
    paragraph: list[str] = []
    code_lines: list[str] = []
    in_code = False
    index = 0
    while index < len(lines):
        raw = lines[index]
        stripped = raw.strip()
        if stripped.startswith("```"):
            if in_code:
                elements.append(Element("code", "\n".join(code_lines)))
                code_lines.clear()
                in_code = False
            else:
                _flush_paragraph(paragraph, elements)
                in_code = True
            index += 1
            continue
        if in_code:
            code_lines.append(raw)
            index += 1
            continue
        if not stripped:
            _flush_paragraph(paragraph, elements)
            index += 1
            continue
        image_match = IMAGE_RE.match(stripped)
        if image_match:
            _flush_paragraph(paragraph, elements)
            image_path = (SOURCE.parent / image_match.group("path")).resolve()
            elements.append(
                Element(
                    "image",
                    (image_path, image_match.group("caption")),
                )
            )
            index += 1
            continue
        if stripped.startswith("|"):
            _flush_paragraph(paragraph, elements)
            rows, index = _parse_table(lines, index)
            elements.append(Element("table", rows))
            continue
        heading = re.match(r"^(#{1,3})\s+(.*)$", stripped)
        if heading:
            _flush_paragraph(paragraph, elements)
            elements.append(Element(f"h{len(heading.group(1))}", heading.group(2)))
            index += 1
            continue
        if re.match(r"^[-*]\s+", stripped):
            _flush_paragraph(paragraph, elements)
            elements.append(Element("bullet", re.sub(r"^[-*]\s+", "", stripped)))
            index += 1
            continue
        if re.match(r"^\d+\.\s+", stripped):
            _flush_paragraph(paragraph, elements)
            elements.append(Element("number", re.sub(r"^\d+\.\s+", "", stripped)))
            index += 1
            continue
        paragraph.append(stripped)
        index += 1
    _flush_paragraph(paragraph, elements)
    if code_lines:
        elements.append(Element("code", "\n".join(code_lines)))
    return elements


def parse_manual() -> list[list[Element]]:
    pages = SOURCE.read_text(encoding="utf-8").split(PAGE_MARKER)
    if len(pages) != 10:
        raise ValueError(f"manual must define exactly 10 pages, found {len(pages)}")
    return [_parse_page(page) for page in pages]


def _set_docx_font(run, size: float, *, bold: bool = False, code: bool = False) -> None:
    font = "Consolas" if code else "Microsoft YaHei"
    run.font.name = font
    run._element.get_or_add_rPr().rFonts.set(
        qn("w:eastAsia"),
        "Microsoft YaHei",
    )
    run.font.size = Pt(size)
    run.font.bold = bold


def _add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run("天基图像仿真 Space-Based Image Simulation  |  ")
    _set_docx_font(run, 8)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    paragraph._p.append(field)
    tail = paragraph.add_run(" / 10")
    _set_docx_font(tail, 8)


def _docx_table(document: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    width = max(len(row) for row in rows)
    table = document.add_table(rows=len(rows), cols=width)
    table.style = "Table Grid"
    for row_index, values in enumerate(rows):
        for column_index in range(width):
            value = values[column_index] if column_index < len(values) else ""
            cell = table.cell(row_index, column_index)
            cell.text = value
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(0)
                for run in paragraph.runs:
                    _set_docx_font(run, 7.6, bold=row_index == 0)


def build_docx(pages: list[list[Element]]) -> None:
    DOCX_OUT.parent.mkdir(parents=True, exist_ok=True)
    document = Document()
    section = document.sections[0]
    section.page_height = Cm(29.7)
    section.page_width = Cm(21.0)
    section.top_margin = Cm(1.25)
    section.bottom_margin = Cm(1.35)
    section.left_margin = Cm(1.45)
    section.right_margin = Cm(1.45)
    document.styles["Normal"].paragraph_format.space_after = Pt(3)
    _add_page_number(section.footer.paragraphs[0])

    for page_index, elements in enumerate(pages):
        for element in elements:
            if element.kind in {"h1", "h2", "h3"}:
                paragraph = document.add_paragraph()
                paragraph.alignment = (
                    WD_ALIGN_PARAGRAPH.CENTER
                    if page_index == 0 and element.kind == "h1"
                    else WD_ALIGN_PARAGRAPH.LEFT
                )
                sizes = {"h1": 20, "h2": 15, "h3": 10.5}
                _set_docx_font(
                    paragraph.add_run(str(element.value)),
                    sizes[element.kind],
                    bold=True,
                )
                paragraph.paragraph_format.space_before = Pt(3)
                paragraph.paragraph_format.space_after = Pt(5)
            elif element.kind == "paragraph":
                paragraph = document.add_paragraph()
                paragraph.paragraph_format.line_spacing = 1.05
                _set_docx_font(paragraph.add_run(str(element.value)), 8.8)
            elif element.kind in {"bullet", "number"}:
                style = "List Bullet" if element.kind == "bullet" else "List Number"
                paragraph = document.add_paragraph(style=style)
                paragraph.paragraph_format.space_after = Pt(1)
                _set_docx_font(paragraph.add_run(str(element.value)), 8.5)
            elif element.kind == "code":
                paragraph = document.add_paragraph()
                paragraph.paragraph_format.left_indent = Cm(0.35)
                paragraph.paragraph_format.space_before = Pt(2)
                paragraph.paragraph_format.space_after = Pt(3)
                _set_docx_font(
                    paragraph.add_run(str(element.value)),
                    7.2,
                    code=True,
                )
            elif element.kind == "table":
                _docx_table(document, element.value)
            elif element.kind == "image":
                image_path, caption = element.value
                if image_path.is_file():
                    document.add_picture(str(image_path), width=Cm(14.3))
                    document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                    caption_paragraph = document.add_paragraph()
                    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    _set_docx_font(caption_paragraph.add_run(f"图：{caption}"), 7.5)
        if page_index < len(pages) - 1:
            document.add_page_break()
    document.save(DOCX_OUT)


def _pdf_text(value: object) -> str:
    return html.escape(str(value)).replace("\n", "<br/>")


def _pdf_header_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("SimHei", 7.5)
    canvas.setFillColor(colors.HexColor("#526068"))
    canvas.drawString(14 * mm, 8 * mm, "天基图像仿真 Space-Based Image Simulation")
    canvas.drawRightString(196 * mm, 8 * mm, f"{doc.page} / 10")
    canvas.restoreState()


def _pdf_image(path: Path, caption: str, body_style: ParagraphStyle):
    figure = Image(str(path))
    max_width = 150 * mm
    max_height = 54 * mm
    scale = min(max_width / figure.imageWidth, max_height / figure.imageHeight)
    figure.drawWidth = figure.imageWidth * scale
    figure.drawHeight = figure.imageHeight * scale
    caption_style = ParagraphStyle(
        "Caption",
        parent=body_style,
        fontSize=7.2,
        leading=9,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#526068"),
    )
    return [Spacer(1, 3), figure, Paragraph(_pdf_text(f"图：{caption}"), caption_style)]


def build_pdf(pages: list[list[Element]]) -> None:
    PDF_OUT.parent.mkdir(parents=True, exist_ok=True)
    font_path = Path(r"C:\Windows\Fonts\simhei.ttf")
    if not font_path.is_file():
        font_path = Path(r"C:\Windows\Fonts\msyh.ttc")
    pdfmetrics.registerFont(TTFont("SimHei", str(font_path)))
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle(
        "H1",
        parent=styles["Title"],
        fontName="SimHei",
        fontSize=20,
        leading=25,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#182126"),
        spaceAfter=5,
    )
    h2 = ParagraphStyle(
        "H2",
        parent=styles["Heading1"],
        fontName="SimHei",
        fontSize=14.5,
        leading=18,
        textColor=colors.HexColor("#182126"),
        spaceAfter=4,
    )
    h3 = ParagraphStyle(
        "H3",
        parent=styles["Heading2"],
        fontName="SimHei",
        fontSize=10,
        leading=13,
        textColor=colors.HexColor("#263238"),
        spaceBefore=2,
        spaceAfter=2,
    )
    body = ParagraphStyle(
        "Body",
        parent=styles["BodyText"],
        fontName="SimHei",
        fontSize=8.3,
        leading=11.2,
        textColor=colors.HexColor("#263238"),
        spaceAfter=3,
    )
    bullet = ParagraphStyle(
        "Bullet",
        parent=body,
        leftIndent=11,
        firstLineIndent=-7,
        bulletIndent=2,
        spaceAfter=1,
    )
    code = ParagraphStyle(
        "Code",
        parent=body,
        fontName="Courier",
        fontSize=6.8,
        leading=8.5,
        leftIndent=5,
        borderColor=colors.HexColor("#b8c1c5"),
        borderWidth=0.4,
        borderPadding=4,
        backColor=colors.HexColor("#eef1f2"),
        spaceAfter=3,
    )

    document = SimpleDocTemplate(
        str(PDF_OUT),
        pagesize=A4,
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=11 * mm,
        bottomMargin=12 * mm,
    )
    story = []
    for page_index, elements in enumerate(pages):
        number_index = 0
        for element in elements:
            if element.kind == "h1":
                story.append(Paragraph(_pdf_text(element.value), h1))
            elif element.kind == "h2":
                story.append(Paragraph(_pdf_text(element.value), h2))
            elif element.kind == "h3":
                story.append(Paragraph(_pdf_text(element.value), h3))
            elif element.kind == "paragraph":
                story.append(Paragraph(_pdf_text(element.value), body))
            elif element.kind == "bullet":
                story.append(Paragraph(_pdf_text(element.value), bullet, bulletText="•"))
            elif element.kind == "number":
                number_index += 1
                story.append(
                    Paragraph(
                        _pdf_text(element.value),
                        bullet,
                        bulletText=f"{number_index}.",
                    )
                )
            elif element.kind == "code":
                story.append(Paragraph(_pdf_text(element.value), code))
            elif element.kind == "table":
                rows = element.value
                if rows:
                    table = Table(rows, repeatRows=1, hAlign="LEFT")
                    table.setStyle(
                        TableStyle(
                            [
                                ("FONTNAME", (0, 0), (-1, -1), "SimHei"),
                                ("FONTSIZE", (0, 0), (-1, -1), 6.8),
                                ("LEADING", (0, 0), (-1, -1), 8.6),
                                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263238")),
                                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#9aa7ad")),
                                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0f3f3")]),
                                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                                ("TOPPADDING", (0, 0), (-1, -1), 2),
                                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                            ]
                        )
                    )
                    story.extend([table, Spacer(1, 3)])
            elif element.kind == "image":
                image_path, caption = element.value
                if image_path.is_file():
                    story.extend(_pdf_image(image_path, caption, body))
        if page_index < len(pages) - 1:
            story.append(PageBreak())
    document.build(
        story,
        onFirstPage=_pdf_header_footer,
        onLaterPages=_pdf_header_footer,
    )


def main() -> int:
    pages = parse_manual()
    build_docx(pages)
    build_pdf(pages)
    print(DOCX_OUT)
    print(PDF_OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
