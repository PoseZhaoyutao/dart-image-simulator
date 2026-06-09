from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "docs" / "RAW_POINT_TARGET_PROCESSING_PAPER_zh.md"
OUT_DIR = ROOT / "output" / "doc"
DOCX_PATH = OUT_DIR / "RAW_POINT_TARGET_PROCESSING_PAPER_zh.docx"

FIGURES = {
    "图 1.": ROOT / "output" / "raw_cal_point_targets_100" / "summary" / "contact_sheet_12_examples.png",
    "图 2.": ROOT / "output" / "raw_cal_point_targets_100" / "compare_png" / "050_dart_0401919415_01424_02_zoom.png",
    "图 3.": ROOT / "output" / "raw_cal_point_targets_100" / "summary" / "detection_snr_area.png",
}


def set_run_font(run, east_asia: str = "宋体", latin: str = "Times New Roman") -> None:
    run.font.name = latin
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east_asia)


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def configure_styles(doc: Document) -> None:
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(10.5)

    for name, size, bold in [
        ("Title", 16, True),
        ("Heading 1", 14, True),
        ("Heading 2", 12, True),
        ("Heading 3", 11, True),
    ]:
        style = styles[name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体" if bold else "宋体")
        style.font.size = Pt(size)
        style.font.bold = bold


def add_paragraph(doc: Document, text: str, style: str | None = None, align=None) -> None:
    p = doc.add_paragraph(style=style)
    if align is not None:
        p.alignment = align
    p.paragraph_format.first_line_indent = Cm(0.74) if style is None else None
    p.paragraph_format.line_spacing = 1.2
    run = p.add_run(text)
    set_run_font(run)


def add_code_block(doc: Document, lines: list[str]) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.6)
    p.paragraph_format.right_indent = Cm(0.3)
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(3)
    for i, line in enumerate(lines):
        if i:
            p.add_run("\n")
        run = p.add_run(line)
        run.font.name = "Consolas"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        run.font.size = Pt(9)


def add_markdown_table(doc: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            cell = table.cell(r, c)
            cell.text = ""
            p = cell.paragraphs[0]
            run = p.add_run(text.strip())
            set_run_font(run)
            if r == 0:
                run.bold = True
                set_cell_shading(cell, "E7EEF8")
    doc.add_paragraph()


def maybe_add_figure(doc: Document, caption: str) -> bool:
    caption_key = caption.replace("**", "").strip()
    for prefix, image_path in FIGURES.items():
        if caption_key.startswith(prefix) and image_path.exists():
            doc.add_picture(str(image_path), width=Cm(15.5))
            cap = doc.add_paragraph()
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = cap.add_run(caption_key)
            set_run_font(run)
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor(80, 80, 80)
            return True
    return False


def build() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    text = MD_PATH.read_text(encoding="utf-8")
    doc = Document()
    configure_styles(doc)

    section = doc.sections[0]
    section.top_margin = Cm(2.3)
    section.bottom_margin = Cm(2.3)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)

    lines = text.splitlines()
    i = 0
    code: list[str] | None = None
    table_rows: list[list[str]] | None = None
    while i < len(lines):
        raw = lines[i]
        line = raw.strip()

        if code is not None:
            if line.startswith("```"):
                add_code_block(doc, code)
                code = None
            else:
                code.append(raw)
            i += 1
            continue

        if line.startswith("```"):
            code = []
            i += 1
            continue

        if line.startswith("|") and line.endswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= {"-", ":", " "} for c in cells):
                i += 1
                continue
            if table_rows is None:
                table_rows = []
            table_rows.append(cells)
            i += 1
            continue
        if table_rows is not None:
            add_markdown_table(doc, table_rows)
            table_rows = None

        if not line:
            i += 1
            continue

        if line.startswith("# "):
            p = doc.add_paragraph(style="Title")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(line[2:].strip())
            set_run_font(run, east_asia="黑体")
        elif line.startswith("## "):
            add_paragraph(doc, line[3:].strip(), style="Heading 1")
        elif line.startswith("### "):
            add_paragraph(doc, line[4:].strip(), style="Heading 2")
        elif line.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            run = p.add_run(line[2:].strip())
            set_run_font(run)
        elif line[0:2].isdigit() and ". " in line[:4]:
            p = doc.add_paragraph(style="List Number")
            run = p.add_run(line.split(". ", 1)[1].strip())
            set_run_font(run)
        elif maybe_add_figure(doc, line):
            pass
        else:
            add_paragraph(doc, line)
        i += 1

    if table_rows is not None:
        add_markdown_table(doc, table_rows)

    doc.save(DOCX_PATH)
    return DOCX_PATH


if __name__ == "__main__":
    print(build())
