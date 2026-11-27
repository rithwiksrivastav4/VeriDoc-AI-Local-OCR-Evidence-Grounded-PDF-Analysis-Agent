"""Formatted Microsoft Word (.docx) report generator complying with assessment specifications."""

from io import BytesIO

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from src.schemas import ProjectReport


_FONT_NAME = "Calibri"
_DARK_TEXT = RGBColor(0x11, 0x18, 0x27)
_HEADER_BG_HEX = "1B365D"
_ALT_ROW_BG_HEX = "F4F7FA"
_WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def _style_run(
    run,
    size_pt: int,
    bold: bool = False,
    color: RGBColor = _DARK_TEXT,
) -> None:
    """Apply consistent font face, point size, weight, and color to a run."""
    run.font.name = _FONT_NAME
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.font.color.rgb = color


def _set_cell_shading(cell, fill_hex: str) -> None:
    """Apply solid background fill shading to a Word table cell."""
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tc_pr.append(shd)


def _add_section_heading(doc: Document, text: str) -> None:
    """Add a 14 pt bold section heading with explicit style and run formatting."""
    heading = doc.add_heading(level=1)
    heading.paragraph_format.space_before = Pt(12)
    heading.paragraph_format.space_after = Pt(4)
    run = heading.add_run(text)
    _style_run(run, size_pt=14, bold=True, color=_DARK_TEXT)


def _add_body_paragraph(doc: Document, text: str, bullet: bool = False) -> None:
    """Add an 11 pt body paragraph (optionally bulleted) with explicit run formatting."""
    style_name = "List Bullet" if bullet else "Normal"
    paragraph = doc.add_paragraph(style=style_name)
    paragraph.paragraph_format.space_after = Pt(4)
    paragraph.paragraph_format.line_spacing = 1.15
    run = paragraph.add_run(text)
    _style_run(run, size_pt=11, bold=False, color=_DARK_TEXT)


def _render_narrative_section(doc: Document, report: ProjectReport, title: str, field: str) -> None:
    """Render a narrative section using consolidated summaries when available or verified facts."""
    _add_section_heading(doc, title)

    summary_text = report.section_summaries.get(field, "").strip()
    if summary_text:
        lines = [line.strip() for line in summary_text.splitlines() if line.strip()]
        use_bullets = field != "project_overview" and len(lines) > 1
        for line in lines:
            _add_body_paragraph(doc, line, bullet=use_bullets)
        return

    facts = getattr(report, field)
    if not facts:
        _add_body_paragraph(doc, "Not specified in the document.")
        return

    use_bullets = field != "project_overview" and len(facts) > 1
    for fact in facts:
        _add_body_paragraph(doc, fact.content, bullet=use_bullets)


def generate_report(report: ProjectReport) -> BytesIO:
    """Generate a professionally formatted Word (.docx) report from a validated ProjectReport."""
    doc = Document()

    for section in doc.sections:
        section.top_margin = Inches(0.85)
        section.bottom_margin = Inches(0.85)
        section.left_margin = Inches(0.85)
        section.right_margin = Inches(0.85)

    normal = doc.styles["Normal"]
    normal.font.name = _FONT_NAME
    normal.font.size = Pt(11)
    normal.font.color.rgb = _DARK_TEXT

    if "List Bullet" in doc.styles:
        bullet_style = doc.styles["List Bullet"]
        bullet_style.font.name = _FONT_NAME
        bullet_style.font.size = Pt(11)
        bullet_style.font.color.rgb = _DARK_TEXT

    heading_style = doc.styles["Heading 1"]
    heading_style.font.name = _FONT_NAME
    heading_style.font.size = Pt(14)
    heading_style.font.bold = True
    heading_style.font.color.rgb = _DARK_TEXT

    # Centered, 16 pt, bold Project Name.
    title_paragraph = doc.add_paragraph()
    title_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_paragraph.paragraph_format.space_after = Pt(14)
    title_run = title_paragraph.add_run(report.project_name or "Not specified")
    _style_run(title_run, size_pt=16, bold=True, color=_DARK_TEXT)

    for title, field in (
        ("Project Overview", "project_overview"),
        ("Scope of Work", "scope_of_work"),
        ("Project Objectives", "project_objectives"),
        ("Proposed Methodology", "proposed_methodology"),
    ):
        _render_narrative_section(doc, report, title, field)

    # Implementation Timeline Table.
    _add_section_heading(doc, "Implementation Timeline")
    table = doc.add_table(rows=1, cols=4)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    col_widths = [Inches(0.6), Inches(3.2), Inches(1.3), Inches(1.7)]
    headers = ["S.No", "Activity", "Duration", "Deadline"]
    for idx, label in enumerate(headers):
        cell = table.rows[0].cells[idx]
        cell.width = col_widths[idx]
        _set_cell_shading(cell, _HEADER_BG_HEX)
        paragraph = cell.paragraphs[0]
        paragraph.paragraph_format.space_before = Pt(3)
        paragraph.paragraph_format.space_after = Pt(3)
        run = paragraph.add_run(label)
        _style_run(run, size_pt=11, bold=True, color=_WHITE)

    timeline_rows = report.implementation_timeline
    if not timeline_rows:
        row_cells = table.add_row().cells
        values = ["1", "Not specified", "Not specified", "Not specified"]
        for idx, value in enumerate(values):
            row_cells[idx].width = col_widths[idx]
            paragraph = row_cells[idx].paragraphs[0]
            run = paragraph.add_run(value)
            _style_run(run, size_pt=11, bold=False, color=_DARK_TEXT)
    else:
        for row_num, item in enumerate(timeline_rows, start=1):
            row_cells = table.add_row().cells
            values = [str(row_num), item.activity, item.duration, item.deadline]
            for idx, value in enumerate(values):
                row_cells[idx].width = col_widths[idx]
                if row_num % 2 == 0:
                    _set_cell_shading(row_cells[idx], _ALT_ROW_BG_HEX)
                paragraph = row_cells[idx].paragraphs[0]
                paragraph.paragraph_format.space_before = Pt(2)
                paragraph.paragraph_format.space_after = Pt(2)
                run = paragraph.add_run(value)
                _style_run(run, size_pt=11, bold=False, color=_DARK_TEXT)

    _render_narrative_section(doc, report, "Additional Information", "additional_information")

    output = BytesIO()
    doc.save(output)
    output.seek(0)
    return output
