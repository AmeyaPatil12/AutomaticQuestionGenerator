"""
EXPORT: write an ExportDoc (see paper_builder.py) as TXT, DOCX or PDF.

Each function returns `bytes`, so Streamlit can offer them directly through
`st.download_button`.
"""

from __future__ import annotations

import io
from typing import List
from xml.sax.saxutils import escape

from modules.paper_builder import ExportDoc, numbered
from modules.models import LETTERS, Question
from utils.config import QT_MCQ
from utils.helpers import pdf_safe

MIME = {
    "txt": "text/plain",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "pdf": "application/pdf",
}


def _answer_line(q: Question) -> str:
    return q.answer_display


def _marks_text(q: Question) -> str:
    return f"[{q.marks}]"


# =========================================================================== #
# TXT
# =========================================================================== #
def to_txt(doc: ExportDoc) -> bytes:
    width = 78
    lines: List[str] = []
    lines.append(doc.title.upper().center(width))
    if doc.subtitle:
        lines.append(doc.subtitle.center(width))
    lines.append("=" * width)
    for label, value in doc.meta:
        lines.append(f"{label}: {value}")
    lines.append("-" * width)
    if doc.instructions:
        lines.append("INSTRUCTIONS")
        for i, text in enumerate(doc.instructions, 1):
            lines.append(f"  {i}. {text}")
        lines.append("-" * width)

    for section in doc.sections:
        lines.append("")
        header = section.title + (f"   ({section.marks} marks)" if doc.show_marks else "")
        lines.append(header)
        if section.description and not doc.key_only:
            lines.append(f"({section.description})")
        lines.append("")
        for offset, q in enumerate(section.questions):
            number = section.start_number + offset
            if doc.key_only:
                lines.append(f"{number}. {_answer_line(q)}")
                if q.explanation:
                    lines.append(f"     Explanation: {q.explanation}")
                continue
            mark = f"  {_marks_text(q)}" if doc.show_marks else ""
            lines.append(f"Q{number}. {q.question}{mark}")
            if q.qtype == QT_MCQ:
                for i, option in enumerate(q.options):
                    lines.append(f"     {LETTERS[i]}) {option}")
            elif doc.show_marks and q.qtype != "Fill in the Blank" and q.qtype != "True / False":
                lines.append("     ______________________________________________")
            if doc.show_answers:
                lines.append(f"     Answer: {_answer_line(q)}")
                if q.explanation:
                    lines.append(f"     Explanation: {q.explanation}")
                lines.append(f"     [{q.qtype} | {q.difficulty}]")
            lines.append("")
    lines.append("=" * width)
    if doc.footer:
        lines.append(doc.footer)
    return "\n".join(lines).encode("utf-8")


# =========================================================================== #
# DOCX
# =========================================================================== #
def _add_page_number(paragraph) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    run = paragraph.add_run()
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind:
            element = OxmlElement("w:fldChar")
            element.set(qn("w:fldCharType"), kind)
        else:
            element = OxmlElement("w:instrText")
            element.set(qn("xml:space"), "preserve")
            element.text = text
        run._r.append(element)


def to_docx(doc: ExportDoc) -> bytes:
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
    from docx.shared import Cm, Pt, RGBColor

    document = Document()
    section = document.sections[0]
    section.left_margin = section.right_margin = Cm(2.2)
    section.top_margin = section.bottom_margin = Cm(2.0)

    normal = document.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)

    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run(doc.title)
    run.bold = True
    run.font.size = Pt(18)
    run.font.color.rgb = RGBColor(0x14, 0x21, 0x3D)
    if doc.subtitle:
        sub = document.add_paragraph()
        sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
        sub_run = sub.add_run(doc.subtitle)
        sub_run.font.size = Pt(12)

    if doc.meta:
        table = document.add_table(rows=0, cols=2)
        table.style = "Light Grid Accent 1"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i in range(0, len(doc.meta), 2):
            cells = table.add_row().cells
            for j in range(2):
                if i + j < len(doc.meta):
                    label, value = doc.meta[i + j]
                    cells[j].text = ""
                    p = cells[j].paragraphs[0]
                    r1 = p.add_run(f"{label}: ")
                    r1.bold = True
                    p.add_run(value)
        document.add_paragraph()

    if doc.instructions:
        heading = document.add_paragraph()
        heading_run = heading.add_run("General Instructions")
        heading_run.bold = True
        heading_run.font.size = Pt(12)
        for text in doc.instructions:
            document.add_paragraph(text, style="List Number")

    usable_width = section.page_width - section.left_margin - section.right_margin

    for sec in doc.sections:
        heading = document.add_paragraph()
        heading.paragraph_format.space_before = Pt(14)
        heading.paragraph_format.keep_with_next = True
        h_run = heading.add_run(sec.title + (f"  ({sec.marks} marks)" if doc.show_marks else ""))
        h_run.bold = True
        h_run.font.size = Pt(13)
        h_run.font.color.rgb = RGBColor(0x2B, 0x4A, 0xCB)
        if sec.description and not doc.key_only:
            note = document.add_paragraph()
            note_run = note.add_run(sec.description)
            note_run.italic = True
            note_run.font.size = Pt(10)
            note.paragraph_format.keep_with_next = True

        for offset, q in enumerate(sec.questions):
            number = sec.start_number + offset
            p = document.add_paragraph()
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.keep_with_next = q.qtype == QT_MCQ
            if doc.key_only:
                n = p.add_run(f"{number}.  ")
                n.bold = True
                p.add_run(_answer_line(q))
                if q.explanation:
                    ex = document.add_paragraph()
                    ex.paragraph_format.left_indent = Cm(0.8)
                    ex_run = ex.add_run(q.explanation)
                    ex_run.italic = True
                    ex_run.font.size = Pt(9.5)
                continue
            p.paragraph_format.tab_stops.add_tab_stop(usable_width, WD_TAB_ALIGNMENT.RIGHT)
            n = p.add_run(f"Q{number}.  ")
            n.bold = True
            p.add_run(q.question)
            if doc.show_marks:
                p.add_run(f"\t{_marks_text(q)}").bold = True
            if q.qtype == QT_MCQ:
                for i, option in enumerate(q.options):
                    op = document.add_paragraph(f"{LETTERS[i]})  {option}")
                    op.paragraph_format.left_indent = Cm(1.0)
                    op.paragraph_format.space_after = Pt(0)
            if doc.show_answers:
                ap = document.add_paragraph()
                ap.paragraph_format.left_indent = Cm(1.0)
                a_run = ap.add_run(f"Answer: {_answer_line(q)}")
                a_run.bold = True
                a_run.font.color.rgb = RGBColor(0x1F, 0x7A, 0x4D)
                tag = ap.add_run(f"   [{q.qtype} | {q.difficulty}]")
                tag.font.size = Pt(9)
                if q.explanation:
                    ep = document.add_paragraph()
                    ep.paragraph_format.left_indent = Cm(1.0)
                    e_run = ep.add_run(q.explanation)
                    e_run.italic = True
                    e_run.font.size = Pt(9.5)

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer_run = footer.add_run(f"{doc.footer}   |   Page ")
    footer_run.font.size = Pt(8)
    _add_page_number(footer)

    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


# =========================================================================== #
# PDF
# =========================================================================== #
def to_pdf(doc: ExportDoc) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_RIGHT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (HRFlowable, KeepTogether, Paragraph, SimpleDocTemplate,
                                    Spacer, Table, TableStyle)

    def P(text: str) -> str:
        return escape(pdf_safe(text))

    ink = colors.HexColor("#14213D")
    accent = colors.HexColor("#2B4ACB")
    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("t", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=18,
                             textColor=ink, alignment=TA_CENTER, spaceAfter=2)
    s_sub = ParagraphStyle("s", parent=styles["Normal"], fontSize=11, alignment=TA_CENTER, spaceAfter=6)
    s_h = ParagraphStyle("h", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12.5,
                         textColor=accent, spaceBefore=12, spaceAfter=2)
    s_note = ParagraphStyle("n", parent=styles["Italic"], fontSize=9, textColor=colors.grey, spaceAfter=6)
    s_q = ParagraphStyle("q", parent=styles["Normal"], fontSize=10.5, leading=14.5)
    s_marks = ParagraphStyle("m", parent=s_q, alignment=TA_RIGHT, fontName="Helvetica-Bold")
    s_opt = ParagraphStyle("o", parent=s_q, leftIndent=26, leading=13.5)
    s_ans = ParagraphStyle("a", parent=s_q, leftIndent=26, textColor=colors.HexColor("#1F7A4D"),
                           fontName="Helvetica-Bold", spaceBefore=2)
    s_exp = ParagraphStyle("e", parent=s_q, leftIndent=26, fontSize=9, leading=12, textColor=colors.HexColor("#444444"),
                           fontName="Helvetica-Oblique")
    s_instr = ParagraphStyle("i", parent=s_q, leftIndent=14, fontSize=10, leading=13)

    story = [Paragraph(P(doc.title), s_title)]
    if doc.subtitle:
        story.append(Paragraph(P(doc.subtitle), s_sub))
    story.append(HRFlowable(width="100%", thickness=1.2, color=ink, spaceBefore=4, spaceAfter=8))

    if doc.meta:
        rows, pair = [], []
        for label, value in doc.meta:
            pair.append(Paragraph(f"<b>{P(label)}:</b> {P(value)}", s_q))
            if len(pair) == 2:
                rows.append(pair)
                pair = []
        if pair:
            rows.append(pair + [""])
        table = Table(rows, colWidths=[8.4 * cm, 8.4 * cm])
        table.setStyle(TableStyle([
            ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#9AA5C0")),
            ("INNERGRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#C9D0E3")),
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F3F5FB")),
            ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story += [table, Spacer(1, 8)]

    if doc.instructions:
        story.append(Paragraph("<b>General Instructions</b>", s_q))
        for i, text in enumerate(doc.instructions, 1):
            story.append(Paragraph(f"{i}. {P(text)}", s_instr))
        story.append(Spacer(1, 4))

    for sec in doc.sections:
        title = P(sec.title) + (f"  <font size=10 color='#555555'>({sec.marks} marks)</font>" if doc.show_marks else "")
        block = [Paragraph(title, s_h)]
        if sec.description and not doc.key_only:
            block.append(Paragraph(P(sec.description), s_note))
        story.append(KeepTogether(block))
        for offset, q in enumerate(sec.questions):
            number = sec.start_number + offset
            if doc.key_only:
                items = [Paragraph(f"<b>{number}.</b> {P(_answer_line(q))}", s_q)]
                if q.explanation:
                    items.append(Paragraph(P(q.explanation), s_exp))
                items.append(Spacer(1, 4))
                story.append(KeepTogether(items))
                continue
            q_par = Paragraph(f"<b>Q{number}.</b> {P(q.question)}", s_q)
            if doc.show_marks:
                row = Table([[q_par, Paragraph(P(_marks_text(q)), s_marks)]], colWidths=[15.0 * cm, 1.8 * cm])
                row.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                                         ("LEFTPADDING", (0, 0), (-1, -1), 0),
                                         ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
                items = [row]
            else:
                items = [q_par]
            if q.qtype == QT_MCQ:
                for i, option in enumerate(q.options):
                    items.append(Paragraph(f"{LETTERS[i]})&nbsp;&nbsp;{P(option)}", s_opt))
            elif doc.show_marks and q.qtype not in ("Fill in the Blank", "True / False") and not doc.show_answers:
                items.append(Spacer(1, 22))
            if doc.show_answers:
                items.append(Paragraph(f"Answer: {P(_answer_line(q))} "
                                       f"<font size=8 color='#777777'>[{P(q.qtype)} | {q.difficulty}]</font>", s_ans))
                if q.explanation:
                    items.append(Paragraph(P(q.explanation), s_exp))
            items.append(Spacer(1, 6))
            story.append(KeepTogether(items))

    def decorate(canvas, document):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.grey)
        canvas.drawString(2 * cm, 1.1 * cm, pdf_safe(doc.footer))
        canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {document.page}")
        canvas.restoreState()

    buffer = io.BytesIO()
    SimpleDocTemplate(buffer, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                      bottomMargin=1.8 * cm, title=pdf_safe(doc.title),
                      author="Automatic Question Generation System").build(
        story, onFirstPage=decorate, onLaterPages=decorate)
    return buffer.getvalue()


def render(doc: ExportDoc, fmt: str) -> bytes:
    """Render `doc` as 'txt', 'docx' or 'pdf'."""
    return {"txt": to_txt, "docx": to_docx, "pdf": to_pdf}[fmt](doc)
