"""Evaluation metrics for OCR accuracy, hallucination rate, and Word report formatting compliance."""

from io import BytesIO
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt


REQUIRED_SECTIONS = [
    "Project Overview",
    "Scope of Work",
    "Project Objectives",
    "Proposed Methodology",
    "Implementation Timeline",
    "Additional Information",
]


def _levenshtein_distance(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    """Compute edit distance between two character strings or word sequences."""
    len_a, len_b = len(seq_a), len(seq_b)
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a

    prev = list(range(len_b + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr = [i]
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate (CER) after normalizing whitespace."""
    ref_norm = re.sub(r"\s+", " ", reference or "").strip()
    hyp_norm = re.sub(r"\s+", " ", hypothesis or "").strip()
    if not ref_norm:
        return 0.0 if not hyp_norm else 1.0
    return round(_levenshtein_distance(ref_norm, hyp_norm) / len(ref_norm), 4)


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate (WER) after normalizing whitespace."""
    ref_words = re.sub(r"\s+", " ", reference or "").strip().split()
    hyp_words = re.sub(r"\s+", " ", hypothesis or "").strip().split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return round(_levenshtein_distance(ref_words, hyp_words) / len(ref_words), 4)


def verify_docx_formatting(docx_bytes: bytes | BytesIO) -> dict:
    """Audit a generated .docx report against the required title, heading, body, and table specs."""
    stream = BytesIO(docx_bytes) if isinstance(docx_bytes, (bytes, bytearray)) else docx_bytes
    stream.seek(0)
    doc = Document(stream)

    issues: list[str] = []
    if not doc.paragraphs:
        return {"compliant": False, "issues": ["Document contains no paragraphs."], "headings": []}

    title_p = doc.paragraphs[0]
    if title_p.alignment != WD_ALIGN_PARAGRAPH.CENTER:
        issues.append("Project title is not centered.")
    if not title_p.runs:
        issues.append("Project title has no formatted text runs.")
    else:
        run = title_p.runs[0]
        if run.font.size != Pt(16):
            issues.append(f"Project title size is {run.font.size}, expected 16 pt.")
        if not run.bold:
            issues.append("Project title is not bold.")

    found_headings: list[str] = []
    for paragraph in doc.paragraphs[1:]:
        text = paragraph.text.strip()
        if not text:
            continue
        if paragraph.style and paragraph.style.name == "Heading 1":
            found_headings.append(text)
            for run in paragraph.runs:
                if run.font.size != Pt(14):
                    issues.append(f"Heading '{text}' size is {run.font.size}, expected 14 pt.")
                if not run.bold:
                    issues.append(f"Heading '{text}' is not bold.")
        else:
            for run in paragraph.runs:
                if run.font.size != Pt(11):
                    issues.append(f"Body text '{text[:30]}' size is {run.font.size}, expected 11 pt.")

    if found_headings != REQUIRED_SECTIONS:
        issues.append(f"Section headings {found_headings} do not match {REQUIRED_SECTIONS}.")

    if not doc.tables:
        issues.append("Implementation Timeline table is missing.")
    else:
        table = doc.tables[0]
        for r_idx, row in enumerate(table.rows):
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        if run.font.size != Pt(11):
                            issues.append(f"Table cell at row {r_idx} is not 11 pt.")
                        if r_idx == 0 and not run.bold:
                            issues.append("Timeline header cell is not bold.")

    return {
        "compliant": len(issues) == 0,
        "issues": issues,
        "headings": found_headings,
        "table_rows": len(doc.tables[0].rows) if doc.tables else 0,
    }
