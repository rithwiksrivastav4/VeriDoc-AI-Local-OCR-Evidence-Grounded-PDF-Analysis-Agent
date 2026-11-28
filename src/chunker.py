"""Heading-aware document chunking preserving tables and cross-page section context."""

import re


_NUMBERED_HEADING_RE = re.compile(r"^\s*(?:\d+(?:\.\d+)*|[A-Za-z])[.)]?\s+[A-Z][^\n]{2,80}:?\s*$")
_KNOWN_HEADING_RE = re.compile(
    r"^(?:project\s+(?:overview|background|objectives?|scope)|scope\s+of\s+work|"
    r"terms\s+of\s+reference|functional\s+requirements|technical\s+requirements|"
    r"expected\s+(?:outcomes|outputs\s+and\s+deliverables)|"
    r"proposed\s+methodology|technical\s+approach|implementation\s+(?:plan|timeline|schedule)|"
    r"delivery\s+schedule|milestones|key\s+deliverables|additional\s+information|"
    r"timeframe|duration\s+of\s+the\s+work|system\s+general\s+technical\s+description|"
    r"key\s+personnel|supporting\s+personnel|criteria\s+for\s+selection[^\n]*)\b[:\s-]*$",
    re.IGNORECASE,
)


def _is_heading(block: str) -> bool:
    """Detect whether a single-line block represents a section heading."""
    stripped = block.strip()
    if not stripped or "\n" in stripped or stripped.startswith("[TABLE]") or stripped.startswith("|"):
        return False
    if stripped.endswith((";", ".", "]")) and not _KNOWN_HEADING_RE.match(stripped):
        return False
    words = stripped.split()
    if len(words) > 12:
        return False
    if _KNOWN_HEADING_RE.match(stripped) or _NUMBERED_HEADING_RE.match(stripped):
        return True
    alpha_chars = [ch for ch in stripped if ch.isalpha()]
    if len(alpha_chars) >= 4 and stripped == stripped.upper():
        return True
    return False


def _split_structural_units(text: str) -> list[str]:
    """Split page text into paragraphs while keeping [TABLE]...[/TABLE] blocks intact."""
    units: list[str] = []
    current_lines: list[str] = []
    in_table = False

    for line in text.splitlines():
        stripped = line.strip()
        if stripped == "[TABLE]":
            if current_lines:
                units.append("\n".join(current_lines).strip())
                current_lines = []
            in_table = True
            current_lines.append(stripped)
        elif stripped == "[/TABLE]" and in_table:
            current_lines.append(stripped)
            units.append("\n".join(current_lines).strip())
            current_lines = []
            in_table = False
        elif in_table:
            current_lines.append(stripped)
        elif not stripped:
            if current_lines:
                units.append("\n".join(current_lines).strip())
                current_lines = []
        else:
            if _is_heading(stripped) and current_lines:
                units.append("\n".join(current_lines).strip())
                current_lines = [stripped]
            elif _is_heading(stripped):
                units.append(stripped)
            else:
                current_lines.append(stripped)

    if current_lines:
        units.append("\n".join(current_lines).strip())
    return [unit for unit in units if unit]


def _word_slice_unit(unit: str, chunk_size: int, overlap: int) -> list[str]:
    """Fallback word-level sliding window when a single unit exceeds chunk_size."""
    words = unit.split()
    slices: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        slices.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return slices


def create_chunks(pages: list[dict], chunk_size: int = 500, overlap: int = 80) -> list[dict]:
    """Create overlapping structural chunks retaining source page numbers and heading context."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk overlap")

    chunks: list[dict] = []
    active_heading = ""

    for page in pages:
        page_text = page.get("text", "").strip()
        if not page_text:
            continue

        units = _split_structural_units(page_text)
        current_units: list[str] = []
        current_words = 0
        chunk_heading = active_heading

        def flush_chunk() -> None:
            nonlocal current_units, current_words, chunk_heading
            if not current_units:
                return
            chunks.append(
                {
                    "chunk_id": len(chunks) + 1,
                    "page_number": page["page_number"],
                    "heading_context": chunk_heading,
                    "text": "\n\n".join(current_units),
                }
            )
            # Carry trailing overlap words into the next chunk within the same page.
            tail_words = " ".join(current_units).split()[-overlap:] if overlap > 0 else []
            if tail_words:
                tail_text = " ".join(tail_words)
                current_units = [tail_text]
                current_words = len(tail_words)
            else:
                current_units = []
                current_words = 0
            chunk_heading = active_heading

        for unit in units:
            if _is_heading(unit):
                active_heading = unit
                if not current_units:
                    chunk_heading = active_heading

            unit_words = len(unit.split())
            if unit_words > chunk_size:
                if current_units and (
                    not chunks
                    or chunks[-1]["page_number"] != page["page_number"]
                    or current_words > overlap
                ):
                    flush_chunk()
                for part in _word_slice_unit(unit, chunk_size, overlap):
                    chunks.append(
                        {
                            "chunk_id": len(chunks) + 1,
                            "page_number": page["page_number"],
                            "heading_context": active_heading,
                            "text": part,
                        }
                    )
                current_units = []
                current_words = 0
                chunk_heading = active_heading
                continue

            if current_units and current_words + unit_words > chunk_size:
                flush_chunk()

            current_units.append(unit)
            current_words += unit_words

        if current_units:
            # Avoid emitting a trailing chunk that only duplicates the previous overlap tail.
            if not chunks or chunks[-1]["page_number"] != page["page_number"] or current_words > overlap:
                chunks.append(
                    {
                        "chunk_id": len(chunks) + 1,
                        "page_number": page["page_number"],
                        "heading_context": chunk_heading,
                        "text": "\n\n".join(current_units),
                    }
                )

    return chunks
