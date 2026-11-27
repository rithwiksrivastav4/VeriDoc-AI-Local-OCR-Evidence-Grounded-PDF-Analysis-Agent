"""Text normalization and cross-page recurring header/footer cleaning."""

from collections import Counter
import math
import re


_PAGE_NUMBER_LINE_RE = re.compile(
    r"(?im)^\s*(?:page\s+\d+(?:\s*(?:of|/)\s*\d+)?|[-–—]?\s*\d+\s*[-–—]?|\d+\s*/\s*\d+)\s*$"
)
_HYPHEN_WRAP_RE = re.compile(r"([a-z]{2,})-\n([a-z]{2,})")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _header_footer_signature(line: str) -> str:
    """Normalize a boundary line so varying page digits map to the same template."""
    normalized = re.sub(r"\d+", "#", line.strip())
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.casefold()


def clean_text(text: str) -> str:
    """Clean OCR/PDF artifacts from a single page while preserving meaningful structure."""
    if not text:
        return ""
    cleaned = text.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned)
    cleaned = _HYPHEN_WRAP_RE.sub(r"\1\2", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)

    lines = []
    for raw_line in cleaned.split("\n"):
        stripped = raw_line.strip()
        if not stripped:
            lines.append("")
            continue
        if _PAGE_NUMBER_LINE_RE.match(stripped):
            continue
        lines.append(stripped)

    joined = "\n".join(lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def detect_recurring_headers_footers(pages: list[dict]) -> set[str]:
    """Identify recurring top/bottom boundary line signatures across multi-page PDFs."""
    if len(pages) < 3:
        return set()

    boundary_counts: Counter[str] = Counter()
    for page in pages:
        non_empty = [line.strip() for line in page.get("text", "").splitlines() if line.strip()]
        if not non_empty:
            continue
        candidates = non_empty[:2] + non_empty[-2:]
        seen_on_page: set[str] = set()
        for line in candidates:
            if line.startswith("[TABLE]") or line.startswith("[/TABLE]") or "|" in line and line.startswith("|"):
                continue
            if len(line) > 120:
                continue
            sig = _header_footer_signature(line)
            if sig and sig not in seen_on_page:
                seen_on_page.add(sig)
                boundary_counts[sig] += 1

    min_occurrences = max(3, math.ceil(len(pages) * 0.5))
    return {sig for sig, count in boundary_counts.items() if count >= min_occurrences}


def clean_pages_with_stats(pages: list[dict]) -> tuple[list[dict], dict]:
    """Clean all pages and strip recurring headers/footers, returning pages and removal stats."""
    preliminary = [{**page, "text": clean_text(page.get("text", ""))} for page in pages]
    recurring = detect_recurring_headers_footers(preliminary)

    removed_header_footer_lines = 0
    cleaned_pages = []
    for page in preliminary:
        if not recurring or not page["text"]:
            cleaned_pages.append(page)
            continue

        lines = page["text"].splitlines()
        non_empty_indices = [idx for idx, line in enumerate(lines) if line.strip()]
        boundary_indices = set(non_empty_indices[:2] + non_empty_indices[-2:])
        kept_lines = []
        for idx, line in enumerate(lines):
            if idx in boundary_indices and _header_footer_signature(line) in recurring:
                removed_header_footer_lines += 1
                continue
            kept_lines.append(line)

        cleaned_text = re.sub(r"\n{3,}", "\n\n", "\n".join(kept_lines)).strip()
        cleaned_pages.append({**page, "text": cleaned_text})

    stats = {
        "recurring_patterns_detected": len(recurring),
        "removed_header_footer_lines": removed_header_footer_lines,
    }
    return cleaned_pages, stats


def clean_pages(pages: list[dict]) -> list[dict]:
    """Clean extracted PDF pages and strip recurring page numbers, headers, and footers."""
    cleaned_pages, _ = clean_pages_with_stats(pages)
    return cleaned_pages
