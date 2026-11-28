"""Hybrid PDF extraction with layout-aware table detection, OpenCV preprocessing, and Tesseract OCR."""

import re
import cv2
import numpy as np
from PIL import Image
import pymupdf
import pytesseract

from config import CONFIG


_CID_ARTIFACT_RE = re.compile(r"\(cid:\d+\)")


class PDFProcessingError(ValueError):
    """Raised when a PDF cannot be opened, decrypted, or parsed safely."""


def _configure_tesseract(tesseract_cmd: str = "") -> None:
    """Configure custom Tesseract binary path when provided."""
    cmd = tesseract_cmd or CONFIG.tesseract_cmd
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd


def _is_text_corrupted(text: str) -> bool:
    """Detect broken font encodings, replacement glyphs, or garbled PDF text layers."""
    if not text:
        return False
    if "\ufffd" in text or len(_CID_ARTIFACT_RE.findall(text)) >= 2:
        return True
    non_space = [ch for ch in text if not ch.isspace()]
    if len(non_space) < 20:
        return False
    readable = sum(ch.isalnum() or ch in ".,;:-/()[]%&'\" \n" for ch in non_space)
    return (readable / len(non_space)) < 0.45


def _clean_table_matrix(matrix: list[list]) -> list[str]:
    """Normalize table cells and drop entirely empty columns from merged PDF grids."""
    normalized_rows: list[list[str]] = []
    max_cols = 0
    for row in matrix or []:
        cells = [re.sub(r"\s+", " ", (cell or "")).strip() for cell in row]
        if any(cells):
            normalized_rows.append(cells)
            max_cols = max(max_cols, len(cells))

    if len(normalized_rows) < 2 or max_cols == 0:
        return []

    # Pad ragged rows and identify non-empty columns.
    padded = [row + [""] * (max_cols - len(row)) for row in normalized_rows]
    active_cols = [col for col in range(max_cols) if any(row[col] for row in padded)]
    if not active_cols:
        return []

    compact_rows = [[row[col] for col in active_cols] for row in padded]
    # Handle misaligned PDF grid spans where every row has the same non-empty cell count.
    header_non_empty = [cell for cell in compact_rows[0] if cell]
    if (
        len(header_non_empty) >= 2
        and len(header_non_empty) < len(active_cols)
        and all(len([c for c in r if c]) == len(header_non_empty) for r in compact_rows[1:])
    ):
        compact_rows = [[cell for cell in row if cell] for row in compact_rows]

    return ["| " + " | ".join(row) + " |" for row in compact_rows]


def _extract_direct_text_and_tables(page: pymupdf.Page) -> tuple[str, int]:
    """Extract non-table narrative text and structured [TABLE] blocks in reading order without duplication."""
    try:
        finder = page.find_tables()
    except Exception:
        finder = None

    tables = getattr(finder, "tables", None) or []
    table_items: list[tuple[float, pymupdf.Rect, str]] = []
    for table in tables:
        try:
            matrix = table.extract()
            bbox = pymupdf.Rect(table.bbox)
        except Exception:
            continue
        cleaned_rows = _clean_table_matrix(matrix)
        if cleaned_rows:
            table_md = "[TABLE]\n" + "\n".join(cleaned_rows) + "\n[/TABLE]"
            table_items.append((bbox.y0, bbox, table_md))

    if not table_items:
        return page.get_text("text", sort=True).strip(), 0

    ordered_segments: list[tuple[float, str]] = []
    for block in page.get_text("blocks", sort=True):
        if len(block) < 7 or block[6] != 0:
            continue
        block_rect = pymupdf.Rect(block[:4])
        block_area = max(1.0, block_rect.get_area())
        inside_table = any(
            (block_rect & tbl_bbox).get_area() / block_area >= 0.45
            for _, tbl_bbox, _ in table_items
        )
        if inside_table:
            continue
        text = (block[4] or "").strip()
        if text:
            ordered_segments.append((block_rect.y0, text))

    for y0, _, table_md in table_items:
        ordered_segments.append((y0, table_md))

    ordered_segments.sort(key=lambda item: item[0])
    combined = "\n\n".join(seg for _, seg in ordered_segments).strip()
    return combined, len(table_items)


def _deskew_image(gray: np.ndarray) -> np.ndarray:
    """Correct minor scan skew angles without distorting portrait layout."""
    _, binary_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(binary_inv > 0))
    if len(coords) < 50:
        return gray
    rect = cv2.minAreaRect(coords[:, ::-1].astype(np.float32))
    angle = rect[-1]
    if angle < -45:
        angle = 90 + angle
    elif angle > 45:
        angle = angle - 90
    if abs(angle) <= 0.5 or abs(angle) >= 12.0:
        return gray

    height, width = gray.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        gray,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def preprocess_image_otsu(gray: np.ndarray) -> np.ndarray:
    """Apply median denoising, deskewing, and Otsu thresholding for clean scans."""
    denoised = cv2.medianBlur(gray, 3)
    deskewed = _deskew_image(denoised)
    return cv2.threshold(deskewed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def preprocess_image_adaptive(gray: np.ndarray) -> np.ndarray:
    """Apply upscaling, bilateral denoising, deskewing, and adaptive thresholding for faint scans."""
    upscaled = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    denoised = cv2.bilateralFilter(upscaled, d=7, sigmaColor=50, sigmaSpace=50)
    deskewed = _deskew_image(denoised)
    return cv2.adaptiveThreshold(
        deskewed,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )


def _parse_tesseract_data(data: dict) -> tuple[str, float, int]:
    """Reconstruct line-ordered OCR text and compute mean word confidence from Tesseract output."""
    lines_map: dict[tuple[int, int, int], list[str]] = {}
    confidences: list[float] = []

    count = len(data.get("text", []))
    for idx in range(count):
        word = (data["text"][idx] or "").strip()
        if not word:
            continue
        try:
            conf = float(data["conf"][idx])
        except (TypeError, ValueError):
            conf = -1.0
        if conf >= 0:
            confidences.append(conf)

        key = (
            int(data.get("block_num", [0])[idx]),
            int(data.get("par_num", [0])[idx]),
            int(data.get("line_num", [0])[idx]),
        )
        lines_map.setdefault(key, []).append(word)

    ordered_lines: list[str] = []
    prev_block_par: tuple[int, int] | None = None
    for (block_num, par_num, _), words in sorted(lines_map.items()):
        if prev_block_par is not None and (block_num, par_num) != prev_block_par:
            ordered_lines.append("")
        ordered_lines.append(" ".join(words))
        prev_block_par = (block_num, par_num)

    mean_conf = round(sum(confidences) / len(confidences), 2) if confidences else 0.0
    text = "\n".join(ordered_lines).strip()
    return text, mean_conf, len(confidences)


def _run_tesseract_with_confidence(image_array: np.ndarray, lang: str) -> tuple[str, float, int]:
    """Run Tesseract OCR and return reconstructed text, mean confidence, and word count."""
    try:
        data = pytesseract.image_to_data(
            image_array,
            lang=lang,
            config="--psm 3",
            output_type=pytesseract.Output.DICT,
        )
    except pytesseract.TesseractNotFoundError as exc:
        raise PDFProcessingError(
            "Tesseract OCR binary was not found. Install it (e.g., 'brew install tesseract') "
            "or set TESSERACT_CMD."
        ) from exc
    return _parse_tesseract_data(data)


def _ocr_page_with_retry(
    page: pymupdf.Page,
    dpi: int,
    lang: str,
    min_confidence: float,
) -> tuple[str, float, list[str]]:
    """Render a PDF page to an image, run OCR with Otsu preprocessing, and retry adaptively if needed."""
    pix = page.get_pixmap(dpi=dpi)
    image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)

    warnings: list[str] = []
    otsu_img = preprocess_image_otsu(gray)
    best_text, best_conf, best_words = _run_tesseract_with_confidence(otsu_img, lang=lang)

    if best_conf < min_confidence or best_words < 5:
        adaptive_img = preprocess_image_adaptive(gray)
        retry_text, retry_conf, retry_words = _run_tesseract_with_confidence(adaptive_img, lang=lang)
        if (retry_words > best_words * 1.15) or (retry_words >= best_words and retry_conf > best_conf):
            best_text, best_conf, best_words = retry_text, retry_conf, retry_words

    if not best_text:
        warnings.append("OCR produced no readable text on this page.")
    elif best_conf < 45.0:
        warnings.append(f"Low OCR confidence ({best_conf:.1f}%); scan quality may affect accuracy.")

    return best_text, best_conf, warnings


def _image_coverage_ratio(page: pymupdf.Page) -> float:
    """Estimate fraction of page area covered by embedded raster images."""
    page_area = float(page.rect.width * page.rect.height)
    if page_area <= 0:
        return 0.0
    covered = 0.0
    try:
        images = page.get_image_info(xrefs=False)
    except Exception:
        return 0.0
    for img in images:
        bbox = img.get("bbox")
        if bbox and len(bbox) == 4:
            width = max(0.0, float(bbox[2]) - float(bbox[0]))
            height = max(0.0, float(bbox[3]) - float(bbox[1]))
            covered += width * height
    return min(1.0, covered / page_area)


def _merge_hybrid_text(direct_text: str, ocr_text: str) -> str:
    """Merge non-duplicate OCR lines into direct PDF text for hybrid text+image pages."""
    if not ocr_text:
        return direct_text
    normalized_direct = re.sub(r"\s+", " ", direct_text).casefold()
    novel_lines = [
        line.strip()
        for line in ocr_text.splitlines()
        if line.strip() and re.sub(r"\s+", " ", line).strip().casefold() not in normalized_direct
    ]
    if not novel_lines:
        return direct_text
    return f"{direct_text}\n\n" + "\n".join(novel_lines)


def extract_pdf(
    file_bytes: bytes,
    dpi: int | None = None,
    lang: str | None = None,
    min_direct_text_chars: int | None = None,
    min_ocr_confidence: float | None = None,
    tesseract_cmd: str = "",
) -> list[dict]:
    """Extract text, tables, and OCR content page-by-page from text, scanned, or hybrid PDFs."""
    if not file_bytes:
        raise PDFProcessingError("Uploaded PDF file is empty.")

    _configure_tesseract(tesseract_cmd)
    dpi = dpi or CONFIG.ocr_dpi
    lang = lang or CONFIG.ocr_lang
    min_chars = min_direct_text_chars if min_direct_text_chars is not None else CONFIG.min_direct_text_chars
    min_conf = min_ocr_confidence if min_ocr_confidence is not None else CONFIG.min_ocr_confidence

    try:
        document = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise PDFProcessingError("Invalid or corrupted PDF file.") from exc

    with document:
        if document.needs_pass:
            raise PDFProcessingError("PDF is password protected.")
        if len(document) == 0:
            raise PDFProcessingError("PDF contains no pages.")

        pages: list[dict] = []
        for index, page in enumerate(document):
            direct_text, tables_detected = _extract_direct_text_and_tables(page)
            corrupted = _is_text_corrupted(direct_text)
            page_warnings: list[str] = []
            ocr_confidence: float | None = None

            if corrupted or len(direct_text) < min_chars:
                if corrupted and direct_text:
                    page_warnings.append("Corrupted PDF text layer detected; switched to OCR.")
                ocr_text, ocr_confidence, ocr_warnings = _ocr_page_with_retry(
                    page, dpi=dpi, lang=lang, min_confidence=min_conf
                )
                page_warnings.extend(ocr_warnings)
                final_text = ocr_text
                method = "OCR"
            elif _image_coverage_ratio(page) >= 0.25:
                ocr_text, ocr_confidence, ocr_warnings = _ocr_page_with_retry(
                    page, dpi=dpi, lang=lang, min_confidence=min_conf
                )
                page_warnings.extend(ocr_warnings)
                final_text = _merge_hybrid_text(direct_text, ocr_text)
                method = "Hybrid (Text + OCR)" if ocr_text else "Direct Text Extraction"
            else:
                final_text = direct_text
                method = "Direct Text Extraction"

            pages.append(
                {
                    "page_number": index + 1,
                    "text": final_text.strip(),
                    "method": method,
                    "ocr_confidence": ocr_confidence,
                    "tables_detected": tables_detected,
                    "warnings": page_warnings,
                }
            )

        return pages
