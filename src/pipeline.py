"""End-to-end hybrid document processing, classification, extraction, validation, and reporting pipeline."""

from collections.abc import Callable
from dataclasses import dataclass, field
from io import BytesIO
import time

from config import CONFIG, AppConfig
from src.chunker import create_chunks
from src.document_analyzer import classify_chunks
from src.llm_service import (
    OllamaModelNotFoundError,
    OllamaServiceError,
    OllamaUnavailableError,
    consolidate_report,
    extract_information,
)
from src.pdf_processor import extract_pdf
from src.report_generator import generate_report
from src.schemas import ProjectReport
from src.text_cleaner import clean_pages_with_stats
from src.validator import (
    deduplicate_report,
    recover_missing_schedule_rows,
    validate_consolidated_summaries,
    validate_report,
)


_REPORT_SECTIONS = (
    "project_overview",
    "scope_of_work",
    "project_objectives",
    "proposed_methodology",
    "implementation_timeline",
    "additional_information",
)


@dataclass
class PipelineResult:
    """Full output of the document analysis pipeline including diagnostics and stats."""

    report: ProjectReport
    word_file: BytesIO
    pages: list[dict]
    chunks: list[dict]
    filtered_chunks: list[dict]
    cleaning_stats: dict = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)


def analyze_document(
    file_bytes: bytes,
    progress: Callable[[str], None] | None = None,
    config: AppConfig | None = None,
) -> PipelineResult:
    """Run the complete PDF -> OCR -> Clean -> Chunk -> Classify -> LLM -> Validate -> .docx pipeline."""
    cfg = config or CONFIG
    timings: dict[str, float] = {}

    def update(message: str) -> None:
        if progress:
            progress(message)

    t0 = time.perf_counter()
    update("Extracting PDF content, tables, and running OCR where needed...")
    raw_pages = extract_pdf(
        file_bytes,
        dpi=cfg.ocr_dpi,
        lang=cfg.ocr_lang,
        min_direct_text_chars=cfg.min_direct_text_chars,
        min_ocr_confidence=cfg.min_ocr_confidence,
        tesseract_cmd=cfg.tesseract_cmd,
    )
    pages, cleaning_stats = clean_pages_with_stats(raw_pages)
    timings["extraction_and_cleaning"] = round(time.perf_counter() - t0, 3)

    t1 = time.perf_counter()
    update("Creating heading-aware document chunks...")
    chunks = create_chunks(pages, chunk_size=cfg.chunk_size, overlap=cfg.chunk_overlap)
    if not chunks:
        raise ValueError("No readable content found in the PDF document.")

    update("Analyzing semantic relevance and filtering boilerplate...")
    classified_chunks = classify_chunks(
        chunks,
        relevance_threshold=cfg.relevance_threshold,
        model_name=cfg.embedding_model,
    )
    relevant_chunks = [c for c in classified_chunks if c.get("is_relevant", True)]
    filtered_chunks = [c for c in classified_chunks if not c.get("is_relevant", True)]
    if not relevant_chunks:
        relevant_chunks = classified_chunks
        filtered_chunks = []
    timings["chunking_and_classification"] = round(time.perf_counter() - t1, 3)

    t2 = time.perf_counter()
    report = ProjectReport()
    candidate_names: list[str] = []
    batches = [
        relevant_chunks[start : start + cfg.batch_size]
        for start in range(0, len(relevant_chunks), cfg.batch_size)
    ]
    total_batches = len(batches)

    def _merge_partial(partial) -> None:
        if partial.project_name != "Not specified":
            candidate_names.append(partial.project_name)
            if report.project_name == "Not specified":
                report.project_name = partial.project_name
        candidate_names.extend(partial.candidate_project_names)
        for section in _REPORT_SECTIONS:
            getattr(report, section).extend(getattr(partial, section))

    for batch_idx, batch in enumerate(batches, start=1):
        pages_in_batch = sorted({chunk["page_number"] for chunk in batch})
        page_label = (
            f"{pages_in_batch[0]}"
            if len(pages_in_batch) == 1
            else f"{pages_in_batch[0]}-{pages_in_batch[-1]}"
        )
        update(
            f"Extracting structured project information via local Ollama LLM "
            f"(batch {batch_idx}/{total_batches}, page(s) {page_label})..."
        )
        try:
            partial = extract_information(
                batch,
                host=cfg.ollama_host,
                model=cfg.ollama_model,
                num_ctx=cfg.ollama_num_ctx,
                timeout=cfg.ollama_timeout,
            )
            _merge_partial(partial)
        except (OllamaUnavailableError, OllamaModelNotFoundError):
            raise
        except OllamaServiceError as batch_err:
            if len(batch) == 1:
                report.validation_warnings.append(
                    f"Skipped page {batch[0]['page_number']} chunk due to LLM error: {batch_err}"
                )
                continue
            for single_chunk in batch:
                update(
                    f"Retrying page {single_chunk['page_number']} individually "
                    f"(batch {batch_idx}/{total_batches})..."
                )
                try:
                    single_partial = extract_information(
                        [single_chunk],
                        host=cfg.ollama_host,
                        model=cfg.ollama_model,
                        num_ctx=cfg.ollama_num_ctx,
                        timeout=cfg.ollama_timeout,
                    )
                    _merge_partial(single_partial)
                except (OllamaUnavailableError, OllamaModelNotFoundError):
                    raise
                except OllamaServiceError as chunk_err:
                    report.validation_warnings.append(
                        f"Skipped page {single_chunk['page_number']} chunk after retry: {chunk_err}"
                    )
    timings["llm_extraction"] = round(time.perf_counter() - t2, 3)

    t3 = time.perf_counter()
    update("Validating source evidence, dates, and resolving conflicts...")
    report = validate_report(report, pages, candidate_names=candidate_names)
    report = recover_missing_schedule_rows(report, pages)
    report = deduplicate_report(report, semantic_threshold=cfg.semantic_dedup_threshold)

    update("Consolidating concise section summaries...")
    summaries = consolidate_report(
        report,
        host=cfg.ollama_host,
        model=cfg.ollama_model,
        num_ctx=cfg.ollama_num_ctx,
        timeout=cfg.ollama_timeout,
    )
    report.section_summaries = validate_consolidated_summaries(summaries, report)
    timings["validation_and_consolidation"] = round(time.perf_counter() - t3, 3)

    t4 = time.perf_counter()
    update("Generating formatted Word (.docx) report...")
    word_file = generate_report(report)
    timings["word_generation"] = round(time.perf_counter() - t4, 3)
    timings["total"] = round(time.perf_counter() - t0, 3)

    return PipelineResult(
        report=report,
        word_file=word_file,
        pages=pages,
        chunks=classified_chunks,
        filtered_chunks=filtered_chunks,
        cleaning_stats=cleaning_stats,
        timings=timings,
    )


def process_document(
    file_bytes: bytes,
    progress: Callable[[str], None] | None = None,
    config: AppConfig | None = None,
) -> tuple[ProjectReport, BytesIO, list[dict]]:
    """Backwards-compatible pipeline entry point returning (report, word_file, pages)."""
    result = analyze_document(file_bytes=file_bytes, progress=progress, config=config)
    return result.report, result.word_file, result.pages
