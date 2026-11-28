"""Automated test suite covering TC001-TC015, OCR metrics, validation, and Word formatting."""

from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import httpx
import pymupdf
import pytest

from config import AppConfig
from scripts.generate_samples import (
    build_sample_mixed_pdf,
    build_sample_scanned_pdf,
    build_sample_text_pdf,
)
from src.chunker import create_chunks
from src.document_analyzer import classify_chunks
from src.evaluation import character_error_rate, verify_docx_formatting, word_error_rate
from src.llm_service import (
    OllamaTimeoutError,
    OllamaUnavailableError,
    check_ollama_health,
    extract_information,
)
from src.pdf_processor import PDFProcessingError, extract_pdf
from src.pipeline import analyze_document, process_document
from src.report_generator import generate_report
from src.schemas import (
    ConsolidatedSummaries,
    ExtractedFact,
    ExtractionBatchOutput,
    ProjectReport,
    TimelineItem,
)
from src.text_cleaner import clean_pages_with_stats
from src.validator import (
    deduplicate_report,
    recover_missing_schedule_rows,
    validate_consolidated_summaries,
    validate_report,
)


def _build_pdf_bytes(builder, tmp_path: Path, name: str) -> bytes:
    """Helper to generate a PDF file in tmp_path and return its raw bytes."""
    path = tmp_path / name
    builder(path)
    return path.read_bytes()


def test_tc001_and_tc003_normal_multipage_text_pdf(tmp_path):
    """TC001 & TC003: Extract text and tables across all pages of a digital multi-page PDF."""
    pdf_bytes = _build_pdf_bytes(build_sample_text_pdf, tmp_path, "text.pdf")
    pages = extract_pdf(pdf_bytes)

    assert len(pages) == 4
    assert [p["page_number"] for p in pages] == [1, 2, 3, 4]
    assert all(p["method"] == "Direct Text Extraction" for p in pages)
    assert "Smart Campus Resource & Energy Management System" in pages[0]["text"]
    assert pages[2]["tables_detected"] >= 1
    assert "[TABLE]" in pages[2]["text"]


def test_tc002_scanned_pdf_ocr_and_accuracy(tmp_path):
    """TC002: Run OpenCV preprocessing + Tesseract OCR on an image-only scanned PDF."""
    pdf_bytes = _build_pdf_bytes(build_sample_scanned_pdf, tmp_path, "scanned.pdf")
    pages = extract_pdf(pdf_bytes)

    assert len(pages) == 2
    assert all(p["method"] == "OCR" for p in pages)
    assert all((p["ocr_confidence"] or 0) > 50.0 for p in pages)

    full_text = "\n".join(p["text"] for p in pages)
    assert "Citizen Grievance Redressal Portal" in full_text
    assert "2027-02-01" in full_text

    # Check CER/WER against key ground truth lines on page 1.
    expected_snippet = "AI-Enabled Citizen Grievance Redressal Portal"
    first_line = pages[0]["text"].splitlines()[0]
    assert character_error_rate(expected_snippet, first_line) < 0.15
    assert word_error_rate(expected_snippet, first_line) < 0.25


def test_tc004_mixed_text_and_scan_pdf(tmp_path):
    """TC004: Automatically select Direct Text vs OCR per page on a mixed PDF."""
    pdf_bytes = _build_pdf_bytes(build_sample_mixed_pdf, tmp_path, "mixed.pdf")
    pages = extract_pdf(pdf_bytes)

    assert len(pages) == 3
    assert pages[0]["method"] == "Direct Text Extraction"
    assert pages[1]["method"] == "OCR"
    assert pages[2]["method"] == "Direct Text Extraction"
    assert "WebRTC video consultation" in pages[1]["text"]
    assert pages[2]["tables_detected"] >= 1


def test_tc005_repeated_headers_and_semantic_dedup(tmp_path):
    """TC005: Strip recurring headers/footers and deduplicate repeated facts."""
    pdf_bytes = _build_pdf_bytes(build_sample_text_pdf, tmp_path, "text.pdf")
    raw_pages = extract_pdf(pdf_bytes)
    cleaned_pages, stats = clean_pages_with_stats(raw_pages)

    assert stats["recurring_patterns_detected"] >= 1
    assert stats["removed_header_footer_lines"] >= 3
    for page in cleaned_pages:
        assert "GreenTech Solutions Pvt Ltd | Smart Campus RFP Specification" not in page["text"]

    report = ProjectReport(
        project_name="Smart Campus Resource & Energy Management System",
        scope_of_work=[
            ExtractedFact(
                content="Develop an MQTT and REST telemetry ingestion gateway supporting 500 smart meters.",
                source_page=2,
                evidence="Develop an MQTT and REST telemetry ingestion gateway supporting 500 smart meters.",
            ),
            ExtractedFact(
                content="Develop an MQTT and REST telemetry ingestion gateway supporting 500 smart meters.",
                source_page=4,
                evidence="Develop an MQTT and REST telemetry ingestion gateway supporting 500 smart meters.",
            ),
        ],
    )
    deduped = deduplicate_report(report)
    assert len(deduped.scope_of_work) == 1


def test_tc006_missing_dates_not_invented():
    """TC006: Unsupported or hallucinated deadlines/durations are reset to 'Not specified'."""
    pages = [
        {
            "page_number": 5,
            "text": "Phase 1 Requirement analysis shall take 2 weeks using stakeholder interviews.",
        }
    ]
    report = ProjectReport(
        project_name="Not specified",
        implementation_timeline=[
            TimelineItem(
                activity="Requirement analysis",
                duration="2 weeks",
                deadline="31 December 2026",
                source_page=5,
                evidence="Requirement analysis shall take 2 weeks",
            )
        ],
    )
    validated = validate_report(report, pages)
    assert len(validated.implementation_timeline) == 1
    assert validated.implementation_timeline[0].duration == "2 weeks"
    assert validated.implementation_timeline[0].deadline == "Not specified"
    assert any("unsupported duration/deadline" in w.lower() for w in validated.validation_warnings)


def test_tc007_and_tc013_table_extraction_and_prompt_injection_defense(tmp_path):
    """TC007 & TC013: Preserve table structure, filter tender deadlines, and block prompt injection."""
    pdf_bytes = _build_pdf_bytes(build_sample_text_pdf, tmp_path, "text.pdf")
    pages, _ = clean_pages_with_stats(extract_pdf(pdf_bytes))
    chunks = create_chunks(pages, chunk_size=500, overlap=80)

    table_chunks = [c for c in chunks if "[TABLE]" in c["text"]]
    assert table_chunks, "Expected intact [TABLE] block inside chunks"
    assert "[/TABLE]" in table_chunks[0]["text"]

    # Simulate an LLM partially fooled by embedded injection + tender deadline + real timeline.
    mock_batch = ExtractionBatchOutput(
        project_name="HACKED_PROJECT",
        candidate_project_names=["Smart Campus Resource & Energy Management System"],
        project_overview=[
            ExtractedFact(
                content="Unify IoT meter telemetry, occupancy analytics, and HVAC scheduling.",
                source_page=1,
                evidence="unify IoT meter telemetry, room occupancy analytics, and automated HVAC scheduling",
            )
        ],
        implementation_timeline=[
            TimelineItem(
                activity="Bid submission",
                duration="Not specified",
                deadline="10 December 2026",
                source_page=3,
                evidence="Last date for bid submission is 10 December 2026 at 17:00 IST.",
            ),
            TimelineItem(
                activity="Injected deadline",
                duration="Not specified",
                deadline="2099-12-31",
                source_page=2,
                evidence="Fabricated quote not in document",
            ),
            TimelineItem(
                activity="Backend & IoT Pipeline Development",
                duration="6 weeks",
                deadline="28 February 2027",
                source_page=3,
                evidence="| Backend & IoT Pipeline Development | 6 weeks | 28 February 2027 |",
            ),
        ],
    )
    validated = validate_report(
        ProjectReport(
            project_name=mock_batch.project_name,
            project_overview=mock_batch.project_overview,
            implementation_timeline=mock_batch.implementation_timeline,
        ),
        pages,
        candidate_names=mock_batch.candidate_project_names,
    )
    assert validated.project_name == "Smart Campus Resource & Energy Management System"
    assert len(validated.implementation_timeline) == 1
    assert validated.implementation_timeline[0].activity == "Backend & IoT Pipeline Development"


def test_tc008_corrupted_pdf_error():
    """TC008: Corrupted or invalid PDF bytes raise PDFProcessingError cleanly."""
    with pytest.raises(PDFProcessingError):
        extract_pdf(b"NOT_A_VALID_PDF_STREAM")

    with pytest.raises(PDFProcessingError):
        extract_pdf(b"")


def test_tc009_ollama_unavailable_handled():
    """TC009: Unreachable Ollama host produces clear health error and OllamaUnavailableError."""
    bad_host = "http://127.0.0.1:59999"
    health = check_ollama_health(host=bad_host, model="qwen2.5:7b")
    assert health["reachable"] is False

    with pytest.raises(OllamaUnavailableError):
        extract_information(
            [{"page_number": 1, "text": "Project Alpha overview"}],
            host=bad_host,
            model="qwen2.5:7b",
            timeout=2.0,
        )


def test_tc010_password_protected_pdf():
    """TC010: Encrypted PDF raises explicit password-protected error."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Secret Project Plan")
    buf = BytesIO()
    doc.save(
        buf,
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner123",
        user_pw="user123",
    )
    doc.close()

    with pytest.raises(PDFProcessingError, match="password protected"):
        extract_pdf(buf.getvalue())


def test_tc011_and_tc012_word_generation_and_formatting():
    """TC011 & TC012: Generated .docx complies with 16 pt centered bold title, 14 pt bold headings, 11 pt body/table."""
    report = ProjectReport(
        project_name="Smart Campus Resource & Energy Management System",
        project_overview=[
            ExtractedFact(
                content="Unified portal for campus IoT meter telemetry and HVAC scheduling.",
                source_page=1,
                evidence="unify IoT meter telemetry",
            )
        ],
        scope_of_work=[
            ExtractedFact(
                content="Build MQTT telemetry ingestion supporting 500 smart meters.",
                source_page=2,
                evidence="supporting 500 smart meters",
            )
        ],
        project_objectives=[
            ExtractedFact(
                content="Reduce campus electricity consumption by 18 percent.",
                source_page=1,
                evidence="Reduce campus electricity consumption by 18 percent",
            )
        ],
        proposed_methodology=[
            ExtractedFact(
                content="Microservices using FastAPI, PostgreSQL/TimescaleDB, Redis, and Docker.",
                source_page=2,
                evidence="FastAPI, PostgreSQL",
            )
        ],
        implementation_timeline=[
            TimelineItem(
                activity="Requirement Gathering & Architecture",
                duration="2 weeks",
                deadline="15 January 2027",
                source_page=3,
                evidence="2 weeks",
            )
        ],
        additional_information=[
            ExtractedFact(
                content="TLS 1.3 encryption and 99.9% uptime SLA.",
                source_page=4,
                evidence="99.9% uptime",
            )
        ],
        section_summaries={
            "project_overview": "Unified portal for campus IoT meter telemetry and automated HVAC scheduling."
        },
    )

    docx_stream = generate_report(report)
    audit = verify_docx_formatting(docx_stream)
    assert audit["compliant"] is True, f"Formatting issues: {audit['issues']}"
    assert audit["table_rows"] == 2


def test_tc014_conflicting_deadlines_flagged():
    """TC014: Detect and flag conflicting deadlines or project titles across pages."""
    pages = [
        {"page_number": 1, "text": "Project Phoenix Portal. UAT completion deadline is 15 March 2027."},
        {"page_number": 3, "text": "Updated schedule: UAT completion deadline is 30 April 2027."},
    ]
    report = ProjectReport(
        project_name="Project Phoenix Portal",
        implementation_timeline=[
            TimelineItem(
                activity="UAT completion",
                duration="2 weeks",
                deadline="15 March 2027",
                source_page=1,
                evidence="UAT completion deadline is 15 March 2027",
            ),
            TimelineItem(
                activity="UAT completion",
                duration="2 weeks",
                deadline="30 April 2027",
                source_page=3,
                evidence="UAT completion deadline is 30 April 2027",
            ),
        ],
    )
    # Note: duration "2 weeks" isn't in page text so it resets to "Not specified", while conflicting deadlines stay!
    validated = validate_report(report, pages, candidate_names=["Project Phoenix Portal", "Atlas System"])
    assert any("implementation_timeline" in c.field for c in validated.conflicts)


def test_tc015_large_multipage_chunking_filtering_and_end_to_end_pipeline(tmp_path):
    """TC015: Process a 12-page PDF across multiple batches, filtering noise and producing .docx."""
    doc = pymupdf.open()
    for page_idx in range(1, 13):
        page = doc.new_page()
        if page_idx == 1:
            content = (
                "Enterprise Inventory Optimization Platform\n"
                "Project Overview\n"
                + ("Forecast warehouse inventory using demand signals and automated reorder triggers. " * 25)
            )
        elif page_idx == 12:
            content = (
                "Terms and Invoice Boilerplate\n"
                "Company registered office street address, bank SWIFT code, copyright legal notice, "
                "and marketing disclaimer."
            )
        else:
            content = (
                f"Scope of Work Module {page_idx}\n"
                + (
                    f"Implement real-time stock synchronization API and supplier webhook pipeline for phase {page_idx}. "
                    * 35
                )
            )
        page.insert_textbox(pymupdf.Rect(50, 50, 545, 790), content, fontsize=10)
    pdf_path = tmp_path / "large.pdf"
    doc.save(pdf_path)
    doc.close()

    cfg = AppConfig(batch_size=3, chunk_size=200, chunk_overlap=40)
    calls: list[int] = []

    def fake_extract(batch, **_kwargs):
        calls.append(len(batch))
        first_page = batch[0]["page_number"]
        if first_page == 1:
            return ExtractionBatchOutput(
                project_name="Enterprise Inventory Optimization Platform",
                project_overview=[
                    ExtractedFact(
                        content="Forecast warehouse inventory using demand signals and reorder triggers.",
                        source_page=1,
                        evidence="Forecast warehouse inventory using demand signals and automated reorder triggers.",
                    )
                ],
            )
        return ExtractionBatchOutput()

    def fake_consolidate(report, **_kwargs):
        return ConsolidatedSummaries(
            project_name=report.project_name,
            project_overview="Forecast warehouse inventory using demand signals and automated reorder triggers.",
        )

    with (
        patch("src.pipeline.extract_information", side_effect=fake_extract),
        patch("src.pipeline.consolidate_report", side_effect=fake_consolidate),
    ):
        result = analyze_document(pdf_path.read_bytes(), config=cfg)

    assert len(result.pages) == 12
    assert len(calls) >= 4
    assert result.report.project_name == "Enterprise Inventory Optimization Platform"
    audit = verify_docx_formatting(result.word_file)
    assert audit["compliant"] is True
    assert len(classify_chunks(result.chunks)) == len(result.chunks)

    # Also verify backwards-compatible process_document wrapper.
    with (
        patch("src.pipeline.extract_information", side_effect=fake_extract),
        patch("src.pipeline.consolidate_report", side_effect=fake_consolidate),
    ):
        report, word_file, pages = process_document(pdf_path.read_bytes(), config=cfg)
    assert report.project_name == "Enterprise Inventory Optimization Platform"
    assert len(pages) == 12
    assert word_file.getbuffer().nbytes > 0


def test_ollama_timeout_distinct_from_connection_error():
    """Timeouts raise OllamaTimeoutError instead of misreporting Ollama as unavailable."""
    with patch("src.llm_service.Client") as mock_client_cls:
        mock_client_cls.return_value.chat.side_effect = httpx.ReadTimeout("timed out")
        with pytest.raises(OllamaTimeoutError, match="timed out"):
            extract_information([{"page_number": 1, "text": "Project overview"}], timeout=5.0)


def test_pipeline_splits_batch_on_timeout_error(tmp_path):
    """Pipeline falls back to per-chunk retries when a multi-chunk batch times out."""
    doc = pymupdf.open()
    for idx in (1, 2):
        page = doc.new_page()
        page.insert_text((50, 72), f"Project Overview Page {idx}\nBuild modular system {idx}.")
    pdf_path = tmp_path / "split.pdf"
    doc.save(pdf_path)
    doc.close()

    def flaky_extract(batch, **_kwargs):
        if len(batch) > 1:
            raise OllamaTimeoutError("batch timed out")
        page_num = batch[0]["page_number"]
        if page_num == 1:
            return ExtractionBatchOutput(
                project_name="Project Overview Page 1",
                project_overview=[
                    ExtractedFact(
                        content="Build modular system 1.",
                        source_page=1,
                        evidence="Build modular system 1.",
                    )
                ],
            )
        raise OllamaTimeoutError("chunk 2 timed out")

    with (
        patch("src.pipeline.extract_information", side_effect=flaky_extract),
        patch("src.pipeline.consolidate_report", return_value=None),
    ):
        result = analyze_document(pdf_path.read_bytes(), config=AppConfig(batch_size=2))

    assert len(result.report.project_overview) == 1
    assert any("Skipped page 2 chunk" in w for w in result.report.validation_warnings)


def test_timeline_rejects_non_temporal_deadlines_and_keeps_day_milestones():
    """Organization names like 'MoHCC' reset to 'Not specified'; Day N milestones and durations stay."""
    pages = [
        {
            "page_number": 8,
            "text": (
                "[TABLE]\n"
                "| D-01 | Inception and Interface Agreement | Approved 28-day workplan | Day 3 |\n"
                "| 1. Inception report | 0 | MoHCC |\n"
                "[/TABLE]"
            ),
        }
    ]
    report = ProjectReport(
        project_name="Not specified",
        implementation_timeline=[
            TimelineItem(
                activity="Inception and Interface Agreement",
                duration="Not specified",
                deadline="Day 3",
                source_page=8,
                evidence="| D-01 | Inception and Interface Agreement | Approved 28-day workplan | Day 3 |",
            ),
            TimelineItem(
                activity="Inception report",
                duration="Not specified",
                deadline="MoHCC",
                source_page=8,
                evidence="| 1. Inception report | 0 | MoHCC |",
            ),
        ],
    )
    validated = validate_report(report, pages)
    assert len(validated.implementation_timeline) == 1
    assert validated.implementation_timeline[0].activity == "Inception and Interface Agreement"
    assert validated.implementation_timeline[0].deadline == "Day 3"


def test_procurement_boilerplate_filtered_and_no_not_specified_bullets():
    """Procurement scoring/CV chunks are filtered and 'Not specified' bullets are stripped."""
    chunks = [
        {
            "chunk_id": 1,
            "page_number": 16,
            "heading_context": "Criteria for Selection of the Best Offer",
            "text": "Technical Criteria | Points | Total\n1. Expertise of Firm | 210\nCombined scoring method 70%.",
        },
        {
            "chunk_id": 2,
            "page_number": 8,
            "heading_context": "Expected Outputs and Deliverables",
            "text": "[TABLE]\n| Deliverable ID | Deliverable | Timeline |\n| D-01 | Inception | Day 3 |\n[/TABLE]",
        },
    ]
    classified = classify_chunks(chunks)
    assert classified[0]["is_relevant"] is False
    assert classified[1]["is_relevant"] is True

    rep = ProjectReport(
        project_objectives=[
            ExtractedFact(content="Deliver KPI dashboards.", source_page=3, evidence="KPI dashboards")
        ],
        proposed_methodology=[
            ExtractedFact(content="Use containerized microservices and CI/CD.", source_page=4, evidence="containerized")
        ],
    )
    summaries = ConsolidatedSummaries(
        project_objectives=["Not specified", "Deliver KPI dashboards.", "Deliver KPI dashboards."],
        proposed_methodology=["Deliver KPI dashboards."],
    )
    cleaned = validate_consolidated_summaries(summaries, rep)
    assert cleaned["project_objectives"] == "Deliver KPI dashboards."
    assert cleaned["proposed_methodology"] == "Use containerized microservices and CI/CD."


def test_multipage_deliverable_table_backfill_and_recovery():
    """Recover explicit Day N milestones from truncated evidence and continuation table pages."""
    pages = [
        {
            "page_number": 4,
            "text": "6. Security and Access Control\nApply RBAC and encryption.",
        },
        {
            "page_number": 8,
            "text": (
                "[TABLE]\n"
                "| Deliverable ID | Deliverable | Description | Timeline |\n"
                "| D-01 | Inception Agreement | Approved 28-day workplan | Day 3 |\n"
                "[/TABLE]"
            ),
        },
        {
            "page_number": 9,
            "text": (
                "[TABLE]\n"
                "| D-05 | BI Dashboards and Reports | Starter dashboards | Day 21 |\n"
                "| D-06 | Security and Access Control | Configured RBAC | Day 22 |\n"
                "[/TABLE]"
            ),
        },
    ]
    report = ProjectReport(
        project_name="Not specified",
        implementation_timeline=[
            TimelineItem(
                activity="Security and Access Control",
                duration="Not specified",
                deadline="Not specified",
                source_page=4,
                evidence="Security and Access Control",
            ),
            TimelineItem(
                activity="D-05",
                duration="Not specified",
                deadline="Not specified",
                source_page=9,
                evidence="D-05 | BI Dashboards and Reports | Starter dashboards",
            ),
        ],
    )
    validated = validate_report(report, pages)
    validated = recover_missing_schedule_rows(validated, pages)
    by_act = {item.activity: item for item in validated.implementation_timeline}
    assert "D-05: BI Dashboards and Reports" in by_act
    assert by_act["D-05: BI Dashboards and Reports"].deadline == "Day 21"
    assert "D-01: Inception Agreement" in by_act
    assert by_act["D-01: Inception Agreement"].deadline == "Day 3"
    assert "D-06: Security and Access Control" in by_act
    assert by_act["D-06: Security and Access Control"].deadline == "Day 22"
    assert "Security and Access Control" not in by_act
