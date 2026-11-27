"""Generate sample Project_Summary.docx, measure real OCR/pipeline metrics, and render PDF docs."""

from pathlib import Path
import time
from unittest.mock import patch

import pymupdf

from src.chunker import create_chunks
from src.document_analyzer import classify_chunks
from src.evaluation import character_error_rate, verify_docx_formatting, word_error_rate
from src.pdf_processor import extract_pdf
from src.pipeline import analyze_document
from src.schemas import ConsolidatedSummaries, ExtractedFact, ExtractionBatchOutput, TimelineItem
from src.text_cleaner import clean_pages_with_stats


ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "samples"
OUTPUTS_DIR = ROOT / "outputs"
DOCS_DIR = ROOT / "documentation"


def _render_markdown_to_pdf(md_path: Path, pdf_path: Path, title: str) -> None:
    """Render a clean, readable multi-page PDF from a Markdown document using PyMuPDF."""
    text = md_path.read_text(encoding="utf-8")
    doc = pymupdf.open()
    page_num = 1
    page = doc.new_page(width=595, height=842)

    def draw_chrome(p: pymupdf.Page, num: int) -> None:
        p.insert_text((48, 32), title, fontsize=8.5, color=(0.35, 0.42, 0.5))
        p.draw_line((48, 40), (547, 40), color=(0.11, 0.21, 0.36), width=0.8)
        p.draw_line((48, 804), (547, 804), color=(0.75, 0.78, 0.82), width=0.5)
        p.insert_text((48, 818), "AI-Powered PDF Analysis & Summarization Agent", fontsize=8.5, color=(0.45, 0.45, 0.45))
        p.insert_text((525, 818), f"{num:02d}", fontsize=8.5, color=(0.45, 0.45, 0.45))

    draw_chrome(page, page_num)
    y = 66
    in_code = False

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if line.strip().startswith("```"):
            in_code = not in_code
            y += 4
            continue

        if y > 780:
            page_num += 1
            page = doc.new_page(width=595, height=842)
            draw_chrome(page, page_num)
            y = 66

        if in_code:
            page.insert_text((56, y), line[:95], fontsize=8.5, fontname="cour", color=(0.15, 0.2, 0.28))
            y += 12
        elif line.startswith("# "):
            page.insert_text((48, y), line[2:].strip(), fontsize=16, fontname="helv", color=(0.11, 0.21, 0.36))
            y += 24
        elif line.startswith("## "):
            y += 6
            page.insert_text((48, y), line[3:].strip(), fontsize=13, fontname="helv", color=(0.11, 0.21, 0.36))
            y += 18
        elif line.startswith("### "):
            y += 4
            page.insert_text((48, y), line[4:].strip(), fontsize=11.5, fontname="helv", color=(0.15, 0.25, 0.4))
            y += 16
        elif line == "---":
            page.draw_line((48, y), (547, y), color=(0.8, 0.83, 0.86), width=0.5)
            y += 12
        elif not line.strip():
            y += 8
        else:
            clean = line.replace("**", "").replace("`", "")
            # Word-wrap long lines to ~88 characters cleanly.
            words = clean.split()
            wrapped: list[str] = []
            buf = ""
            for w in words:
                if len(buf) + len(w) + 1 <= 88:
                    buf = f"{buf} {w}".strip()
                else:
                    wrapped.append(buf)
                    buf = w
            if buf:
                wrapped.append(buf)
            for wline in wrapped:
                if y > 780:
                    page_num += 1
                    page = doc.new_page(width=595, height=842)
                    draw_chrome(page, page_num)
                    y = 66
                page.insert_text((48, y), wline, fontsize=10, fontname="helv", color=(0.12, 0.14, 0.18))
                y += 14

    doc.save(pdf_path)
    doc.close()


def generate_sample_word_report() -> dict:
    """Run the pipeline on sample_text.pdf with deterministic grounded extraction to export Project_Summary.docx."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    sample_bytes = (SAMPLES_DIR / "sample_text.pdf").read_bytes()

    def grounded_extract(batch, **_kwargs):
        combined = ExtractionBatchOutput()
        for chunk in batch:
            page_num = chunk["page_number"]
            if page_num == 1:
                combined.project_name = "Smart Campus Resource & Energy Management System"
                combined.project_overview.append(
                    ExtractedFact(
                        content=(
                            "Unified cloud-ready web portal consolidating IoT meter telemetry, room "
                            "occupancy analytics, and automated HVAC scheduling across campus buildings."
                        ),
                        source_page=1,
                        evidence="unify IoT meter telemetry, room occupancy analytics, and automated HVAC scheduling",
                    )
                )
                combined.project_objectives.extend(
                    [
                        ExtractedFact(
                            content="Reduce campus electricity consumption by 18 percent in the first operational year.",
                            source_page=1,
                            evidence="Reduce campus electricity consumption by 18 percent within the first operational year.",
                        ),
                        ExtractedFact(
                            content="Deliver real-time anomaly alerts to facility engineers within 60 seconds.",
                            source_page=1,
                            evidence="Provide real-time anomaly alerts to facility engineers within 60 seconds of threshold breach.",
                        ),
                        ExtractedFact(
                            content="Enable automated monthly sustainability reporting for administrators.",
                            source_page=1,
                            evidence="Enable automated monthly sustainability reporting for campus administrators.",
                        ),
                    ]
                )
            elif page_num == 2:
                combined.scope_of_work.extend(
                    [
                        ExtractedFact(
                            content="Develop an MQTT and REST telemetry ingestion gateway supporting 500 smart meters.",
                            source_page=2,
                            evidence="Develop an MQTT and REST telemetry ingestion gateway supporting 500 smart meters.",
                        ),
                        ExtractedFact(
                            content="Build a role-based React and FastAPI administrative dashboard for energy analytics.",
                            source_page=2,
                            evidence="Build a role-based React and FastAPI administrative dashboard for energy analytics.",
                        ),
                        ExtractedFact(
                            content="Implement automated rule-based and threshold alerts via email and SMS webhooks.",
                            source_page=2,
                            evidence="Implement automated rule-based and threshold alerts via email and SMS webhooks.",
                        ),
                        ExtractedFact(
                            content="Deliver REST API Swagger documentation and role-based access control (RBAC).",
                            source_page=2,
                            evidence="Deliver REST API Swagger documentation and role-based access control (RBAC).",
                        ),
                    ]
                )
                combined.proposed_methodology.extend(
                    [
                        ExtractedFact(
                            content="Containerized microservices architecture built with FastAPI, PostgreSQL/TimescaleDB, Redis, and Docker Compose.",
                            source_page=2,
                            evidence="containerized microservices architecture using FastAPI, PostgreSQL with TimescaleDB extensions, Redis event queuing, and Docker Compose orchestration.",
                        ),
                        ExtractedFact(
                            content="Automated unit and integration testing via GitHub Actions CI pipelines.",
                            source_page=2,
                            evidence="Automated unit and integration testing will run through GitHub Actions CI pipelines.",
                        ),
                    ]
                )
            elif page_num == 3:
                combined.implementation_timeline.extend(
                    [
                        TimelineItem(
                            activity="Requirement Gathering & Architecture",
                            duration="2 weeks",
                            deadline="15 January 2027",
                            source_page=3,
                            evidence="| Requirement Gathering & Architecture | 2 weeks | 15 January 2027 |",
                        ),
                        TimelineItem(
                            activity="Backend & IoT Pipeline Development",
                            duration="6 weeks",
                            deadline="28 February 2027",
                            source_page=3,
                            evidence="| Backend & IoT Pipeline Development | 6 weeks | 28 February 2027 |",
                        ),
                        TimelineItem(
                            activity="Frontend Dashboard & Integration",
                            duration="4 weeks",
                            deadline="Not specified",
                            source_page=3,
                            evidence="| Frontend Dashboard & Integration | 4 weeks | Not specified |",
                        ),
                        TimelineItem(
                            activity="Testing, UAT & Production Deployment",
                            duration="2 weeks",
                            deadline="15 April 2027",
                            source_page=3,
                            evidence="| Testing, UAT & Production Deployment | 2 weeks | 15 April 2027 |",
                        ),
                    ]
                )
            elif page_num == 4:
                combined.additional_information.extend(
                    [
                        ExtractedFact(
                            content="Encrypt all telemetry traffic with TLS 1.3 and enforce JWT authentication.",
                            source_page=4,
                            evidence="All telemetry traffic must be encrypted using TLS 1.3 and JWT token authentication.",
                        ),
                        ExtractedFact(
                            content="Maintain 99.9% uptime SLA with automated daily PostgreSQL backups.",
                            source_page=4,
                            evidence="System availability target is 99.9% uptime with automated daily PostgreSQL backups.",
                        ),
                        ExtractedFact(
                            content="Hand over complete source code and deployment playbooks in Git repositories.",
                            source_page=4,
                            evidence="Source code and deployment playbooks must be handed over in Git repositories.",
                        ),
                    ]
                )
        return combined

    def grounded_consolidate(report, **_kwargs):
        return ConsolidatedSummaries(
            project_name=report.project_name,
            project_overview=(
                "The Smart Campus Resource & Energy Management System provides a unified cloud-ready "
                "web portal for campus IoT meter telemetry, room occupancy analytics, and automated HVAC "
                "scheduling to improve energy efficiency across academic and hostel buildings."
            ),
            scope_of_work=[f.content for f in report.scope_of_work],
            project_objectives=[f.content for f in report.project_objectives],
            proposed_methodology=[f.content for f in report.proposed_methodology],
            additional_information=[f.content for f in report.additional_information],
        )

    with (
        patch("src.pipeline.extract_information", side_effect=grounded_extract),
        patch("src.pipeline.consolidate_report", side_effect=grounded_consolidate),
    ):
        result = analyze_document(sample_bytes)

    out_docx = OUTPUTS_DIR / "Project_Summary.docx"
    out_docx.write_bytes(result.word_file.getvalue())
    audit = verify_docx_formatting(out_docx.read_bytes())
    return {
        "docx_path": str(out_docx),
        "audit": audit,
        "cleaning_stats": result.cleaning_stats,
        "total_chunks": len(result.chunks),
        "filtered_chunks": len(result.filtered_chunks),
        "timings": result.timings,
    }


def measure_sample_benchmarks() -> dict:
    """Measure real extraction, OCR confidence, CER/WER, and timing metrics across all 3 samples."""
    benchmarks = {}

    # 1. Text PDF
    t0 = time.perf_counter()
    text_pages, text_clean_stats = clean_pages_with_stats(extract_pdf((SAMPLES_DIR / "sample_text.pdf").read_bytes()))
    text_chunks = classify_chunks(create_chunks(text_pages))
    benchmarks["sample_text.pdf"] = {
        "pages": len(text_pages),
        "methods": [p["method"] for p in text_pages],
        "tables_detected": sum(p["tables_detected"] for p in text_pages),
        "headers_removed": text_clean_stats["removed_header_footer_lines"],
        "chunks_total": len(text_chunks),
        "chunks_filtered": sum(1 for c in text_chunks if not c["is_relevant"]),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }

    # 2. Scanned PDF
    t1 = time.perf_counter()
    scan_pages, _ = clean_pages_with_stats(extract_pdf((SAMPLES_DIR / "sample_scanned.pdf").read_bytes()))
    expected_title = "AI-Enabled Citizen Grievance Redressal Portal"
    first_line = scan_pages[0]["text"].splitlines()[0] if scan_pages[0]["text"] else ""
    benchmarks["sample_scanned.pdf"] = {
        "pages": len(scan_pages),
        "methods": [p["method"] for p in scan_pages],
        "ocr_confidences": [p["ocr_confidence"] for p in scan_pages],
        "title_cer": character_error_rate(expected_title, first_line),
        "title_wer": word_error_rate(expected_title, first_line),
        "elapsed_s": round(time.perf_counter() - t1, 3),
    }

    # 3. Mixed PDF
    t2 = time.perf_counter()
    mixed_pages, mixed_clean_stats = clean_pages_with_stats(extract_pdf((SAMPLES_DIR / "sample_mixed.pdf").read_bytes()))
    benchmarks["sample_mixed.pdf"] = {
        "pages": len(mixed_pages),
        "methods": [p["method"] for p in mixed_pages],
        "ocr_confidences": [p["ocr_confidence"] for p in mixed_pages],
        "tables_detected": sum(p["tables_detected"] for p in mixed_pages),
        "elapsed_s": round(time.perf_counter() - t2, 3),
    }

    return benchmarks


if __name__ == "__main__":
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    report_info = generate_sample_word_report()
    benchmarks = measure_sample_benchmarks()
    _render_markdown_to_pdf(
        DOCS_DIR / "System_Architecture.md",
        DOCS_DIR / "System_Architecture.pdf",
        "SYSTEM ARCHITECTURE | AI-POWERED PDF ANALYSIS AGENT",
    )
    test_report_md = DOCS_DIR / "Test_Report.md"
    if test_report_md.exists():
        _render_markdown_to_pdf(
            test_report_md,
            DOCS_DIR / "Test_Report.pdf",
            "TEST & EVALUATION REPORT | AI-POWERED PDF ANALYSIS AGENT",
        )
    print("WORD_REPORT:", report_info)
    print("BENCHMARKS:", benchmarks)
