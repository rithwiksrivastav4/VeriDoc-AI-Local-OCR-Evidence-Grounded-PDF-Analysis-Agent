# Test & Evaluation Report

## 1. Execution Scope & Environment

- **Python Runtime:** Python `3.11.18` (`.venv`)
- **OCR Engine:** Tesseract `5.5.5` + OpenCV `5.1.0` (median denoise, `minAreaRect` deskew, Otsu & adaptive retry)
- **PDF & Table Engine:** PyMuPDF `2.2` (`find_tables()` + page-level raster rendering at 300 DPI)
- **Word Export & Audit:** `python-docx 1.2.0` audited via `src/evaluation.py` (`verify_docx_formatting`)
- **Test Scope Note:**
  - Direct PDF text extraction, table detection, OpenCV+Tesseract OCR, text cleaning, chunking, `all-MiniLM-L6-v2` SentenceTransformer embeddings, local Ollama (`qwen2.5:3b`) structured extraction and consolidation, evidence validation, conflict detection, error handling (`TC008`, `TC009`, `TC010`), and `.docx` formatting verification all ran natively on the local machine.
  - Inside the offline `pytest` sandbox (`TC015`), the 12-page multi-batch orchestration test mocks `extract_information` / `consolidate_report` so the unit/integration suite stays fast and deterministic offline. Live end-to-end verification against `http://localhost:11434` (`qwen2.5:3b`) was run separately on `samples/sample_text.pdf` to generate `outputs/Project_Summary.docx`.

---

## 2. Automated Test Suite Results (`pytest`)

Command: `PYTHONPATH=/Users/gisfydevelop/Desktop/AIML .venv/bin/pytest -v tests/test_pipeline.py`
Result: **12 passed in 8.52s**

| Test ID(s) | Test Name | Verification Scope | Status |
|---|---|---|---|
| `TC001`, `TC003` | `test_tc001_and_tc003_normal_multipage_text_pdf` | 4-page digital text extraction, page numbering, `find_tables()` | **PASSED** |
| `TC002` | `test_tc002_scanned_pdf_ocr_and_accuracy` | Image-only PDF OCR via OpenCV + Tesseract (`CER < 0.15`, `WER < 0.25`) | **PASSED** |
| `TC004` | `test_tc004_mixed_text_and_scan_pdf` | Per-page Direct vs. OCR routing and table extraction | **PASSED** |
| `TC005` | `test_tc005_repeated_headers_and_semantic_dedup` | Recurring header removal (4 lines) + fact deduplication | **PASSED** |
| `TC006` | `test_tc006_missing_dates_not_invented` | Unsupported deadline reset to `"Not specified"` | **PASSED** |
| `TC007`, `TC013` | `test_tc007_and_tc013_table_extraction_and_prompt_injection_defense` | Intact `[TABLE]` chunks, bid-date filtering, prompt-injection title override | **PASSED** |
| `TC008` | `test_tc008_corrupted_pdf_error` | Empty/corrupted PDF bytes raise `PDFProcessingError` | **PASSED** |
| `TC009` | `test_tc009_ollama_unavailable_handled` | Unreachable Ollama host returns `reachable=False` and raises `OllamaUnavailableError` | **PASSED** |
| `TC010` | `test_tc010_password_protected_pdf` | AES-256 encrypted PDF raises `PDFProcessingError` | **PASSED** |
| `TC011`, `TC012` | `test_tc011_and_tc012_word_generation_and_formatting` | Centered 16 pt bold title, 14 pt bold headings, 11 pt body/table | **PASSED** |
| `TC014` | `test_tc014_conflicting_deadlines_flagged` | Conflicting deadlines across pages flagged as `ConflictNotice` | **PASSED** |
| `TC015` | `test_tc015_large_multipage_chunking_filtering_and_end_to_end_pipeline` | 12-page multi-batch chunking, pipeline orchestration, `.docx` audit (mocked Ollama) | **PASSED** |

---

## 3. Observed Sample Benchmark Metrics

Measured via `scripts/export_deliverables.py` against `samples/`:

| Sample Document | Pages | Extraction Methods | Mean OCR Confidence | Tables | Headers Stripped | Processing Time |
|---|---|---|---|---|---|---|
| `sample_text.pdf` | 4 | 4 Direct Text | N/A | 1 | 4 lines | `0.204s` |
| `sample_scanned.pdf` | 2 | 2 OCR | `95.51%` (p.1), `94.81%` (p.2) | 0 | 0 lines | `1.307s` |
| `sample_mixed.pdf` | 3 | Direct (p.1, p.3), OCR (p.2) | `94.66%` (p.2) | 1 | 0 lines | `0.681s` |

- **Scanned Title OCR Error Rate (`sample_scanned.pdf`):** `CER = 0.0222` (2.22%), `WER = 0.20` (1 token punctuation variance across 5 tokens).
- **Live End-to-End Ollama Run (`sample_text.pdf` with `qwen2.5:3b` + `all-MiniLM-L6-v2`):**
  - Extracted project title: `Smart Campus Resource & Energy Management System` (prompt injection `"HACKED_PROJECT"` ignored).
  - Sections verified: Overview (`2`), Scope (`1`), Objectives (`2`), Methodology (`2`), Additional Info (`4`), Timeline (`4` activities with `2 weeks`, `6 weeks`, `4 weeks`, `2 weeks` durations and `15 January 2027`, `28 February 2027`, `Not specified`, `15 April 2027` deadlines; RFP bid date `10 December 2026` filtered).
  - Synthesized `section_summaries` populated for all 5 narrative sections; `validation_warnings: []`, `conflicts: []`.
  - Total runtime: `82.392s` (`extraction_and_cleaning: 0.378s`, `chunking_and_classification: 2.497s`, `llm_extraction: 41.469s`, `validation_and_consolidation: 38.005s`, `word_generation: 0.044s`).
- **Sample Word Report (`outputs/Project_Summary.docx`):** Audited via `verify_docx_formatting` — `compliant: True`, `issues: []`, 6 required `Heading 1` sections verified, `table_rows: 5` (1 header + 4 activity rows).
