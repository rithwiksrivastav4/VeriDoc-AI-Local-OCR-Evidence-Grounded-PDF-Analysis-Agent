# AI-Powered PDF Analysis & Summarization Agent

A 100% local, open-source AI document analysis application that ingests text-based, scanned, and hybrid multi-page project PDFs, performs OpenCV-assisted Tesseract OCR, filters irrelevant boilerplate via semantic embeddings, extracts structured project metadata using a local Ollama LLM, verifies every extracted claim against source evidence, and exports a formatted Microsoft Word (`.docx`) report.

> **Privacy & Compliance:** Runs entirely on open-source local tooling and Ollama. Zero paid or proprietary AI APIs (OpenAI, Gemini, Claude, etc.) are used anywhere in the pipeline.

---

## Features

- **Hybrid Page-Level Extraction (`src/pdf_processor.py`)**:
  - Automatically switches per page between direct PyMuPDF extraction, OpenCV + Tesseract OCR (300 DPI), and hybrid text+OCR merging for pages containing large embedded images or corrupted font encodings.
  - Adaptive OCR retry: begins with median denoising, deskewing, and Otsu thresholding; automatically retries with 1.5x upscaling, bilateral filtering, and adaptive Gaussian thresholding if word confidence falls below threshold.
  - Layout-aware table preservation via PyMuPDF `find_tables()` (`[TABLE]...[/TABLE]` blocks).
- **Noise & Boilerplate Filtering (`src/text_cleaner.py`, `src/document_analyzer.py`)**:
  - Strips page numbers, broken hyphenation, and recurring multi-page headers/footers.
  - Heading-aware chunking (`src/chunker.py`) preserves table integrity and carries section context across chunks.
  - Semantic classification (`all-MiniLM-L6-v2` via `sentence-transformers`, with TF-IDF fallback if offline) scores relevance against project sections vs. boilerplate noise (addresses, bank/invoice text, legal disclaimers).
- **Two-Stage Local LLM Pipeline (`src/llm_service.py`)**:
  - **Pass 1 (Structured Extraction):** Uses Ollama structured JSON outputs (`Pydantic` JSON schema, `temperature=0`) to extract `Project Name`, `Project Overview`, `Scope of Work`, `Project Objectives`, `Proposed Methodology`, `Implementation Timeline`, and `Additional Information` with `source_page` and verbatim `evidence` quotes.
  - **Pass 2 (Consolidation):** Synthesizes verified facts into concise executive paragraphs and bullet lists without introducing unsupported dates or claims.
  - Explicitly treats document text as untrusted data to resist embedded prompt injections and separates tender/bid submission dates from implementation deliverables.
- **Evidence Grounding & Conflict Detection (`src/validator.py`)**:
  - Verifies extracted facts, project names, and timeline items against normalized and OCR-tolerant page text; resets unsupported durations/deadlines to `"Not specified"`.
  - Performs exact + semantic deduplication and flags conflicting project titles or conflicting deadlines across pages for human review.
- **Assessment-Compliant `.docx` Export & Streamlit Review UI (`src/report_generator.py`, `app.py`)**:
  - Enforces **centered, 16 pt, bold** Project Name, **14 pt, bold** section headings, **11 pt** body content, and a styled `Implementation Timeline` table (`S.No`, `Activity`, `Duration`, `Deadline`).
  - Interactive Streamlit interface with Ollama health diagnostics, bundled sample selector, human-in-the-loop editing, and Word export.

---

## Project Structure

```text
AIML/
├── app.py                              # Streamlit web application
├── config.py                           # Environment-configurable runtime settings
├── requirements.txt                    # Python package dependencies
├── README.md                           # Setup, usage, and model guidance
├── src/
│   ├── __init__.py
│   ├── pdf_processor.py                # Hybrid PyMuPDF + table + OpenCV/Tesseract OCR
│   ├── text_cleaner.py                 # Artifact cleaning & recurring header/footer stripping
│   ├── chunker.py                      # Heading-aware & table-preserving chunker
│   ├── document_analyzer.py            # SentenceTransformer semantic classification & filtering
│   ├── schemas.py                      # Pydantic schemas for extraction, summaries, and conflicts
│   ├── llm_service.py                  # Ollama structured JSON client & health checks
│   ├── validator.py                    # Evidence verification, conflict detection, deduplication
│   ├── report_generator.py             # Formatted Word (.docx) generator
│   ├── pipeline.py                     # End-to-end orchestration pipeline
│   └── evaluation.py                   # CER, WER, and .docx formatting compliance checks
├── scripts/
│   ├── generate_samples.py             # Generates text, scanned, and mixed sample PDFs
│   └── export_deliverables.py          # Generates sample .docx and PDF documentation
├── samples/                            # Sample PDFs (text, scanned, mixed)
├── outputs/                            # Sample generated Word report (Project_Summary.docx)
├── documentation/                      # Architecture and test documentation
└── tests/
    └── test_pipeline.py                # Automated pytest suite (TC001–TC015)
```

---

## System Prerequisites

### 1. Python 3.11+
Verify Python is installed:
```bash
python3.11 --version
```

### 2. Tesseract OCR
- **macOS (Homebrew):**
  ```bash
  brew install tesseract
  ```
- **Ubuntu / Debian:**
  ```bash
  sudo apt update && sudo apt install -y tesseract-ocr
  ```
- **Windows:** Install from the official Tesseract documentation and ensure `tesseract.exe` is on `PATH` (or set `TESSERACT_CMD`).

Verify:
```bash
tesseract --version
```

### 3. Ollama & Local LLM Model
Install Ollama from [https://ollama.com/download](https://ollama.com/download) (or `brew install ollama` on macOS), start the service, and pull a local `qwen2.5` model sized for your available RAM and disk space:

| System RAM | Recommended Model | Approximate Model Size |
|---|---|---|
| 8 GB | `qwen2.5:3b` (or `qwen2.5:1.5b` if disk-constrained) | ~1.9 GB (~986 MB for 1.5B) |
| 16 GB | `qwen2.5:7b` | ~4.7 GB |
| 32 GB | `qwen2.5:14b` | ~9.0 GB |

```bash
ollama serve
ollama pull qwen2.5:3b    # Configured default in config.py (~1.9 GB)
# Optional for higher-capacity systems:
# ollama pull qwen2.5:7b
```

---

## Installation & Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\Activate.ps1     # Windows PowerShell

pip install -r requirements.txt
```

### Optional Environment Variables
Override defaults defined in `config.py` as needed:
- `OLLAMA_HOST` (default: `http://localhost:11434`)
- `OLLAMA_MODEL` (default: `qwen2.5:3b`)
- `OLLAMA_NUM_CTX` (default: `8192`)
- `EMBEDDING_MODEL` (default: `all-MiniLM-L6-v2`)
- `OCR_DPI` (default: `300`)
- `TESSERACT_CMD` (optional explicit path to `tesseract`)

---

## Running the Application

1. Ensure Ollama is running (`ollama serve`) and your chosen model is pulled.
2. Generate sample PDFs (if not already present):
   ```bash
   python scripts/generate_samples.py
   ```
3. Launch the Streamlit web app:
   ```bash
   streamlit run app.py
   ```
4. Open `http://localhost:8501`, upload a PDF (or select one of the bundled samples in `samples/`), click **Analyze Document**, review/edit the verified summary, and download `Project_Summary.docx`.

---

## Running Automated Tests

```bash
pytest -v
```
The test suite covers test cases **TC001–TC015**, including normal text PDFs, scanned OCR accuracy (CER/WER), mixed text+scan PDFs, table preservation, recurring header/footer removal, semantic deduplication, missing-date handling, prompt-injection resilience, tender vs. implementation deadline separation, conflict detection, Ollama/PDF error handling, and `.docx` formatting verification.

