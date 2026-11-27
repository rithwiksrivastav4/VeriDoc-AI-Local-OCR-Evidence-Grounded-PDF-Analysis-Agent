# System Architecture & Technology Explanation

## 1. Architectural Philosophy

Simply extracting raw PDF text and sending it directly to an LLM fails on real-world software RFP and project specification documents because:
- Scanned or mixed PDFs contain image-only pages or corrupted font layers that yield empty or garbled text.
- Multi-page PDFs embed recurring page headers, footers, legal disclaimers, company addresses, and invoice terms that waste LLM context and introduce noise.
- Unconstrained LLM summaries frequently hallucinate missing deadlines, merge tender submission dates with project delivery milestones, or fall prey to instructions hidden inside documents.

To solve these challenges using 100% local open-source tooling, this solution implements a **hybrid, evidence-grounded pipeline** combining deterministic document parsing, computer-vision OCR preprocessing, semantic filtering, schema-constrained local LLM inference via Ollama, rule- and embedding-based verification, and automated Word formatting.

---

## 2. End-to-End Processing Pipeline

```text
Uploaded PDF Bytes
       │
       ▼
[1. Hybrid PDF & OCR Extractor]  ── PyMuPDF direct text + find_tables()
       │                            OpenCV (denoise, deskew, Otsu / adaptive retry) + Tesseract OCR
       ▼
[2. Structural Text Cleaner]     ── Removes control chars, page numbers, hyphen wraps,
       │                            and recurring cross-page headers/footers
       ▼
[3. Heading-Aware Chunker]       ── Keeps [TABLE]...[/TABLE] intact, carries active heading
       │                            context, slices large sections (500 words, 80 overlap)
       ▼
[4. Semantic Analyzer & Filter]  ── SentenceTransformers (all-MiniLM-L6-v2) cosine similarity
       │                            against 7 project sections vs. boilerplate noise
       ▼
[5. Local Ollama Extractor]      ── Pass 1: Schema-constrained JSON extraction (temperature=0)
       │                            with source_page + verbatim evidence + prompt-injection guard
       ▼
[6. Grounding & Conflict Audit]  ── Exact + OCR-tolerant fuzzy evidence match, date/year checks,
       │                            tender vs. implementation filtering, conflict & dedup pass
       ▼
[7. Local Ollama Consolidator]   ── Pass 2: Synthesizes verified facts into concise prose/bullets;
       │                            re-validated against grounded years before export
       ▼
[8. Formatted Word Generator]    ── python-docx output: 16 pt centered bold title,
                                    14 pt bold section headings, 11 pt body & timeline table
```

---

## 3. Core Technology Choices

| Layer | Technology | Rationale |
|---|---|---|
| **PDF & Table Parsing** | `PyMuPDF` (`pymupdf`) | Fast page-level text extraction, image coverage inspection, password/corruption detection, and `find_tables()` layout-aware extraction. |
| **Image Preprocessing** | `OpenCV` (`opencv-python-headless`) + `Pillow` | Median/bilateral denoising, foreground `minAreaRect` deskewing, and dual-pass Otsu / adaptive Gaussian thresholding improve Tesseract recognition on skewed or uneven scans. |
| **OCR Engine** | `Tesseract OCR` (`pytesseract`) | Open-source local OCR with word-level confidence scores (`image_to_data`) enabling automatic low-confidence retries. |
| **Semantic Filtering** | `SentenceTransformers` (`all-MiniLM-L6-v2`) + `scikit-learn` | Lightweight (~90 MB) local embeddings classify chunks semantically across non-standard headings (e.g., *Terms of Reference* -> *Scope of Work*) and separate corporate boilerplate from project specs. |
| **Local LLM Execution** | `Ollama` (`qwen2.5`) + `Pydantic` | Runs locally with zero external API keys; JSON-schema constrained generation (`format=model_json_schema()`) guarantees parseable structured responses. |
| **Document Export** | `python-docx` | Programmatic control over margins, typography (`Calibri` 16/14/11 pt), alignments, and shaded `Implementation Timeline` grid tables. |
| **Interactive UI** | `Streamlit` | Provides PDF upload, live pipeline stage telemetry, semantic filter audit view, human-in-the-loop editing, and `.docx` download. |

---

## 4. Hallucination, Accuracy & Security Safeguards

1. **Verbatim Evidence Requirement:** Every extracted `ExtractedFact` and `TimelineItem` must include an integer `source_page` and verbatim `evidence` quote verified against cleaned page text (with OCR-tolerant sliding window fallback).
2. **Temporal Grounding:** Extracted `duration` and `deadline` values not grounded in the cited evidence quote (including normalized month/numeric date equivalents) are automatically reset to `"Not specified"`.
3. **Tender vs. Implementation Disambiguation:** Bidding/RFP submission deadlines (`bid submission`, `tender closing`, `pre-bid meeting`) are filtered from `implementation_timeline` when unrelated to implementation activities.
4. **Prompt Injection Defense:** System instructions treat document content strictly as untrusted data, and the post-LLM validator overrides any ungrounded `project_name` or fabricated future dates introduced by injected document text.
5. **Conflict Surfacing:** Multiple distinct project titles or contradictory deadlines for the same activity across pages are surfaced as `ConflictNotice` alerts in the UI for human review.

