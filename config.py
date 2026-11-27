"""Central configuration for the AI-Powered PDF Analysis & Summarization Agent."""

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class AppConfig:
    """Runtime configuration parameters loaded from environment variables with safe defaults."""

    ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    ollama_num_ctx: int = int(os.getenv("OLLAMA_NUM_CTX", "6144"))
    ollama_timeout: float = float(os.getenv("OLLAMA_TIMEOUT", "300.0"))
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    ocr_dpi: int = int(os.getenv("OCR_DPI", "300"))
    ocr_lang: str = os.getenv("OCR_LANG", "eng")
    min_direct_text_chars: int = int(os.getenv("MIN_DIRECT_TEXT_CHARS", "50"))
    min_ocr_confidence: float = float(os.getenv("MIN_OCR_CONFIDENCE", "60.0"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "500"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "80"))
    relevance_threshold: float = float(os.getenv("RELEVANCE_THRESHOLD", "0.22"))
    batch_size: int = int(os.getenv("LLM_BATCH_SIZE", "2"))
    semantic_dedup_threshold: float = float(os.getenv("SEMANTIC_DEDUP_THRESHOLD", "0.86"))
    tesseract_cmd: str = os.getenv("TESSERACT_CMD", "")


CONFIG = AppConfig()
