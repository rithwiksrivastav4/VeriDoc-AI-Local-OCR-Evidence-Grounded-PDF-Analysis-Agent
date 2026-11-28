"""Semantic chunk classification and boilerplate filtering using Sentence Transformers."""

from functools import lru_cache
import logging
import re
import socket

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import CONFIG


logger = logging.getLogger(__name__)

CATEGORIES: dict[str, str] = {
    "project_name": "Official project title, software name, and assignment name",
    "project_overview": "Project background, purpose, summary, and executive description",
    "scope_of_work": "Functional requirements, deliverables, work items, features, and terms of reference",
    "project_objectives": "Project goals, objectives, business benefits, and expected outcomes",
    "proposed_methodology": "Technical approach, architecture, tools, frameworks, and implementation methodology",
    "implementation_timeline": "Milestones, project phases, activity durations, submission times, and deadlines",
    "additional_information": "Technical specifications, security, hosting, compliance, support, and implementation notes",
}

BOILERPLATE_DESCRIPTION = (
    "Legal disclaimer, company street address, bank account invoice billing terms, "
    "key personnel CV qualifications, tender evaluation scoring rubrics, bid payment schedules, "
    "supplier registration instructions, signature block, and marketing fluff"
)

_HIGH_SIGNAL_KEYWORDS_RE = re.compile(
    r"\b(?:project|overview|scope|objective|goal|deliverable|methodology|architecture|"
    r"timeline|schedule|milestone|duration|deadline|phase|sprint|week|month|year|"
    r"requirement|module|platform|system|technology|stack|api|database|testing)\b",
    re.IGNORECASE,
)

_HARD_PROCUREMENT_RE = re.compile(
    r"(?:criteria\s+for\s+selection|technical\s+criteria|combined\s+scoring\s+method|"
    r"financial\s+criteria\s+weight|management\s+structure\s+and\s+key\s+personnel|"
    r"expertise\s+of\s+firm|educational\s+qualification|supporting\s+personnel|"
    r"key\s+personnel\s*\|\s*educational|%\s*payment|schedule\s+of\s+payments|"
    r"supplier\s+portal\s+system|annex(?:es)?\s+to\s+the\s+tor)",
    re.IGNORECASE,
)

_PROCUREMENT_ADMIN_RE = re.compile(
    r"(?:key\s+personnel|curriculum\s+vitae|language\s+qualifications?|english\s+profi?ciency|"
    r"bachelor['’]?s\s+degree|master['’]?s\s+degree|minimum\s+\d+\s+years['’]?\s+experience|"
    r"at\s+least\s+\d+\s+projects|scope\s+of\s+bid\s+price|tax\s+clearance\s+certificate|"
    r"annex\s+[ivx]+\s+template|reputation\s+of\s+organization)",
    re.IGNORECASE,
)

_CORE_TECHNICAL_DELIVERABLE_RE = re.compile(
    r"(?:expected\s+outputs\s+and\s+deliverables|deliverable\s+id|\bD-\d+\b|"
    r"\bFR-\d+\b|\bTR-\d+\b|terms\s+of\s+reference|scope\s+of\s+work|"
    r"specific\s+objectives|proposed\s+methodology)",
    re.IGNORECASE,
)


def _hf_reachable() -> bool:
    """Fast DNS check so offline environments fall back immediately without retry stalls."""
    try:
        socket.getaddrinfo("huggingface.co", 443)
        return True
    except OSError:
        return False


@lru_cache(maxsize=2)
def _load_sentence_transformer(model_name: str):
    """Load cached SentenceTransformer or download when online; return None offline when uncached."""
    try:
        from sentence_transformers import SentenceTransformer

        try:
            return SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            if not _hf_reachable():
                logger.warning("Offline and '%s' not cached; falling back to TF-IDF.", model_name)
                return None
            return SentenceTransformer(model_name)
    except Exception as exc:
        logger.warning("Falling back to TF-IDF semantic similarity (%s): %s", model_name, exc)
        return None


def compute_similarity_matrix(
    texts_a: list[str],
    texts_b: list[str],
    model_name: str | None = None,
) -> tuple[np.ndarray, str]:
    """Compute pairwise cosine similarity between two lists of texts."""
    if not texts_a or not texts_b:
        return np.zeros((len(texts_a), len(texts_b))), "empty"

    model = _load_sentence_transformer(model_name or CONFIG.embedding_model)
    if model is not None:
        emb_a = model.encode(texts_a, normalize_embeddings=True)
        emb_b = model.encode(texts_b, normalize_embeddings=True)
        return np.asarray(cosine_similarity(emb_a, emb_b)), "sentence-transformers"

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    matrix = vectorizer.fit_transform(texts_a + texts_b)
    split = len(texts_a)
    return np.asarray(cosine_similarity(matrix[:split], matrix[split:])), "tfidf-fallback"


def _should_keep_chunk(
    text: str,
    relevance: float,
    boilerplate_score: float,
    relevance_threshold: float,
    heading_context: str = "",
) -> tuple[bool, str]:
    """Decide whether a chunk carries relevant project information or noise/boilerplate."""
    combined = f"{heading_context}\n{text}"
    if _HARD_PROCUREMENT_RE.search(combined) and not re.search(
        r"(?:expected\s+outputs\s+and\s+deliverables|\bD-\d+\b|\bFR-\d+\b|\bTR-\d+\b)",
        text,
        re.IGNORECASE,
    ):
        return False, "Tender evaluation rubric, HR staffing table, or payment schedule"

    if _PROCUREMENT_ADMIN_RE.search(combined) and not _CORE_TECHNICAL_DELIVERABLE_RE.search(text):
        return False, "Procurement evaluation, CV qualification, or bid payment boilerplate"

    if "[TABLE]" in text or _HIGH_SIGNAL_KEYWORDS_RE.search(text):
        return True, ""

    word_count = len(text.split())
    if word_count < 6 and not re.search(r"\d", text):
        return False, "Too short and lacks project keywords or metrics"

    if boilerplate_score > relevance + 0.05 and relevance < relevance_threshold:
        return (
            False,
            f"Matched boilerplate ({boilerplate_score:.2f}) over project relevance ({relevance:.2f})",
        )

    if relevance < relevance_threshold * 0.65:
        return False, f"Low project semantic relevance ({relevance:.2f})"

    return True, ""


def classify_chunks(
    chunks: list[dict],
    relevance_threshold: float | None = None,
    model_name: str | None = None,
) -> list[dict]:
    """Classify chunks into project sections, compute relevance scores, and flag boilerplate."""
    if not chunks:
        return []

    threshold = (
        relevance_threshold if relevance_threshold is not None else CONFIG.relevance_threshold
    )
    category_names = list(CATEGORIES.keys())
    label_descriptions = list(CATEGORIES.values()) + [BOILERPLATE_DESCRIPTION]
    chunk_texts = [
        f"{chunk.get('heading_context', '')} {chunk['text']}".strip() for chunk in chunks
    ]

    scores, backend = compute_similarity_matrix(chunk_texts, label_descriptions, model_name=model_name)
    project_scores = scores[:, : len(category_names)]
    boilerplate_scores = scores[:, len(category_names)]

    results: list[dict] = []
    for index, chunk in enumerate(chunks):
        ranked = project_scores[index].argsort()[::-1]
        relevance = float(project_scores[index][ranked[0]])
        boilerplate_score = float(boilerplate_scores[index])
        is_relevant, filter_reason = _should_keep_chunk(
            chunk["text"],
            relevance,
            boilerplate_score,
            threshold,
            heading_context=chunk.get("heading_context", ""),
        )
        results.append(
            {
                **chunk,
                "categories": [category_names[i] for i in ranked[:2]],
                "relevance": round(relevance, 4),
                "boilerplate_score": round(boilerplate_score, 4),
                "is_relevant": is_relevant,
                "filter_reason": filter_reason,
                "analyzer_backend": backend,
            }
        )

    return results
