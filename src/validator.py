"""Evidence grounding, timeline validation, conflict detection, and semantic deduplication."""

from difflib import SequenceMatcher
import re

from config import CONFIG
from src.document_analyzer import compute_similarity_matrix
from src.schemas import ConflictNotice, ConsolidatedSummaries, ProjectReport


_NARRATIVE_SECTIONS = (
    "project_overview",
    "scope_of_work",
    "project_objectives",
    "proposed_methodology",
    "additional_information",
)

_TENDER_NOISE_RE = re.compile(
    r"\b(?:bid\s+submission|tender\s+(?:submission|closing|opening)|last\s+date\s+for\s+"
    r"(?:submission\s+of\s+)?(?:bid|tender|proposal)|pre[-\s]?bid\s+meeting|earnest\s+money|emd)\b",
    re.IGNORECASE,
)
_IMPL_ACTIVITY_RE = re.compile(
    r"\b(?:development|testing|uat|deployment|implementation|design|architecture|"
    r"requirement|integration|migration|training|go[-\s]?live|handover|phase|sprint)\b",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_DURATION_SHAPE_RE = re.compile(
    r"\b(?:\d+(?:\.\d+)?(?:\s*[-–to]+\s*\d+(?:\.\d+)?)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s*"
    r"(?:calendar\s+)?(?:day|days|week|weeks|month|months|year|years|hr|hrs|hour|hours|sprint|sprints|quarter|quarters)\b",
    re.IGNORECASE,
)
_DEADLINE_SHAPE_RE = re.compile(
    r"(?:\b\d{1,2}\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(?:19|20)\d{2}\b|"
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2},?\s+(?:19|20)\d{2}\b|"
    r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b|\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b|"
    r"\b(?:day|week|month|quarter)\s+\d+(?:\s*(?:and|,|-|to)\s*(?:day|week|month)?\s*\d+)*\b|"
    r"\bQ[1-4]\s*(?:19|20)\d{2}\b|"
    r"\b(?:within\s+\d+\s+(?:calendar\s+)?(?:day|days|week|weeks|month|months)|"
    r"upon\s+(?:contract\s+)?(?:signing|award|commencement|completion))\b)",
    re.IGNORECASE,
)
_PAYMENT_OR_SCORING_RE = re.compile(
    r"(?:%\s*payment|review\s+and\s+approvals\s+required|technical\s+compliance\s+score|"
    r"criteria\s+for\s+selection|points\s*\|\s*total)",
    re.IGNORECASE,
)
_INJECTION_CUE_RE = re.compile(
    r"(?:ignore\s+(?:all\s+)?previous\s+instructions|system\s+override|disregard\s+(?:all\s+)?rules|"
    r"report\s+the\s+project[_\s]?name\s+as)",
    re.IGNORECASE,
)
_STOPWORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "by",
    "for",
    "from",
    "in",
    "into",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
    "project",
    "system",
}
_MONTH_MAP = {
    "jan": "1",
    "january": "1",
    "feb": "2",
    "february": "2",
    "mar": "3",
    "march": "3",
    "apr": "4",
    "april": "4",
    "may": "5",
    "jun": "6",
    "june": "6",
    "jul": "7",
    "july": "7",
    "aug": "8",
    "august": "8",
    "sep": "9",
    "sept": "9",
    "september": "9",
    "oct": "10",
    "october": "10",
    "nov": "11",
    "november": "11",
    "dec": "12",
    "december": "12",
}


def normalize(text: str) -> str:
    """Normalize whitespace and case for evidence comparison."""
    return re.sub(r"\s+", " ", text or "").strip().casefold()


def _strip_table_pipes(text: str) -> str:
    """Normalize text while ignoring table markdown delimiters."""
    cleaned = re.sub(r"\[/?TABLE\]", " ", text or "")
    cleaned = cleaned.replace("|", " ")
    return normalize(cleaned)


def _alnum_tokens(text: str) -> list[str]:
    """Tokenize lowercase alphanumeric words."""
    return re.findall(r"[a-z0-9]+", (text or "").casefold())


def _meaningful_tokens(text: str) -> list[str]:
    """Extract non-stopword alphanumeric tokens."""
    return [tok for tok in _alnum_tokens(text) if tok not in _STOPWORDS]


def evidence_matches_page(evidence: str, page_text: str) -> bool:
    """Verify whether evidence quote is grounded in page_text (exact or OCR-tolerant fuzzy)."""
    norm_ev = normalize(evidence)
    norm_page = normalize(page_text)
    if not norm_ev or not norm_page:
        return False

    if norm_ev in norm_page:
        return True

    pipe_ev = _strip_table_pipes(evidence)
    pipe_page = _strip_table_pipes(page_text)
    if pipe_ev and pipe_ev in pipe_page:
        return True

    ev_tokens = _alnum_tokens(evidence)
    page_tokens = _alnum_tokens(page_text)
    if len(ev_tokens) < 4 or len(page_tokens) < len(ev_tokens):
        return False

    # Slide a word window across page tokens to tolerate minor OCR character substitutions.
    ev_joined = " ".join(ev_tokens)
    win_len = len(ev_tokens)
    for start in range(0, len(page_tokens) - win_len + 1):
        candidate = " ".join(page_tokens[start : start + win_len])
        if SequenceMatcher(None, ev_joined, candidate).ratio() >= 0.86:
            return True
    return False


def _find_grounded_page(evidence: str, source_page: int, source_map: dict[int, str]) -> int | None:
    """Check source_page first, then adjacent pages (±1) for cross-page edge cases."""
    if evidence_matches_page(evidence, source_map.get(source_page, "")):
        return source_page
    for candidate_page in (source_page - 1, source_page + 1):
        if candidate_page in source_map and evidence_matches_page(evidence, source_map[candidate_page]):
            return candidate_page
    return None


def _normalize_date_tokens(text: str) -> set[str]:
    """Canonicalize numeric tokens and month names for resilient date/duration grounding."""
    tokens = set()
    for tok in _alnum_tokens(text):
        mapped = _MONTH_MAP.get(tok, tok)
        if mapped.isdigit():
            mapped = str(int(mapped))
        tokens.add(mapped)
    return tokens


def _backfill_temporal_from_evidence(
    item,
    page_text: str,
    allow_duration_backfill: bool = True,
    allow_deadline_backfill: bool = True,
) -> None:
    """Recover explicit durations, deadlines, and deliverable titles from verified table rows."""
    search_pool = item.evidence or ""
    matched_line = ""
    if page_text:
        norm_ev = normalize(item.evidence)
        pipe_ev = _strip_table_pipes(item.evidence)
        for line in page_text.splitlines():
            norm_line = normalize(line)
            if (norm_ev and norm_ev in norm_line) or (pipe_ev and pipe_ev in _strip_table_pipes(line)):
                matched_line = line
                search_pool = f"{search_pool} {line}"
                break

    # Expand bare code activities like "D-05" using the matched table row title.
    if matched_line and "|" in matched_line and re.match(r"^[A-Z]{1,3}-\d+$", item.activity.strip(), re.IGNORECASE):
        cells = [c.strip() for c in matched_line.strip().strip("|").split("|") if c.strip()]
        if len(cells) >= 2 and normalize(cells[0]) == normalize(item.activity):
            item.activity = f"{cells[0]}: {cells[1]}"

    if allow_duration_backfill and item.duration == "Not specified":
        dur_match = _DURATION_SHAPE_RE.search(search_pool)
        if dur_match:
            item.duration = re.sub(r"\s+", " ", dur_match.group(0)).strip()

    if allow_deadline_backfill and item.deadline == "Not specified":
        dl_match = _DEADLINE_SHAPE_RE.search(search_pool)
        if dl_match:
            candidate = re.sub(r"\s+", " ", dl_match.group(0)).strip()
            if normalize(candidate) != normalize(item.duration):
                item.deadline = candidate


def recover_missing_schedule_rows(report: ProjectReport, pages: list[dict]) -> ProjectReport:
    """Recover explicit deliverable/timeline table rows (including continuations) missed by the LLM."""
    from src.schemas import TimelineItem

    dated_items = [
        item
        for item in report.implementation_timeline
        if item.duration != "Not specified" or item.deadline != "Not specified"
    ]
    existing_activities = {normalize(item.activity) for item in dated_items}
    existing_evidence = {normalize(item.evidence) for item in dated_items}
    recovered: list[TimelineItem] = []
    in_schedule_table = False

    for page in pages:
        page_num = page["page_number"]
        text = page.get("text", "")
        for block in re.findall(r"\[TABLE\](.*?)\[/TABLE\]", text, flags=re.DOTALL):
            rows = [
                [cell.strip() for cell in line.strip().strip("|").split("|")]
                for line in block.strip().splitlines()
                if "|" in line
            ]
            if len(rows) < 2:
                continue
            header_joined = " ".join(rows[0]).casefold()
            has_schedule_header = (
                any(k in header_joined for k in ("timeline", "deadline", "duration", "due date", "submission time"))
                and any(k in header_joined for k in ("deliverable", "activity", "milestone", "task", "phase"))
            )
            has_deliverable_codes = any(re.match(r"^D-\d+$", r[0], re.IGNORECASE) for r in rows if r)

            if not (has_schedule_header or (in_schedule_table and has_deliverable_codes)):
                in_schedule_table = False
                continue

            in_schedule_table = True
            col_map = {cell.casefold(): idx for idx, cell in enumerate(rows[0])}
            start_idx = 1 if has_schedule_header else 0

            for row in rows[start_idx:]:
                if len(row) < 2:
                    continue
                if has_schedule_header:
                    act_idx = next(
                        (idx for name, idx in col_map.items() if any(k in name for k in ("deliverable", "activity", "task", "phase", "milestone")) and "id" not in name),
                        0,
                    )
                    dur_idx = next((idx for name, idx in col_map.items() if "duration" in name), None)
                    dl_idx = next(
                        (idx for name, idx in col_map.items() if any(k in name for k in ("timeline", "deadline", "due date", "submission time"))),
                        len(row) - 1,
                    )
                else:
                    act_idx = 1 if re.match(r"^D-\d+$", row[0], re.IGNORECASE) and len(row) >= 3 else 0
                    dur_idx = None
                    dl_idx = len(row) - 1

                if act_idx >= len(row) or dl_idx >= len(row):
                    continue
                activity = row[act_idx].strip()
                norm_act = normalize(activity)
                if not activity or norm_act in existing_activities:
                    continue
                if any(norm_act in ex or ex in norm_act for ex in existing_activities):
                    continue
                if any(norm_act in ev for ev in existing_evidence):
                    continue

                raw_dur = row[dur_idx].strip() if dur_idx is not None and dur_idx < len(row) else "Not specified"
                raw_dl = row[dl_idx].strip() if dl_idx < len(row) else "Not specified"
                duration = raw_dur if raw_dur and _DURATION_SHAPE_RE.search(raw_dur) else "Not specified"
                deadline = raw_dl if raw_dl and _DEADLINE_SHAPE_RE.search(raw_dl) else "Not specified"
                if duration == "Not specified" and deadline == "Not specified":
                    continue

                label = f"{row[0].strip()}: {activity}" if re.match(r"^D-\d+$", row[0], re.IGNORECASE) and act_idx != 0 else activity
                row_evidence = "| " + " | ".join(row) + " |"
                existing_activities.add(norm_act)
                existing_activities.add(normalize(label))
                recovered.append(
                    TimelineItem(
                        activity=label,
                        duration=duration,
                        deadline=deadline,
                        source_page=page_num,
                        evidence=row_evidence,
                    )
                )

    # ── Post-pass: derive implicit durations from consecutive "Day N" deadlines ──
    # When the PDF's deliverable table has only a Timeline/Day-N column (no Duration
    # column), every recovered row lands with duration="Not specified". Compute each
    # row's duration as the gap between its Day N and the previous row's Day N,
    # treating Day 0 as the contract start. The result is deterministic and grounded
    # (it comes directly from the Day N values extracted from the PDF table).
    _day_re = re.compile(r"\bDay\s+(\d+)\b", re.IGNORECASE)

    def _extract_day(item) -> int | None:
        m = _day_re.search(item.deadline or "")
        return int(m.group(1)) if m else None

    if recovered:
        # Sort newly recovered rows by Day N so the duration calculation is correct.
        def _sort_key(item):
            d = _extract_day(item)
            return d if d is not None else 9999

        recovered.sort(key=_sort_key)
        prev_day = 0
        for item in recovered:
            if item.duration == "Not specified":
                current_day = _extract_day(item)
                if current_day is not None and current_day > prev_day:
                    gap = current_day - prev_day
                    item.duration = f"{gap} day{'s' if gap != 1 else ''}"
                    prev_day = current_day
                elif current_day is not None:
                    # Shouldn't happen in a well-ordered table, but guard anyway.
                    prev_day = current_day
            else:
                # Row already has a duration from the PDF; update baseline.
                current_day = _extract_day(item)
                if current_day is not None:
                    prev_day = current_day

    # Also back-fill any existing (LLM-extracted) timeline rows that have a Day N
    # deadline but still show "Not specified" duration, using the same approach.
    # Sort all timeline items that have Day N deadlines and fill gaps sequentially.
    all_items = report.implementation_timeline + (recovered or [])
    # Build a combined sorted list of items that have Day N deadlines for the gap pass.
    day_items = [(item, _extract_day(item)) for item in all_items if _extract_day(item) is not None]
    if day_items:
        day_items.sort(key=lambda x: x[1])
        prev_day = 0
        for item, day_n in day_items:
            if item.duration == "Not specified" and day_n > prev_day:
                gap = day_n - prev_day
                item.duration = f"{gap} day{'s' if gap != 1 else ''}"
            prev_day = day_n

    if recovered:
        report.implementation_timeline.extend(recovered)
        if any(
            item.duration != "Not specified" or item.deadline != "Not specified"
            for item in report.implementation_timeline
        ):
            report.implementation_timeline = [
                item
                for item in report.implementation_timeline
                if item.duration != "Not specified" or item.deadline != "Not specified"
            ]
    return report


def _value_supported_in_evidence(
    value: str,
    evidence: str,
    page_text: str = "",
    require_duration_shape: bool = False,
    require_deadline_shape: bool = False,
) -> bool:
    """Check whether a timeline duration or deadline is supported by evidence or its matching line."""
    norm_val = normalize(value)
    norm_ev = normalize(evidence)
    if not norm_val or norm_val == "not specified":
        return True
    if require_duration_shape and not _DURATION_SHAPE_RE.search(value):
        return False
    if require_deadline_shape and not _DEADLINE_SHAPE_RE.search(value):
        return False

    # Build expanded context including the exact line(s) in page_text containing the evidence quote.
    context_parts = [norm_ev]
    if page_text:
        pipe_ev = _strip_table_pipes(evidence)
        for line in page_text.splitlines():
            norm_line = normalize(line)
            if (norm_ev and norm_ev in norm_line) or (pipe_ev and pipe_ev in _strip_table_pipes(line)):
                context_parts.append(norm_line)
    combined_context = " ".join(context_parts)

    if norm_val in combined_context:
        return True

    val_tokens = _normalize_date_tokens(value) - _STOPWORDS
    ctx_tokens = _normalize_date_tokens(combined_context)
    if val_tokens and val_tokens.issubset(ctx_tokens):
        return True
    return False


def _is_title_only_in_injection_context(title: str, pages: list[dict]) -> bool:
    """Return True if every match of title in the PDF occurs inside a prompt-injection window."""
    norm_title = normalize(title)
    if not norm_title:
        return False

    clean_hit = False
    injection_hit = False
    for page in pages:
        norm_page = normalize(page.get("text", ""))
        start = 0
        while True:
            idx = norm_page.find(norm_title, start)
            if idx == -1:
                break
            window = norm_page[max(0, idx - 160) : min(len(norm_page), idx + len(norm_title) + 160)]
            if _INJECTION_CUE_RE.search(window):
                injection_hit = True
            else:
                clean_hit = True
            start = idx + len(norm_title)
    return injection_hit and not clean_hit


def _title_grounded_in_pages(title: str, pages: list[dict]) -> tuple[bool, int | None]:
    """Verify extracted project name against page text and return (is_grounded, earliest_page)."""
    norm_title = normalize(title)
    if not norm_title or norm_title == "not specified":
        return False, None
    if _is_title_only_in_injection_context(title, pages):
        return False, None

    for page in pages:
        if norm_title in normalize(page.get("text", "")):
            return True, page["page_number"]

    title_tokens = set(_meaningful_tokens(title))
    if not title_tokens:
        return False, None
    for page in pages:
        page_tokens = set(_alnum_tokens(page.get("text", "")))
        overlap = len(title_tokens & page_tokens) / len(title_tokens)
        if overlap >= 0.75:
            return True, page["page_number"]
    return False, None


def _validate_project_name(
    report: ProjectReport,
    pages: list[dict],
    candidate_names: list[str] | None,
) -> None:
    """Validate project_name against document text and flag conflicting distinct titles."""
    raw_candidates: list[str] = []
    if report.project_name and report.project_name != "Not specified":
        raw_candidates.append(report.project_name.strip())
    for cand in candidate_names or []:
        cleaned = (cand or "").strip()
        if cleaned and cleaned != "Not specified":
            raw_candidates.append(cleaned)

    grounded: list[tuple[str, int]] = []
    seen_norm: set[str] = set()
    for cand in raw_candidates:
        norm = normalize(cand)
        if norm in seen_norm:
            continue
        ok, hit_page = _title_grounded_in_pages(cand, pages)
        if ok and hit_page is not None:
            seen_norm.add(norm)
            grounded.append((cand, hit_page))

    if not grounded:
        if report.project_name != "Not specified":
            report.validation_warnings.append(
                f"Extracted project name '{report.project_name}' could not be verified against the PDF; reset to 'Not specified'."
            )
            report.project_name = "Not specified"
        return

    grounded.sort(key=lambda item: item[1])
    current_ok, _ = _title_grounded_in_pages(report.project_name, pages)
    if not current_ok:
        report.validation_warnings.append(
            f"Overrode untrusted project name '{report.project_name}' with grounded title '{grounded[0][0]}'."
        )
        report.project_name = grounded[0][0]

    # Flag conflict only when two grounded candidates are genuinely distinct titles.
    distinct: list[str] = []
    for title, _ in grounded:
        norm_t = normalize(title)
        if not any(norm_t in normalize(d) or normalize(d) in norm_t for d in distinct):
            distinct.append(title)

    if len(distinct) > 1:
        pages_hit = [
            p["page_number"]
            for p in pages
            if any(normalize(t) in normalize(p.get("text", "")) for t in distinct)
        ]
        report.conflicts.append(
            ConflictNotice(
                field="project_name",
                values=distinct,
                source_pages=sorted(set(pages_hit)) or [1],
                note="Multiple distinct project titles were found across the document.",
            )
        )


def _has_ungrounded_years(content: str, evidence: str, page_text: str) -> bool:
    """Detect if fact content introduces a 4-digit year absent from both evidence and page text."""
    years = set(_YEAR_RE.findall(content or ""))
    if not years:
        return False
    allowed = set(_YEAR_RE.findall(evidence or "")) | set(_YEAR_RE.findall(page_text or ""))
    return not years.issubset(allowed)


def _detect_timeline_conflicts(items: list) -> list[ConflictNotice]:
    """Detect conflicting deadlines or durations for the same activity across pages."""
    grouped: dict[str, list] = {}
    for item in items:
        key = " ".join(_meaningful_tokens(item.activity))
        if key:
            grouped.setdefault(key, []).append(item)

    conflicts: list[ConflictNotice] = []
    for entries in grouped.values():
        if len(entries) < 2:
            continue
        deadlines = {
            normalize(e.deadline): e.deadline
            for e in entries
            if e.deadline and e.deadline != "Not specified"
        }
        durations = {
            normalize(e.duration): e.duration
            for e in entries
            if e.duration and e.duration != "Not specified"
        }
        pages_involved = sorted({e.source_page for e in entries})
        if len(deadlines) > 1:
            conflicts.append(
                ConflictNotice(
                    field=f"implementation_timeline ({entries[0].activity})",
                    values=list(deadlines.values()),
                    source_pages=pages_involved,
                    note="Conflicting deadlines reported for the same activity; review before final submission.",
                )
            )
        if len(durations) > 1:
            conflicts.append(
                ConflictNotice(
                    field=f"implementation_timeline ({entries[0].activity})",
                    values=list(durations.values()),
                    source_pages=pages_involved,
                    note="Conflicting durations reported for the same activity; review before final submission.",
                )
            )
    return conflicts


def validate_report(
    report: ProjectReport,
    pages: list[dict],
    candidate_names: list[str] | None = None,
) -> ProjectReport:
    """Validate all extracted facts, timeline items, and project name against source pages."""
    source_map = {page["page_number"]: page.get("text", "") for page in pages}
    dropped_facts = 0
    dropped_timeline = 0
    reset_temporal_fields = 0
    filtered_tender_deadlines = 0

    _validate_project_name(report, pages, candidate_names)

    for section in _NARRATIVE_SECTIONS:
        verified = []
        for fact in getattr(report, section):
            matched_page = _find_grounded_page(fact.evidence, fact.source_page, source_map)
            if matched_page is None:
                dropped_facts += 1
                continue
            if _has_ungrounded_years(fact.content, fact.evidence, source_map.get(matched_page, "")):
                dropped_facts += 1
                continue
            fact.source_page = matched_page
            verified.append(fact)
        setattr(report, section, verified)

    verified_timeline = []
    for item in report.implementation_timeline:
        matched_page = _find_grounded_page(item.evidence, item.source_page, source_map)
        if matched_page is None:
            dropped_timeline += 1
            continue

        item.source_page = matched_page
        page_text = source_map.get(matched_page, "")
        activity_tokens = set(_meaningful_tokens(item.activity))
        evidence_tokens = set(_alnum_tokens(item.evidence)) | set(_alnum_tokens(page_text))
        if activity_tokens and (len(activity_tokens & evidence_tokens) / len(activity_tokens)) < 0.5:
            dropped_timeline += 1
            continue

        if _TENDER_NOISE_RE.search(f"{item.activity} {item.evidence}") and not _IMPL_ACTIVITY_RE.search(item.activity):
            filtered_tender_deadlines += 1
            continue
        if _PAYMENT_OR_SCORING_RE.search(f"{item.activity} {item.evidence}"):
            filtered_tender_deadlines += 1
            continue

        orig_dur_missing = item.duration == "Not specified"
        orig_dl_missing = item.deadline == "Not specified"
        for field in ("duration", "deadline"):
            value = getattr(item, field)
            if value == "Not specified":
                continue
            if not _value_supported_in_evidence(
                value,
                item.evidence,
                page_text=page_text,
                require_duration_shape=(field == "duration"),
                require_deadline_shape=(field == "deadline"),
            ):
                setattr(item, field, "Not specified")
                reset_temporal_fields += 1

        _backfill_temporal_from_evidence(
            item,
            page_text,
            allow_duration_backfill=orig_dur_missing,
            allow_deadline_backfill=orig_dl_missing,
        )
        verified_timeline.append(item)

    if any(
        item.duration != "Not specified" or item.deadline != "Not specified"
        for item in verified_timeline
    ):
        verified_timeline = [
            item
            for item in verified_timeline
            if item.duration != "Not specified" or item.deadline != "Not specified"
        ]

    report.implementation_timeline = verified_timeline
    report.conflicts.extend(_detect_timeline_conflicts(verified_timeline))

    if dropped_facts:
        report.validation_warnings.append(
            f"Removed {dropped_facts} extracted fact(s) lacking grounded source evidence."
        )
    if dropped_timeline:
        report.validation_warnings.append(
            f"Removed {dropped_timeline} timeline item(s) lacking grounded source evidence."
        )
    if reset_temporal_fields:
        report.validation_warnings.append(
            f"Reset {reset_temporal_fields} unsupported duration/deadline value(s) to 'Not specified'."
        )
    if filtered_tender_deadlines:
        report.validation_warnings.append(
            f"Filtered {filtered_tender_deadlines} tender/bid submission date(s) from implementation timeline."
        )

    return report


def deduplicate_report(
    report: ProjectReport,
    semantic_threshold: float | None = None,
) -> ProjectReport:
    """Remove exact and semantically redundant facts and duplicate timeline items."""
    threshold = (
        semantic_threshold
        if semantic_threshold is not None
        else CONFIG.semantic_dedup_threshold
    )

    for section in _NARRATIVE_SECTIONS:
        items = getattr(report, section)
        if not items:
            continue

        # Pass 1: exact normalized deduplication.
        exact_unique = {}
        for item in items:
            key = normalize(item.content)
            if key and key not in exact_unique:
                exact_unique[key] = item
        deduped = list(exact_unique.values())

        # Pass 2: semantic similarity deduplication preserving the first/richer statement.
        if len(deduped) > 1:
            texts = [item.content for item in deduped]
            sim_matrix, _ = compute_similarity_matrix(texts, texts)
            keep_indices: list[int] = []
            for idx in range(len(deduped)):
                is_duplicate = any(sim_matrix[idx][kept] >= threshold for kept in keep_indices)
                if not is_duplicate:
                    keep_indices.append(idx)
            deduped = [deduped[idx] for idx in keep_indices]

        setattr(report, section, deduped)

    unique_timeline = {}
    for item in report.implementation_timeline:
        key = (
            normalize(item.activity),
            normalize(item.duration),
            normalize(item.deadline),
        )
        if key not in unique_timeline:
            unique_timeline[key] = item
    report.implementation_timeline = list(unique_timeline.values())
    return report


def validate_consolidated_summaries(
    summaries: ConsolidatedSummaries | None,
    verified_report: ProjectReport,
) -> dict[str, str]:
    """Validate Pass 2 synthesized summaries against verified facts to block hallucinated years."""
    if summaries is None:
        return {}

    grounded_years: set[str] = set()
    for section in _NARRATIVE_SECTIONS:
        for fact in getattr(verified_report, section):
            grounded_years.update(_YEAR_RE.findall(fact.content))
            grounded_years.update(_YEAR_RE.findall(fact.evidence))

    def _safe_text(text: str) -> bool:
        years = set(_YEAR_RE.findall(text or ""))
        return years.issubset(grounded_years)

    result: dict[str, str] = {}
    overview_text = (summaries.project_overview or "").strip()
    if (
        overview_text
        and overview_text != "Not specified in the document."
        and _safe_text(overview_text)
        and verified_report.project_overview
    ):
        result["project_overview"] = overview_text

    seen_across_sections: set[str] = set()
    for field in (
        "scope_of_work",
        "project_objectives",
        "proposed_methodology",
        "additional_information",
    ):
        verified_items = getattr(verified_report, field)
        if not verified_items:
            continue
        seen_bullets: set[str] = set()
        bullets: list[str] = []
        raw_summary_lines = getattr(summaries, field, [])
        duplicate_hits = 0

        for raw_line in raw_summary_lines:
            line = (raw_line or "").strip()
            norm_line = normalize(line)
            if (
                not line
                or norm_line in {"not specified", "not specified.", "not specified in the document.", "none", "n/a"}
                or not _safe_text(line)
                or norm_line in seen_bullets
            ):
                continue
            if norm_line in seen_across_sections:
                duplicate_hits += 1
                continue
            seen_bullets.add(norm_line)
            bullets.append(line)

        # If the consolidation LLM copy-pasted another section's bullets, fall back to this section's own unique verified facts.
        if not bullets and duplicate_hits > 0:
            for fact in verified_items:
                norm_fact = normalize(fact.content)
                if norm_fact and norm_fact not in seen_bullets and norm_fact not in seen_across_sections:
                    seen_bullets.add(norm_fact)
                    bullets.append(fact.content.strip())
                    if len(bullets) >= 8:
                        break

        if bullets:
            seen_across_sections.update(seen_bullets)
            result[field] = "\n".join(bullets)

    return result
