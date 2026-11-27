"""Pydantic schemas for structured project extraction, validation, and reporting."""

from pydantic import BaseModel, Field


class TimelineItem(BaseModel):
    """Single implementation activity with duration, deadline, and grounded source evidence."""

    activity: str
    duration: str = "Not specified"
    deadline: str = "Not specified"
    source_page: int = Field(ge=1)
    evidence: str


class ExtractedFact(BaseModel):
    """Extracted project fact tied to its source page and supporting verbatim quote."""

    content: str
    source_page: int = Field(ge=1)
    evidence: str


class ConflictNotice(BaseModel):
    """Represents conflicting information detected across different document pages."""

    field: str
    values: list[str]
    source_pages: list[int]
    note: str


class ExtractionBatchOutput(BaseModel):
    """Structured schema returned by the local LLM for each batch of document chunks."""

    project_name: str = "Not specified"
    candidate_project_names: list[str] = Field(default_factory=list)
    project_overview: list[ExtractedFact] = Field(default_factory=list)
    scope_of_work: list[ExtractedFact] = Field(default_factory=list)
    project_objectives: list[ExtractedFact] = Field(default_factory=list)
    proposed_methodology: list[ExtractedFact] = Field(default_factory=list)
    implementation_timeline: list[TimelineItem] = Field(default_factory=list)
    additional_information: list[ExtractedFact] = Field(default_factory=list)


class ConsolidatedSummaries(BaseModel):
    """Concise synthesized section summaries produced from evidence-validated facts."""

    project_name: str = "Not specified"
    project_overview: str = "Not specified in the document."
    scope_of_work: list[str] = Field(default_factory=list)
    project_objectives: list[str] = Field(default_factory=list)
    proposed_methodology: list[str] = Field(default_factory=list)
    additional_information: list[str] = Field(default_factory=list)


class ProjectReport(BaseModel):
    """Final validated project report containing facts, timelines, summaries, and audit notes."""

    project_name: str = "Not specified"
    project_overview: list[ExtractedFact] = Field(default_factory=list)
    scope_of_work: list[ExtractedFact] = Field(default_factory=list)
    project_objectives: list[ExtractedFact] = Field(default_factory=list)
    proposed_methodology: list[ExtractedFact] = Field(default_factory=list)
    implementation_timeline: list[TimelineItem] = Field(default_factory=list)
    additional_information: list[ExtractedFact] = Field(default_factory=list)
    section_summaries: dict[str, str] = Field(default_factory=dict)
    conflicts: list[ConflictNotice] = Field(default_factory=list)
    validation_warnings: list[str] = Field(default_factory=list)
