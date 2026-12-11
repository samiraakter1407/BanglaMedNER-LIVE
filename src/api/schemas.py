from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field, field_validator

EntityCategory = Literal["DISEASE", "SYMPTOM", "MEDICATION", "PROCEDURE", "ANATOMY"]
ModelChoice = Literal["banglabert", "baseline"]


class ExtractRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Bangla, Banglish, or code-mixed clinical text (1 to 2,000 characters).",
        examples=["রোগীর ৩ দিন ধরে তীব্র জ্বর ও মাথাব্যথা আছে, প্যারাসিটামল দেওয়া হয়েছে।"],
    )
    model: ModelChoice = Field(
        default="banglabert",
        description="NER backend to run: fine-tuned 'banglabert' or dictionary 'baseline'.",
    )
    map_concepts: bool = Field(
        default=True,
        description="Whether to link extracted entities to standardized English concepts via FAISS.",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of top English concept candidates to retrieve per entity.",
    )

    @field_validator("text")
    @classmethod
    def reject_whitespace_only(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Input text must not be empty or whitespace-only.")
        if len(value) > 2000:
            raise ValueError("Input text must not exceed 2,000 characters.")
        return value


class ConceptCandidate(BaseModel):
    rank: int
    concept_id: str
    preferred_term: str
    category: EntityCategory
    cosine_similarity: float


class ExtractedEntity(BaseModel):
    text: str
    label: EntityCategory
    start_char: int
    end_char: int
    confidence: float = Field(..., ge=0.0, le=1.0)
    mapped_concept: Optional[ConceptCandidate] = None
    concept_candidates: List[ConceptCandidate] = Field(default_factory=list)


class ExtractResponse(BaseModel):
    normalized_text: str
    model_used: ModelChoice
    concept_mapping_enabled: bool
    entity_count: int
    entities: List[ExtractedEntity]
    latency_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    ner_model_loaded: bool
    baseline_ready: bool
    faiss_index_loaded: bool
    concept_count: int
    ner_model_dir: str
