
from typing import Literal
from pydantic import BaseModel, Field, field_validator

RetrievalMode = Literal["bm25", "dense", "hybrid", "rerank"]

class RAGRequest(BaseModel):
    question: str = Field(min_length=2, max_length=300)
    mode: RetrievalMode = "hybrid"
    top_k: int = Field(default=5, ge=1, le=10)
    rewrite: bool = False

    @field_validator("question", mode="before")
    @classmethod
    def strip_question(cls, value):
        return value.strip() if isinstance(value, str) else value

class EvidenceQuote(BaseModel):
    pmid: str = Field(min_length=1, max_length=20)
    quote: str = Field(min_length=12, max_length=1200)

    @field_validator("quote", mode="before")
    @classmethod
    def strip_quote(cls, value):
        return " ".join(value.split()) if isinstance(value, str) else value

class GeneratedClaim(BaseModel):
    claim_id: str = Field(min_length=1, max_length=30)
    text: str = Field(min_length=5, max_length=2000)
    citation_pmids: list[str] = Field(min_length=1, max_length=10)
    evidence_quotes: list[EvidenceQuote] = Field(min_length=1, max_length=10)

    @field_validator("citation_pmids")
    @classmethod
    def unique_pmids(cls, value):
        if len(value) != len(set(value)):
            raise ValueError("citation_pmids must be unique")
        return value

class GeneratedConflict(BaseModel):
    topic: str = Field(min_length=3, max_length=300)
    description: str = Field(min_length=5, max_length=2000)
    pmids: list[str] = Field(min_length=2, max_length=10)
    evidence_quotes: list[EvidenceQuote] = Field(min_length=2, max_length=20)

    @field_validator("pmids")
    @classmethod
    def unique_pmids(cls, value):
        if len(value) != len(set(value)):
            raise ValueError("conflict PMIDs must be unique")
        return value

class GeneratedRAGPayload(BaseModel):
    answer_summary: str = Field(min_length=1, max_length=4000)
    claims: list[GeneratedClaim] = Field(default_factory=list, max_length=30)
    conflicts: list[GeneratedConflict] = Field(default_factory=list, max_length=10)
    limitations: list[str] = Field(default_factory=list, max_length=20)

class EvidenceSource(BaseModel):
    pmid: str
    title: str
    journal: str | None = None
    year: str | None = None
    url: str | None = None
    abstract_truncated: bool = False

class ValidatedClaim(BaseModel):
    claim_id: str
    text: str
    citation_pmids: list[str]
    evidence_quotes: list[EvidenceQuote]

class ValidatedConflict(BaseModel):
    topic: str
    description: str
    pmids: list[str]
    evidence_quotes: list[EvidenceQuote]

class RejectedOutput(BaseModel):
    item_type: Literal["claim", "conflict"]
    item_id: str
    reason: str

class RAGResponse(BaseModel):
    question: str
    answer_summary: str
    claims: list[ValidatedClaim] = Field(default_factory=list)
    conflicts: list[ValidatedConflict] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    evidence_sources: list[EvidenceSource] = Field(default_factory=list)
    retrieved_pmids: list[str] = Field(default_factory=list)
    evidence_count: int = 0
    requested_mode: RetrievalMode
    actual_mode: RetrievalMode | str
    score_type: str | None = None
    citation_validation_status: Literal[
        "not_applicable", "verified_quote_presence", "partial", "rejected", "no_claims"
    ]
    claim_entailment_status: Literal["not_assessed"] = "not_assessed"
    rejected_outputs: list[RejectedOutput] = Field(default_factory=list)
    abstained: bool = False
    model: str
    latency_ms: float
    warnings: list[str] = Field(default_factory=list)
