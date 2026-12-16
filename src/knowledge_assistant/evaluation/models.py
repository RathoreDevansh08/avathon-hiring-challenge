"""Pydantic models crossing the evaluation module boundary (re-exported by `api.py`)."""

from datetime import date
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from knowledge_assistant.retrieval import SearchFilters

RetrievalVariant = Literal["hybrid", "hybrid+graph"]


class GoldenQuery(BaseModel):
    id: str  # e.g. GQ-ENT-04, GQ-OOS-02, GQ-ACL-01
    query: str
    as_user: str  # username whose ACL applies
    kind: Literal["in_scope", "out_of_scope", "acl_probe"] = "in_scope"
    filters: SearchFilters = Field(default_factory=SearchFilters)
    expected_filters: SearchFilters | None = None  # what understand_query should extract
    relevant_doc_ids: dict[str, int] = Field(default_factory=dict)  # doc id -> grade (2 | 1)
    forbidden_doc_ids: list[str] = Field(default_factory=list)  # ACL probes: must never appear
    key_facts: list[str] = Field(default_factory=list)
    expected_categories: list[str] = Field(default_factory=list)
    split: Literal["dev", "holdout"] = "dev"


class QueryResult(BaseModel):
    query_id: str
    variant: RetrievalVariant
    retrieved_doc_ids: list[str]
    metrics: dict[str, float]
    answer_text: str | None = None
    refused: bool = False
    trace_id: UUID | None = None


class RunSummary(BaseModel):
    run_id: UUID
    started_on: date
    git_sha: str
    corpus_hash: str
    judge_model: str
    judge_prompt_version: str
    metrics: dict[str, dict[str, float]]  # variant -> metric -> value
    targets_met: dict[str, bool]
    results: list[QueryResult] = Field(default_factory=list)
