from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=2, max_length=1500)
    session_id: str | None = None
    mode: Literal["gemini", "local"] | None = Field(
        default=None,
        description="Preferred answering mode: 'gemini' for model-assisted answers or 'local' for offline local notes only.",
    )


class Citation(BaseModel):
    id: str
    title: str
    url: str
    source_type: str
    standard_number: str | None = None
    year: str | None = None
    verification_status: str | None = None
    has_conflict: bool = False
    warning: str | None = None


class ChatResponse(BaseModel):
    answer: str
    answer_mode: str
    active_mode: str = "local"
    citations: list[Citation]
    suggested_followups: list[str]
    session_id: str
    service_notice: str
    retrieval_confidence: str
    interpreted_question: str | None = None
    warnings: list[str] = Field(default_factory=list)
    provider_error: str | None = None
