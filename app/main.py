"""FastAPI application for the BIS Saathi source-grounded assistant."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.schemas import ChatRequest, ChatResponse, Citation
from app.services.answering import (
    NOTICE,
    answer_general_question,
    answer_question,
    refine_bis_question,
)
from app.services.query_routing import (
    calculate_expression,
    is_bis_question,
    is_high_stakes_general_question,
)
from app.services.retrieval import (
    GENERIC_TERMS,
    MIN_CANDIDATE_SCORE,
    MIN_RETRIEVAL_SCORE,
    STOPWORDS,
    load_candidate_documents,
    load_documents,
    retrieve,
    tokenize,
)

app = FastAPI(
    title="BIS Saathi",
    version="1.2.0",
    description="Independent source-grounded information assistant for Indian Standards and BIS services",
)
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")

documents = load_documents()
candidate_documents = load_candidate_documents()
sessions: dict[str, list[dict]] = defaultdict(list)

VAGUE_PHRASES = {
    "i want it", "i want that", "i need it", "i need that", "want it", "need it",
    "help me", "tell me", "tell me more", "tell me more about it", "explain it",
    "explain this", "more about it", "what about it", "do it", "can you elaborate",
    "hello", "hi", "hey",
}
SPECIFIC_SINGLE_TERMS = {
    "bis", "qco", "huid", "hallmark", "hallmarking", "isi", "crs", "fmcs",
}
FOLLOWUP_TERMS = ("it", "that", "those", "this", "they", "them", "how about", "what about", "is it mandatory", "and gold", "where to apply")

# Build a set of corpus topic/standard tokens so specific queries like "helmets" or "14543" are not treated as vague
CORPUS_TOKENS = {
    tok
    for doc in documents
    for tok in tokenize(" ".join([
        doc.get("title", ""),
        doc.get("standard_number", ""),
        doc.get("topic", ""),
        " ".join(doc.get("keywords", [])),
    ]))
    if tok not in STOPWORDS
}


def needs_clarification(message: str, history: list[dict] | None = None) -> bool:
    """Check if message is too vague to retrieve evidence or determine intent."""
    normalized = " ".join(message.casefold().strip().rstrip(".!?").split())
    if not normalized:
        return True

    # Standard identifiers like "IS 4151" or "IS 14543" are specific
    if re.search(r"\bis\s*\d{2,6}", normalized, re.I):
        return False

    # Asking which standard applies without naming a product, material, or scope
    if re.search(
        r"\b(?:which|what)\s+(?:indian\s+)?standards?\s+(?:applies|for|do\s+i\s+need|to\s+use)\b.*\b(?:my|this|the|a)?\s*product\b",
        normalized,
    ) or normalized in {
        "which standard applies to my product",
        "which standard applies",
        "which standard do i need",
    }:
        return True

    meaningful_words = set(tokenize(normalized)) - STOPWORDS
    has_context = bool(history and any(turn.get("role") == "user" for turn in history))

    # If user says a vague phrase in the middle of a conversation, context can resolve it
    if has_context and (normalized in VAGUE_PHRASES or len(meaningful_words) < 2):
        return False

    if normalized in VAGUE_PHRASES or not meaningful_words:
        return True

    # If only 1 meaningful word: check if it's a known BIS term or corpus token (e.g. helmets, steel, water)
    if len(meaningful_words) < 2:
        if meaningful_words & SPECIFIC_SINGLE_TERMS:
            return False
        if meaningful_words & CORPUS_TOKENS:
            return False
        return True

    return False


def clarification_answer(question: str, history: list[dict], weak_match: bool = False) -> str:
    previous_question = next((turn["content"] for turn in reversed(history) if turn["role"] == "user"), None)
    if previous_question:
        return f"Do you mean more about your earlier question - '{previous_question}' - or a different product or BIS topic?"
    if weak_match:
        return f"I couldn't find a strong source match for '{question}' in the available records. Could you name the specific product, material, or standard?"
    return f"I need a little more context for '{question}'. Which product, material, or BIS topic do you mean?"


def _record_turn(history: list[dict], question: str, answer: str) -> None:
    history.extend([{"role": "user", "content": question}, {"role": "assistant", "content": answer}])
    history[:] = history[-12:]


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/api/health")
def health():
    settings = get_settings()
    llm_active = settings.llm_provider.casefold() == "gemini" and bool(settings.gemini_api_key)
    source_files = sorted({doc.get("source_file", "unknown") for doc in documents})
    return {
        "status": "ok",
        "mode": "gemini" if llm_active else "local",
        "available_modes": ["gemini", "local"],
        "llm_provider": settings.llm_provider,
        "llm_configured": llm_active,
        "gemini_model": settings.gemini_model if llm_active else None,
        "corpus_items": len(documents),
        "curated_knowledge_items": sum(doc.get("source_kind") == "knowledge" for doc in documents),
        "imported_reference_items": sum(str(doc.get("source_kind", "")).startswith("imported_") for doc in documents),
        "candidate_standards": len(candidate_documents),
        "corpus_sources": source_files,
    }


@app.get("/api/topics")
def topics():
    return [
        {
            "id": d["id"],
            "topic": d["topic"],
            "title": d["title"],
            "summary": d["summary"],
            "standard_number": d.get("standard_number"),
            "year": d.get("year"),
            "citation": {"title": d["source_type"], "url": d["url"]},
            "trust_status": d.get("trust_status"),
            "has_conflict": d.get("has_conflict", False),
            "warning": d.get("warning"),
        }
        for d in documents
    ]


@app.get("/api/standards/search")
def search_standards(q: str, limit: int = 8):
    """Search source-supplied standard records; results are not compliance decisions."""
    query = q.strip()
    if len(query) < 2:
        raise HTTPException(status_code=422, detail="Enter at least two characters to search.")
    matches = retrieve(query, candidate_documents, limit=max(1, min(limit, 20)))
    return {
        "query": query,
        "verification_status": "imported_unverified_or_review_required",
        "notice": "These are imported catalogue records, not current compliance determinations. Check the edition, scope, amendments, and QCO with BIS.",
        "results": [
            {
                "standard_number": doc.get("standard_number"),
                "year": doc.get("year"),
                "title": doc["title"],
                "product_category": doc["topic"],
                "summary": doc["summary"],
                "score": round(score, 3),
                "url": doc["url"],
                "status": doc.get("trust_status", "unverified imported record"),
                "has_conflict": doc.get("has_conflict", False),
                "conflict_details": doc.get("conflict_details", []),
            }
            for doc, score in matches
            if score >= MIN_CANDIDATE_SCORE
        ],
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest):
    question = payload.message.strip()
    if len(question) < 2:
        raise HTTPException(status_code=422, detail="Please enter a question with at least two characters.")

    sid = payload.session_id or str(uuid4())
    history = sessions[sid]
    settings = get_settings()

    # Determine desired mode: explicitly passed in payload, else configured provider
    mode_preference: Literal["gemini", "local"]
    if payload.mode in ("gemini", "local"):
        mode_preference = payload.mode
    else:
        # Default to gemini if configured, else local
        mode_preference = "gemini" if settings.llm_provider.casefold() == "gemini" and settings.gemini_api_key else "local"

    if needs_clarification(question, history):
        answer = clarification_answer(question, history)
        _record_turn(history, question, answer)
        return ChatResponse(
            answer=answer,
            answer_mode="clarification",
            active_mode=mode_preference,
            citations=[],
            suggested_followups=[],
            session_id=sid,
            service_notice=NOTICE,
            retrieval_confidence="none",
        )

    arithmetic = calculate_expression(question)
    if arithmetic is not None:
        answer = f"{question} = {arithmetic}"
        _record_turn(history, question, answer)
        return ChatResponse(
            answer=answer,
            answer_mode="calculator",
            active_mode="local",
            citations=[],
            suggested_followups=[],
            session_id=sid,
            service_notice=NOTICE,
            retrieval_confidence="not_applicable",
        )

    prior_user = next((turn["content"] for turn in reversed(history) if turn["role"] == "user"), "")
    is_followup = bool(history) and any(term in question.casefold() for term in FOLLOWUP_TERMS)
    bis_intent = is_bis_question(question) or (is_followup and is_bis_question(prior_user))

    if not bis_intent:
        if is_high_stakes_general_question(question):
            answer, mode, p_err = (
                "I can't provide medical, legal, financial, or other high-stakes advice.",
                "safety_refusal",
                None,
            )
        else:
            gen_res = answer_general_question(question, history, mode=mode_preference)
            answer, mode = gen_res
            p_err = getattr(gen_res, "provider_error", None)

        _record_turn(history, question, answer)
        return ChatResponse(
            answer=answer,
            answer_mode=mode,
            active_mode="gemini" if mode == "general_gemini" else "local",
            citations=[],
            suggested_followups=[],
            session_id=sid,
            service_notice=NOTICE,
            retrieval_confidence="not_applicable",
            provider_error=p_err,
        )

    context_query = question
    if is_followup and prior_user:
        context_query = f"{prior_user} {question}"

    matches = retrieve(context_query, documents)
    interpreted_question = context_query

    # Query refinement with Gemini only when Gemini mode is active and local evidence is weak
    if (
        (not matches or matches[0][1] < MIN_RETRIEVAL_SCORE)
        and mode_preference == "gemini"
        and settings.llm_provider.casefold() == "gemini"
        and settings.gemini_api_key
    ):
        normalized, needs_gemini_clarification, clarifying_question, _refinement_mode = refine_bis_question(
            context_query, history, matches, mode=mode_preference
        )
        interpreted_question = normalized or context_query
        if needs_gemini_clarification:
            answer = clarifying_question or "Which product, material, or intended use do you mean?"
            _record_turn(history, question, answer)
            return ChatResponse(
                answer=answer,
                answer_mode="clarification",
                active_mode="gemini",
                citations=[],
                suggested_followups=[],
                session_id=sid,
                service_notice=NOTICE,
                retrieval_confidence="none",
                interpreted_question=interpreted_question,
            )
        if interpreted_question.casefold() != context_query.casefold():
            refined_matches = retrieve(interpreted_question, documents)
            if refined_matches:
                matches = refined_matches

    # If evidence is still weak
    if not matches or matches[0][1] < MIN_RETRIEVAL_SCORE:
        candidate_matches = [
            item for item in retrieve(context_query, candidate_documents, limit=3)
            if item[1] >= MIN_CANDIDATE_SCORE
        ]
        if candidate_matches:
            lines = [
                "Possible matches from imported standards catalogue records (claims are unverified):",
            ]
            for doc, _score in candidate_matches:
                lines.append(
                    f"• {doc.get('standard_number', 'IS number unavailable')}:{doc.get('year', 'year unavailable')} - "
                    f"{doc['title']} ({doc.get('trust_status', 'unverified')})"
                )
            lines.append("Confirm current edition, scope, amendments, and any QCO directly with BIS before acting.")
            answer = "\n".join(lines)
            citations = [
                Citation(
                    id=doc["id"],
                    title=doc["source_type"],
                    url=doc["url"],
                    source_type=doc.get("trust_status", "imported catalogue"),
                    standard_number=doc.get("standard_number"),
                    year=doc.get("year"),
                    has_conflict=doc.get("has_conflict", False),
                    warning=doc.get("warning"),
                )
                for doc, _ in candidate_matches
            ]
            _record_turn(history, question, answer)
            return ChatResponse(
                answer=answer,
                answer_mode="catalogue_candidates",
                active_mode=mode_preference,
                citations=citations,
                suggested_followups=["How do I verify this standard with BIS?"],
                session_id=sid,
                service_notice=NOTICE,
                retrieval_confidence="unverified",
                interpreted_question=interpreted_question,
                warnings=["Imported catalogue records are not official compliance determinations."],
            )

        answer = clarification_answer(question, history, weak_match=True)
        _record_turn(history, question, answer)
        return ChatResponse(
            answer=answer,
            answer_mode="clarification",
            active_mode=mode_preference,
            citations=[],
            suggested_followups=[],
            session_id=sid,
            service_notice=NOTICE,
            retrieval_confidence="none",
            interpreted_question=interpreted_question,
        )

    # Generate answer in chosen mode
    ans_res = answer_question(
        question, history, matches, mode=mode_preference
    )
    answer, answer_mode, llm_question, used_ids = ans_res
    warnings = list(getattr(ans_res, "warnings", []))
    provider_error = getattr(ans_res, "provider_error", None)
    interpreted_question = llm_question or interpreted_question

    if answer_mode == "clarification":
        used_ids = []

    used = set(used_ids)
    citations = [
        Citation(
            id=doc["id"],
            title=doc["source_type"],
            url=doc["url"],
            source_type=doc.get("trust_status", doc["topic"]),
            standard_number=doc.get("standard_number"),
            year=doc.get("year"),
            verification_status=doc.get("verification_status"),
            has_conflict=doc.get("has_conflict", False),
            warning=doc.get("warning"),
        )
        for doc, _score in matches
        if doc["id"] in used
    ][:4]

    # Collect any document warnings from cited records
    for citation in citations:
        if citation.warning and citation.warning not in warnings:
            warnings.append(citation.warning)

    _record_turn(history, question, answer)
    confidence = "high" if matches[0][1] >= 5 else "limited"
    active_mode = "gemini" if answer_mode == "gemini" else "local"

    return ChatResponse(
        answer=answer,
        answer_mode=answer_mode,
        active_mode=active_mode,
        citations=citations,
        suggested_followups=[
            "Which standard applies to my product?",
            "When can certification be compulsory?",
            "How do I verify a QCO?",
        ],
        session_id=sid,
        service_notice=NOTICE,
        retrieval_confidence=confidence,
        interpreted_question=(
            interpreted_question
            if interpreted_question.casefold() != question.casefold()
            else None
        ),
        warnings=warnings,
        provider_error=provider_error,
    )
