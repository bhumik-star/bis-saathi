"""Build and search a provenance-aware corpus from every factual BIS JSON source."""

from __future__ import annotations

import json
import re
from collections import Counter
from math import log
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
KNOWLEDGE_PATH = DATA_DIR / "knowledge.json"
IMPORT_DIR = DATA_DIR / "imports"
STAGED_DIR = DATA_DIR / "imported"
MIN_RETRIEVAL_SCORE = 1.25
MIN_CANDIDATE_SCORE = 1.25
BM25_K1 = 1.5
BM25_B = 0.75
FIELD_WEIGHTS = {"title": 2.5, "topic": 1.5, "keywords": 2.0, "summary": 1.0}

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for", "from",
    "how", "i", "in", "is", "it", "me", "of", "on", "or", "the", "this", "to",
    "was", "what", "when", "where", "which", "who", "why", "with", "today", "tell",
    "more", "about", "please", "can", "could", "would", "help", "want", "need", "explain",
    "understand", "know", "mean", "my", "we", "our", "you", "your", "should", "have",
    "has", "get", "find",
}
GENERIC_TERMS = {"consumer", "information", "product", "products", "standard", "standards"}


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return default


def _as_strings(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value if item is not None]
    if isinstance(value, dict):
        return [f"{key}: {item}" for key, item in value.items()]
    return [str(value)]


def _normalize_standard_key(value: str | None) -> str:
    """Normalize IS number for matching without edition year."""
    if not value:
        return ""
    cleaned = value.upper().replace("INDIAN STANDARD", "IS")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return re.sub(r"\s*:\s*\d{4}\s*$", "", cleaned)


def _base_doc(
    doc_id: str,
    title: str,
    topic: str,
    summary: str,
    keywords: list[str],
    url: str,
    source_type: str,
    source_file: str,
    trust_status: str,
    source_kind: str,
    standard_number: str | None = None,
    year: str | None = None,
    has_conflict: bool = False,
    conflict_details: list[str] | None = None,
    verification_status: str | None = None,
    warning: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "id": doc_id,
        "title": title,
        "topic": topic,
        "summary": summary,
        "keywords": keywords,
        "url": url or "https://www.bis.gov.in/",
        "source_type": source_type,
        "source_file": source_file,
        "trust_status": trust_status,
        "source_kind": source_kind,
        "standard_number": str(standard_number or ""),
        "year": str(year or ""),
        "has_conflict": has_conflict,
        "conflict_details": conflict_details or [],
        "verification_status": verification_status,
        "warning": warning,
        **extra,
    }


def load_knowledge_documents() -> list[dict[str, Any]]:
    """Load concise, manually curated assertions from knowledge.json."""
    rows = _read_json(KNOWLEDGE_PATH, [])
    docs: list[dict[str, Any]] = []
    for row in rows if isinstance(rows, list) else []:
        docs.append(
            _base_doc(
                doc_id=str(row.get("id", "knowledge")),
                title=str(row.get("title", "")),
                topic=str(row.get("topic", "")),
                summary=str(row.get("summary", "")),
                keywords=_as_strings(row.get("keywords")),
                url=str(row.get("url", "")),
                source_type=str(row.get("source_type", "Curated knowledge summary")),
                source_file="knowledge.json",
                trust_status="curated_summary",
                source_kind="knowledge",
                has_conflict=False,
                conflict_details=[],
                verification_status="curated",
                warning=None,
                answer_summary=str(row.get("summary", "")),
            )
        )
    return docs


def load_reference_documents() -> list[dict[str, Any]]:
    """Normalize standards, navigator, and scheme JSON into searchable evidence records.

    Preserves source filename, URL, standard identifier, edition/year, and review status.
    Imported statuses (even 'verified_accurate') are claims made by supplied files,
    not independent BIS verification. Evaluation benchmarks are strictly held out.
    """
    standard_rows = _read_json(IMPORT_DIR / "real_bis_standards.json", [])
    navigator_rows = _read_json(IMPORT_DIR / "navigator-verified-standards.json", [])
    decision_tree = _read_json(IMPORT_DIR / "bis_scheme_decision_tree.json", {})
    staged_rows = _read_json(STAGED_DIR / "candidate_standards.json", [])
    staged_by_id = {str(row.get("standard_id")): row for row in staged_rows if isinstance(row, dict)}

    docs: list[dict[str, Any]] = []
    for row in standard_rows if isinstance(standard_rows, list) else []:
        standard_id = str(row.get("standard_id", row.get("standard_number", "standard")))
        standard_no = str(row.get("standard_number", ""))
        staged = staged_by_id.get(standard_id, {})
        review = staged.get("_ingestion", {})
        issues = review.get("review_issues", [])
        status = str(review.get("review_status", "candidate_unverified"))
        has_conflict = bool(issues) or status == "needs_review"
        status_label = "conflicting / needs review" if has_conflict else "unverified imported record"
        title = str(row.get("full_title") or row.get("short_title") or standard_no)
        issue_text = "; ".join(issues)

        warning = (
            f"Cross-file discrepancy detected ({issue_text}). Confirm official current edition and QCO with BIS."
            if has_conflict
            else "Imported catalogue record; not independently confirmed by BIS. Check current requirements."
        )

        fields = [
            f"Standard: {standard_no} {row.get('part') or ''} {row.get('section') or ''} edition year {row.get('year') or ''}.",
            f"Product category: {row.get('product_category', '')}. Industry: {row.get('industry', '')}.",
            f"Scope supplied in imported record: {row.get('scope', '')}",
            f"Scheme listed by imported record: {row.get('scheme', '')}. Certification route listed: {row.get('certification_route', '')}.",
            f"QCO field in imported record: {row.get('mandatory_qco')}. Status field: {row.get('status', '')}.",
            f"Testing topics listed: {', '.join(_as_strings(row.get('key_testing_parameters')))}.",
            f"Materials and keywords: {', '.join(_as_strings(row.get('materials')) + _as_strings(row.get('keywords')))}.",
            f"Edition history supplied: supersedes {row.get('supersedes')}; superseded by {row.get('superseded_by')}; amendments {', '.join(_as_strings(row.get('amendments')))}.",
            f"Review flag: {status_label}. Review issues: {issue_text or 'no cross-file discrepancy was detected by the importer; this is not independent verification.'}",
        ]
        keywords = [
            standard_no,
            str(row.get("short_title", "")),
            *_as_strings(row.get("keywords")),
            *_as_strings(row.get("materials")),
            *_as_strings(row.get("key_testing_parameters")),
            *_as_strings(row.get("product_category")),
            *_as_strings(row.get("industry")),
        ]
        docs.append(
            _base_doc(
                doc_id=standard_id,
                title=title,
                topic=str(row.get("product_category", "Indian Standard")),
                summary=" ".join(fields),
                keywords=keywords,
                url=str(row.get("document_url") or row.get("source_url") or ""),
                source_type="Imported standards catalogue",
                source_file="imports/real_bis_standards.json",
                trust_status=status_label,
                source_kind="imported_standard",
                standard_number=standard_no,
                year=str(row.get("year", "")),
                has_conflict=has_conflict,
                conflict_details=issues,
                verification_status=status,
                warning=warning,
                source_date=str(row.get("source_date", "")),
                answer_summary=(
                    f"The imported record for {standard_no} - {title} lists this scope: {row.get('scope', '')} "
                    f"It lists route {row.get('certification_route', '')} and QCO field {row.get('mandatory_qco')}. "
                    f"Review status: {status_label}. Confirm current details with BIS."
                ),
            )
        )

    for index, row in enumerate(navigator_rows if isinstance(navigator_rows, list) else []):
        status = str(row.get("verification_status", "unspecified"))
        standard_no = str(row.get("is_number", ""))
        note = str(row.get("verification_note", ""))
        has_conflict = status in {"corrected", "needs_review"} or bool(note)
        conflict_details = [note] if note else []
        summary = " ".join([
            f"Standard number listed by the imported navigator: {standard_no}.",
            f"Scope summary: {row.get('scope_summary', '')}",
            f"Scheme field: {row.get('scheme', '')}; QCO field: {row.get('mandatory_qco')}.",
            f"Route field: {row.get('certification_route', '')}.",
            f"Testing topics: {', '.join(_as_strings(row.get('key_testing_parameters')))}.",
            f"Navigator status supplied by the file: {status}. Note: {note}",
            "This is imported navigator data and has not been independently validated by this application.",
        ])
        warning = (
            f"Imported navigator record ({status}): {note}. Confirm current status with BIS."
            if note
            else f"Imported navigator record (supplied status: {status}; not independently validated by BIS)."
        )
        docs.append(
            _base_doc(
                doc_id=f"navigator-{index + 1}",
                title=str(row.get("title", standard_no)),
                topic=str(row.get("category", "Indian Standards")),
                summary=summary,
                keywords=[
                    standard_no,
                    *_as_strings(row.get("title")),
                    *_as_strings(row.get("category")),
                    *_as_strings(row.get("key_testing_parameters")),
                ],
                url=str(row.get("source_url", "")),
                source_type=f"Imported navigator reference ({status})",
                source_file="imports/navigator-verified-standards.json",
                trust_status=f"imported status: {status}; not independently validated",
                source_kind="imported_navigator",
                standard_number=standard_no,
                year=None,
                has_conflict=has_conflict,
                conflict_details=conflict_details,
                verification_status=status,
                warning=warning,
                answer_summary=(
                    f"The imported navigator record lists {standard_no} - {row.get('title', '')}. "
                    f"It describes the scope as: {row.get('scope_summary', '')} "
                    f"Its supplied status is {status}; this has not been independently validated here."
                ),
            )
        )

    if isinstance(decision_tree, dict):
        nodes = decision_tree.get("nodes", {})
        for node_id, node in (nodes.items() if isinstance(nodes, dict) else []):
            options = node.get("options", [])
            labels = [f"{item.get('label', '')} -> {item.get('next', '')}" for item in options]
            docs.append(
                _base_doc(
                    doc_id=f"scheme-node-{node_id}",
                    title=str(node.get("question", node_id)),
                    topic="Scheme decision guide",
                    summary="Imported decision-tree prompt: " + str(node.get("question", "")) + ". Options: " + "; ".join(labels),
                    keywords=[str(node_id), *labels, "scheme", "decision", "route"],
                    url="https://www.bis.gov.in/product-certification/",
                    source_type="Imported scheme decision tree",
                    source_file="imports/bis_scheme_decision_tree.json",
                    trust_status="unverified imported guide; confirm current BIS scheme and QCO",
                    source_kind="imported_scheme",
                    has_conflict=False,
                    conflict_details=[],
                    verification_status="unverified_guide",
                    warning="Imported decision-tree guide. Requirements, routes, and QCOs must be verified with BIS.",
                )
            )
        results = decision_tree.get("results", {})
        for result_id, result in (results.items() if isinstance(results, dict) else []):
            summary = " ".join(f"{key}: {value}" for key, value in result.items() if value is not None)
            answer_summary = (
                f"The imported scheme guide lists {result.get('scheme_name', result_id)}. "
                f"It describes the route as {result.get('route_type', 'unspecified')}: {result.get('description', '')} "
                "These details come from the supplied guide and need confirmation against current BIS rules."
            )
            docs.append(
                _base_doc(
                    doc_id=f"scheme-result-{result_id}",
                    title=str(result.get("scheme_name", result_id)),
                    topic="Scheme decision guide",
                    summary=summary,
                    keywords=[
                        str(result_id),
                        str(result.get("scheme_name", "")),
                        str(result.get("route_type", "")),
                        "scheme",
                        "certification route",
                    ],
                    url=str(result.get("portal_url", "https://www.bis.gov.in/")),
                    source_type="Imported scheme decision tree",
                    source_file="imports/bis_scheme_decision_tree.json",
                    trust_status="unverified imported guide; confirm current BIS scheme, fees, and timelines",
                    source_kind="imported_scheme",
                    has_conflict=False,
                    conflict_details=[],
                    verification_status="unverified_guide",
                    warning="Imported scheme details; fee, timeline, and legal route claims have not been independently confirmed.",
                    answer_summary=answer_summary,
                )
            )

    return docs


def load_documents() -> list[dict[str, Any]]:
    """Return the complete runtime corpus from all factual JSON sources.

    Evaluation benchmarks are strictly held out to avoid answer leakage.
    """
    return load_knowledge_documents() + load_reference_documents()


def load_candidate_documents() -> list[dict[str, Any]]:
    """Return imported standard records for catalogue search."""
    return [doc for doc in load_reference_documents() if doc.get("source_kind") == "imported_standard"]


def tokenize(text: str) -> list[str]:
    """Keep letters and digits so standard identifiers remain searchable."""
    return re.findall(r"[a-z0-9]+", text.casefold())


def _weighted_document(doc: dict[str, Any]) -> tuple[Counter, float]:
    counts: Counter = Counter()
    weighted_length = 0.0
    for field, weight in FIELD_WEIGHTS.items():
        values = _as_strings(doc.get(field, ""))
        field_counts = Counter(tokenize(" ".join(values)))
        for token, count in field_counts.items():
            weighted_count = count * weight
            counts[token] += weighted_count
            weighted_length += weighted_count
    return counts, weighted_length


def retrieve(query: str, documents: list[dict[str, Any]], limit: int = 6) -> list[tuple[dict[str, Any], float]]:
    """Field-weighted BM25 plus exact phrase/standard signals over all sources."""
    query_terms = list(dict.fromkeys(term for term in tokenize(query) if term not in STOPWORDS))
    if not query_terms or not documents:
        return []
    if len(query_terms) <= 2 and set(query_terms) <= GENERIC_TERMS:
        return []

    indexed: list[tuple[dict[str, Any], Counter, float]] = []
    document_frequency: Counter = Counter()
    total_length = 0.0
    for doc in documents:
        counts, length = _weighted_document(doc)
        indexed.append((doc, counts, length))
        document_frequency.update(counts.keys())
        total_length += length

    corpus_size = len(indexed)
    average_length = max(total_length / corpus_size, 1.0)
    query_text = " ".join(query.casefold().split())
    query_ids = re.findall(r"\bis\s*\d{2,6}(?:\s*\([^)]*\))?(?:\s*:\s*\d{4})?", query, re.I)

    # Extract bare standard numbers (e.g. 14543 from "IS 14543" or "14543")
    query_digits = set(re.findall(r"\b\d{3,6}\b", query))

    ranked: list[tuple[dict[str, Any], float]] = []
    for doc, counts, doc_length in indexed:
        score = 0.0
        for term in query_terms:
            tf = counts.get(term, 0)
            if not tf:
                continue
            df = document_frequency[term]
            idf = log(1.0 + (corpus_size - df + 0.5) / (df + 0.5))
            norm = BM25_K1 * (1.0 - BM25_B + BM25_B * doc_length / average_length)
            score += idf * (tf * (BM25_K1 + 1.0)) / (tf + norm)

        searchable = " ".join([
            doc.get("title", ""),
            doc.get("topic", ""),
            doc.get("summary", ""),
            " ".join(_as_strings(doc.get("keywords"))),
        ]).casefold()

        if len(query_text) >= 5 and query_text in searchable:
            score += 1.0

        if len(query_terms) == 1:
            term = query_terms[0]
            if term in tokenize(doc.get("title", "")):
                score += 2.0
            if any(term in tokenize(word) for word in _as_strings(doc.get("keywords"))):
                score += 1.5

        # Boost exact IS number matches
        doc_standard_no = doc.get("standard_number") or ""
        doc_standard_clean = doc_standard_no.casefold().replace(" ", "")
        if any(identifier.casefold().replace(" ", "") in searchable.replace(" ", "") for identifier in query_ids):
            score += 3.5

        # Boost matching standard digits
        if query_digits:
            doc_digits = set(re.findall(r"\b\d{3,6}\b", doc_standard_no))
            if query_digits & doc_digits:
                score += 3.0

        # Regulatory obligation questions depend on the voluntary/QCO boundary
        title_terms = set(tokenize(doc.get("title", "")))
        if {"mandatory", "compulsory", "obligation"} & set(query_terms) or "qco" in query_terms:
            if title_terms & {"mandatory", "compulsory", "voluntary", "qco"}:
                score += 2.5
            if doc.get("id") == "voluntary-mandatory":
                score += 3.0
            if "qco" in query_terms and "qco" in searchable:
                score += 1.5

        # Hallmarking boosts
        if {"hallmark", "hallmarking", "huid"} & set(query_terms):
            if "hallmark" in doc.get("id", "") or "huid" in searchable:
                score += 2.0

        if score > 0:
            ranked.append((doc, score))

    return sorted(ranked, key=lambda pair: pair[1], reverse=True)[:max(1, min(limit, 20))]
