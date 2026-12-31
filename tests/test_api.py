import pytest
from fastapi import HTTPException
from app.main import health, topics, chat, search_standards, needs_clarification
from app.schemas import ChatRequest


def test_health_and_topics():
    h = health()
    assert h["status"] == "ok"
    assert "available_modes" in h
    assert "gemini" in h["available_modes"] and "local" in h["available_modes"]
    assert "imports/evaluation_benchmarks.json" not in h["corpus_sources"]
    assert len(topics()) >= 5


def test_chat_has_source_and_service_notice():
    body = chat(ChatRequest(message="Is BIS certification always mandatory?")).model_dump()
    assert body["citations"]
    assert "not an official" in body["service_notice"].lower()
    assert "voluntary" in body["answer"].lower()


def test_out_of_scope_abstains():
    body = chat(ChatRequest(message="What is the weather on Mars today?")).model_dump()
    assert body["answer_mode"] == "general_unavailable"
    assert body["citations"] == []


def test_vague_request_asks_for_clarification():
    body = chat(ChatRequest(message="I want it")).model_dump()
    assert body["citations"] == []
    assert "context" in body["answer"].lower()


def test_weak_retrieval_match_asks_for_clarification():
    body = chat(ChatRequest(message="consumer standard")).model_dump()
    assert body["citations"] == []
    assert "strong source match" in body["answer"]


def test_tell_me_more_is_treated_as_vague():
    body = chat(ChatRequest(message="Tell me more about it")).model_dump()
    assert body["citations"] == []
    assert "context" in body["answer"].lower()


def test_specific_terms_and_is_numbers_not_blocked_as_vague():
    assert not needs_clarification("IS 4151")
    assert not needs_clarification("IS 14543:2016")
    assert not needs_clarification("helmets")
    assert not needs_clarification("pressure cookers")
    assert not needs_clarification("hallmarking")
    assert not needs_clarification("qco")


def test_contextual_follow_up():
    first = chat(ChatRequest(message="Tell me about BIS hallmarking")).model_dump()
    second = chat(ChatRequest(message="How can a consumer check it?", session_id=first["session_id"])).model_dump()
    assert second["session_id"] == first["session_id"]
    assert second["citations"]


def test_rejects_too_short_question():
    with pytest.raises(Exception):
        ChatRequest(message="x")


def test_short_bis_question_is_routed_to_grounded_sources():
    from app.services.query_routing import is_bis_question
    assert is_bis_question("what BIS?")


def test_basic_arithmetic_works_without_model():
    result = chat(ChatRequest(message="What's 2 + 2?")).model_dump()
    assert result["answer"] == "What's 2 + 2? = 4"
    assert result["answer_mode"] == "calculator"


def test_calculator_rejects_code_and_bounds_exponents():
    from app.services.query_routing import calculate_expression
    assert calculate_expression("__import__('os').system('whoami')") is None
    assert calculate_expression("2 ** 99") is None


def test_high_stakes_general_request_is_refused():
    result = chat(ChatRequest(message="Should I invest in crypto? ")).model_dump()
    assert result["answer_mode"] == "safety_refusal"
    assert result["citations"] == []


def test_catalogue_search_marks_every_result_unverified():
    result = search_standards("packaged drinking water")
    assert result["verification_status"] == "imported_unverified_or_review_required"
    assert result["results"]
    assert all("imported" in item["status"] or "review" in item["status"] for item in result["results"])


def test_catalogue_matches_are_not_presented_as_verified_compliance():
    result = chat(ChatRequest(message="Which IS standard applies to packaged drinking water? ")).model_dump()
    assert result["answer_mode"] in {
        "catalogue_candidates", "clarification", "gemini", "extractive",
        "extractive_no_key", "extractive_gemini_error", "local_notes", "local_notes_fallback"
    }
    if result["answer_mode"] == "catalogue_candidates":
        assert "unverified" in result["answer"].lower()


def test_local_notes_mode_makes_no_gemini_calls(monkeypatch):
    """Local notes mode must produce grounded answers without calling Gemini."""
    from app.services import answering

    def bomb_client(*_args, **_kwargs):
        raise AssertionError("Gemini Client must NOT be called in local notes mode!")

    monkeypatch.setattr(answering, "_client", bomb_client)
    res = chat(ChatRequest(message="What is Scheme I?", mode="local")).model_dump()

    assert res["answer_mode"] == "local_notes"
    assert res["active_mode"] == "local"
    assert res["citations"]
    assert "scheme" in res["answer"].lower()


def test_local_notes_mode_general_question_abstains():
    res = chat(ChatRequest(message="What is the distance to Mars?", mode="local")).model_dump()
    assert res["answer_mode"] == "general_unavailable"
    assert "Local notes mode" in res["answer"]
    assert res["citations"] == []


def test_conflict_warnings_present_for_discrepant_sources():
    res = chat(ChatRequest(message="IS 14543 packaged drinking water", mode="local")).model_dump()
    assert res["citations"]
    # Check that either warnings list or citation indicates discrepancy
    has_conflict_flag = any(c.get("has_conflict") for c in res["citations"]) or any("discrepancy" in w.lower() or "conflict" in w.lower() for w in res.get("warnings", []))
    assert has_conflict_flag, "IS 14543 must flag cross-file edition discrepancy"


def test_gemini_failure_falls_back_to_source_summary(monkeypatch):
    from types import SimpleNamespace
    from app.services import answering

    class BrokenClient:
        def __init__(self, **_kwargs):
            self.models = self

        def generate_content(self, **_kwargs):
            raise RuntimeError("simulated provider outage")

    monkeypatch.setattr(answering, "get_settings", lambda: SimpleNamespace(
        llm_provider="gemini", gemini_api_key="test-only", gemini_request_timeout_ms=10,
        gemini_model="test-model",
    ))
    monkeypatch.setattr(answering.genai, "Client", BrokenClient)
    doc = {"id": "demo", "title": "A source", "summary": "Supported summary.", "url": "https://example.org"}
    answer, mode, normalized, source_ids = answering.answer_question("question", [], [(doc, 2.0)])
    assert mode == "extractive_gemini_error"
    assert "Supported summary" in answer
    assert normalized == "question"
    assert source_ids == ["demo"]


def test_gemini_quota_error_handled_separately(monkeypatch):
    from types import SimpleNamespace
    from app.services import answering

    class QuotaError(Exception):
        code = 429
        status = "RESOURCE_EXHAUSTED"

    class QuotaClient:
        def __init__(self, **_kwargs):
            self.models = self

        def generate_content(self, **_kwargs):
            raise QuotaError("Quota exceeded")

    monkeypatch.setattr(answering, "get_settings", lambda: SimpleNamespace(
        llm_provider="gemini", gemini_api_key="test-only", gemini_request_timeout_ms=10,
        gemini_model="test-model",
    ))
    monkeypatch.setattr(answering, "_client", QuotaClient)

    doc = {"id": "demo", "title": "A source", "summary": "Supported summary.", "url": "https://example.org"}
    res = answering.answer_question("question", [], [(doc, 2.0)])
    assert res.mode == "extractive_gemini_error"
    assert res.provider_error == "quota_exceeded"
    assert any("quota" in w.lower() for w in res.warnings)


def test_gemini_invalid_key_error_handled_separately(monkeypatch):
    from types import SimpleNamespace
    from app.services import answering

    class AuthError(Exception):
        code = 403
        status = "PERMISSION_DENIED"

    class AuthClient:
        def __init__(self, **_kwargs):
            self.models = self

        def generate_content(self, **_kwargs):
            raise AuthError("API_KEY_INVALID")

    monkeypatch.setattr(answering, "get_settings", lambda: SimpleNamespace(
        llm_provider="gemini", gemini_api_key="test-only", gemini_request_timeout_ms=10,
        gemini_model="test-model",
    ))
    monkeypatch.setattr(answering, "_client", AuthClient)

    doc = {"id": "demo", "title": "A source", "summary": "Supported summary.", "url": "https://example.org"}
    res = answering.answer_question("question", [], [(doc, 2.0)])
    assert res.mode == "extractive_gemini_error"
    assert res.provider_error == "invalid_or_blocked_key"
    assert any("api key" in w.lower() for w in res.warnings)


def test_gemini_timeout_error_handled_separately(monkeypatch):
    from types import SimpleNamespace
    from app.services import answering

    class TimeoutClient:
        def __init__(self, **_kwargs):
            self.models = self

        def generate_content(self, **_kwargs):
            raise TimeoutError("Deadline exceeded")

    monkeypatch.setattr(answering, "get_settings", lambda: SimpleNamespace(
        llm_provider="gemini", gemini_api_key="test-only", gemini_request_timeout_ms=10,
        gemini_model="test-model",
    ))
    monkeypatch.setattr(answering, "_client", TimeoutClient)

    doc = {"id": "demo", "title": "A source", "summary": "Supported summary.", "url": "https://example.org"}
    res = answering.answer_question("question", [], [(doc, 2.0)])
    assert res.mode == "extractive_gemini_error"
    assert res.provider_error == "timeout"
    assert any("timed out" in w.lower() for w in res.warnings)


def test_gemini_malformed_output_falls_back_safely(monkeypatch):
    from types import SimpleNamespace
    from app.services import answering

    class MalformedClient:
        def __init__(self, **_kwargs):
            self.models = self

        def generate_content(self, **_kwargs):
            return SimpleNamespace(parsed=None, text="not valid json {{{")

    monkeypatch.setattr(answering, "get_settings", lambda: SimpleNamespace(
        llm_provider="gemini", gemini_api_key="test-only", gemini_request_timeout_ms=10,
        gemini_model="test-model",
    ))
    monkeypatch.setattr(answering, "_client", MalformedClient)

    doc = {"id": "demo", "title": "A source", "summary": "Supported summary.", "url": "https://example.org"}
    res = answering.answer_question("question", [], [(doc, 2.0)])
    assert res.mode == "extractive_gemini_error"
    assert res.provider_error == "malformed_output"


def test_general_gemini_path_can_be_mocked_without_network(monkeypatch):
    from types import SimpleNamespace
    from app.services import answering

    class MockClient:
        def __init__(self, **_kwargs):
            self.models = self

        def generate_content(self, **_kwargs):
            return SimpleNamespace(text="A concise mocked answer.")

    monkeypatch.setattr(answering, "get_settings", lambda: SimpleNamespace(
        llm_provider="gemini", gemini_api_key="test-only", gemini_request_timeout_ms=10,
        gemini_model="test-model",
    ))
    monkeypatch.setattr(answering.genai, "Client", MockClient)
    answer, mode = answering.answer_general_question("Tell me something harmless", [])
    assert answer == "A concise mocked answer."
    assert mode == "general_gemini"


def test_knowledge_corpus_includes_all_supplied_json_sources():
    from app.services.retrieval import load_documents
    docs = load_documents()
    sources = {doc["source_file"] for doc in docs}
    assert "knowledge.json" in sources
    assert "imports/real_bis_standards.json" in sources
    assert "imports/navigator-verified-standards.json" in sources
    assert "imports/bis_scheme_decision_tree.json" in sources
    assert len(docs) > 150


def test_imported_records_are_explicitly_provenance_labeled():
    from app.services.retrieval import load_documents
    imported = [doc for doc in load_documents() if doc.get("source_kind", "").startswith("imported_")]
    assert imported
    assert all(doc.get("source_file") and doc.get("trust_status") for doc in imported)


def test_refinement_can_return_specific_rephrasing_or_clarification(monkeypatch):
    from types import SimpleNamespace
    from app.services import answering

    class MockClient:
        def __init__(self, **_kwargs):
            self.models = self

        def generate_content(self, **_kwargs):
            result = answering.QuestionRefinement(
                normalized_question="Applicable standard for a packaged drinking water product",
                needs_clarification=False,
                clarifying_question="",
            )
            return SimpleNamespace(parsed=result, text=result.model_dump_json())

    monkeypatch.setattr(answering, "get_settings", lambda: SimpleNamespace(
        llm_provider="gemini", gemini_api_key="test-only", gemini_request_timeout_ms=10,
        gemini_model="test-model",
    ))
    monkeypatch.setattr(answering, "_client", MockClient)
    rewritten, clarify, question, mode = answering.refine_bis_question("What about water?", [], [])
    assert "packaged drinking water" in rewritten
    assert not clarify and not question
    assert mode == "gemini_query_refined"


def test_grounded_gemini_answer_uses_only_valid_retrieved_source_ids(monkeypatch):
    from types import SimpleNamespace
    from app.services import answering

    class MockClient:
        def __init__(self, **_kwargs):
            self.models = self

        def generate_content(self, **kwargs):
            assert kwargs["config"].response_mime_type == "application/json"
            result = answering.GroundedAnswer(
                outcome="answer", normalized_question="What does BIS do?",
                answer="BIS develops and publishes Indian Standards.",
                clarifying_question="", used_source_ids=["bis-role", "not-retrieved"],
            )
            return SimpleNamespace(parsed=result, text=result.model_dump_json())

    monkeypatch.setattr(answering, "get_settings", lambda: SimpleNamespace(
        llm_provider="gemini", gemini_api_key="test-only", gemini_request_timeout_ms=10,
        gemini_model="test-model",
    ))
    monkeypatch.setattr(answering, "_client", MockClient)
    doc = {"id": "bis-role", "title": "BIS", "topic": "role", "summary": "BIS develops Indian Standards.",
           "url": "https://example.org", "source_type": "Curated source", "source_kind": "knowledge",
           "trust_status": "curated_summary"}
    answer, mode, interpreted, used = answering.answer_question("What does BIS do?", [], [(doc, 3.0)])
    assert mode == "gemini"
    assert answer.startswith("BIS develops")
    assert interpreted == "What does BIS do?"
    assert used == ["bis-role"]


def test_gemini_mode_explicit_success(monkeypatch):
    """When mode='gemini' is requested and provider succeeds, return structured Gemini answer."""
    from types import SimpleNamespace
    from app.services import answering
    from app.config import get_settings

    class MockClient:
        def __init__(self, **_kwargs):
            self.models = self

        def generate_content(self, **kwargs):
            result = answering.GroundedAnswer(
                outcome="answer",
                normalized_question="Is certification mandatory?",
                answer="Under Scheme I, compliance is generally voluntary unless covered by a Quality Control Order (QCO).",
                clarifying_question="",
                used_source_ids=["voluntary-mandatory"],
            )
            return SimpleNamespace(parsed=result, text=result.model_dump_json())

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    get_settings.cache_clear()
    monkeypatch.setattr(answering, "_client", MockClient)

    res = chat(ChatRequest(message="Is certification mandatory under QCO?", mode="gemini")).model_dump()
    assert res["answer_mode"] == "gemini"
    assert res["active_mode"] == "gemini"
    assert res["citations"]
    assert any("voluntary-mandatory" in c["id"] for c in res["citations"])


def test_gemini_mode_requested_but_no_key_safely_falls_back():
    """When mode='gemini' is requested without an API key, do NOT claim Gemini answered."""
    res = chat(ChatRequest(message="What is Scheme I?", mode="gemini")).model_dump()
    assert res["answer_mode"] in ("local_notes_fallback", "extractive", "extractive_no_key")
    assert res["active_mode"] == "local"
    assert "local" in res["answer"].lower() or "scheme" in res["answer"].lower()
    assert any("not configured" in w.lower() for w in res["warnings"])


def test_product_question_missing_details_asks_clarification():
    """Vague product question without product name must ask clarification rather than guessing."""
    res = chat(ChatRequest(message="Which standard applies to my product?")).model_dump()
    assert res["answer_mode"] == "clarification"
    assert "product" in res["answer"].lower() or "context" in res["answer"].lower()


def test_contextual_follow_up_product_and_obligation():
    """Follow-up questions should resolve prior context."""
    first = chat(ChatRequest(message="IS 14543 packaged drinking water")).model_dump()
    assert first["session_id"]
    second = chat(ChatRequest(message="Is it mandatory?", session_id=first["session_id"])).model_dump()
    assert second["session_id"] == first["session_id"]
    assert second["citations"]
    assert any("14543" in str(c.get("standard_number", "")) or "voluntary-mandatory" in c["id"] for c in second["citations"])


def test_invalid_mode_rejected_by_schema():
    """Invalid mode values like 'turbo' or 'admin' must be rejected with 422."""
    with pytest.raises(Exception):
        ChatRequest(message="What is BIS?", mode="invalid_mode")


def test_data_ingestion_preserves_provenance_and_excludes_benchmarks():
    """Ensure data_ingestion pipeline identifies cross-file discrepancies and holds benchmarks."""
    from app.services.data_ingestion import ingest_supplied_data
    report = ingest_supplied_data()
    assert report["status"] == "staged_for_review"
    assert report["standards_received"] == 100
    assert report["navigator_records_received"] == 48
    assert report["standards_with_cross_file_conflicts"] > 0
    assert report["live_retrieval_enabled"] is False


