import json
import re
from pathlib import Path

from app.services.retrieval import load_documents, retrieve


def test_retrieval_finds_qco_item():
    docs = load_documents()
    results = retrieve("When is certification compulsory under a QCO?", docs)
    assert results and results[0][0]["id"] == "voluntary-mandatory"


def test_empty_query_has_no_matches():
    assert retrieve("   ", load_documents()) == []


def test_corpus_loading_all_sources_and_preserved_provenance():
    docs = load_documents()
    sources = {doc["source_file"] for doc in docs}

    # Verify each factual JSON source contributes to the live corpus
    assert "knowledge.json" in sources
    assert "imports/real_bis_standards.json" in sources
    assert "imports/navigator-verified-standards.json" in sources
    assert "imports/bis_scheme_decision_tree.json" in sources

    # Verify provenance fields are preserved on every document
    for doc in docs:
        assert doc.get("id"), "Each record must have a unique id"
        assert doc.get("title"), "Each record must have a title"
        assert doc.get("url"), "Each record must have a source url"
        assert doc.get("source_file"), "Each record must preserve source_file"
        assert doc.get("source_type"), "Each record must preserve source_type"
        assert doc.get("trust_status"), "Each record must preserve trust_status"
        assert doc.get("source_kind"), "Each record must preserve source_kind"
        assert "has_conflict" in doc, "Each record must preserve has_conflict"
        assert isinstance(doc.get("conflict_details"), list), "conflict_details must be a list"

    # Verify that records with known discrepancies have has_conflict=True
    conflicted = [d for d in docs if d.get("has_conflict")]
    assert len(conflicted) > 0, "Discrepant imported records must be flagged"
    is14543_records = [d for d in docs if "14543" in str(d.get("standard_number", ""))]
    assert any(d.get("has_conflict") for d in is14543_records), "IS 14543 cross-file discrepancy must be flagged"


def test_evaluation_benchmark_strictly_excluded_from_corpus():
    docs = load_documents()
    sources = {doc["source_file"] for doc in docs}

    # Verify evaluation benchmarks are held out to avoid data leakage
    assert "imports/evaluation_benchmarks.json" not in sources
    assert "imported/evaluation_benchmarks.json" not in sources
    assert not any(doc.get("source_kind") == "evaluation_benchmark" for doc in docs)

    # Verify benchmark test case IDs (TC_01, etc.) do not leak into live doc IDs
    doc_ids = {doc["id"] for doc in docs}
    assert not any(re.match(r"^TC_\d+", did) for did in doc_ids)


def test_retrieval_representative_queries():
    docs = load_documents()

    # 1. Standard: packaged drinking water
    water_res = retrieve("IS 14543 packaged drinking water", docs, limit=5)
    assert water_res
    assert any("14543" in str(d.get("standard_number", "")) for d, _ in water_res)

    # 2. Standard: pressure cookers
    cooker_res = retrieve("IS 2347 domestic pressure cookers", docs, limit=5)
    assert cooker_res
    assert any("2347" in str(d.get("standard_number", "")) for d, _ in cooker_res)

    # 3. Standard: helmets
    helmet_res = retrieve("protective helmets for two wheeler IS 4151", docs, limit=5)
    assert helmet_res
    assert any("4151" in str(d.get("standard_number", "")) for d, _ in helmet_res)

    # 4. Scheme: Scheme I ISI mark
    scheme_res = retrieve("Scheme I product certification Standard Mark", docs, limit=5)
    assert scheme_res
    assert any("scheme-i" in d["id"].lower() or "scheme-1" in d["id"].lower() or "scheme" in d.get("title", "").lower() for d, _ in scheme_res)

    # 5. Hallmarking: HUID gold jewellery
    hallmark_res = retrieve("BIS hallmarking gold jewellery HUID check", docs, limit=5)
    assert hallmark_res
    assert any("hallmark" in d["id"].lower() or "consumer-check" in d["id"].lower() for d, _ in hallmark_res)

    # 6. Manufacturer application guidance
    mfg_res = retrieve("How does a manufacturer apply for a BIS license?", docs, limit=5)
    assert mfg_res
    assert any("licence" in d["id"].lower() or "apply" in d["title"].lower() for d, _ in mfg_res)


def test_supported_benchmark_standards_rank_in_top_six_without_using_labels_as_evidence():
    data_dir = Path(__file__).resolve().parents[1] / "app" / "data"
    benchmarks = json.loads((data_dir / "imports" / "evaluation_benchmarks.json").read_text(encoding="utf-8"))
    docs = load_documents()
    normalize = lambda text: re.sub(r"[^A-Z0-9]", "", re.sub(r":\d{4}$", "", text.upper()))
    checks = 0
    for row in benchmarks:
        if row.get("out_of_scope"):
            continue
        expected = normalize(row.get("expected_is", ""))
        # Some benchmark standards are absent from the supplied corpus. They
        # remain uncovered and must not be guessed or added from benchmark labels.
        if not expected or not any(normalize(doc.get("standard_number", "")) == expected for doc in docs):
            continue
        checks += 1
        results = retrieve(row["query"], docs, limit=6)
        assert any(normalize(doc.get("standard_number", "")) == expected for doc, _score in results), row["id"]
    assert checks == 27
