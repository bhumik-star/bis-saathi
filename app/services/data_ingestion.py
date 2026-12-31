"""Stage supplied BIS datasets for review without treating their claims as truth.

The inputs are third-party/user-provided data. In particular, a field named
"verified" is provenance metadata, not proof that BIS independently confirmed it.
Candidate data is deliberately written outside the live knowledge base.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
IMPORT_DIR = DATA_DIR / "imports"
OUTPUT_DIR = DATA_DIR / "imported"


def _load_json(name: str) -> Any:
    path = IMPORT_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing import file: {path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _standard_key(value: str | None) -> str:
    """Normalize an IS number while retaining its part/section designation."""
    if not value:
        return ""
    normalized = value.upper().replace("INDIAN STANDARD", "IS")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    # Edition year is compared separately so revisions do not collapse silently.
    normalized = re.sub(r"\s*:\s*\d{4}\s*$", "", normalized)
    return normalized


def _year(value: str | None) -> str | None:
    match = re.search(r":\s*(\d{4})\s*$", value or "")
    return match.group(1) if match else None


def ingest_supplied_data() -> dict[str, Any]:
    """Normalize inputs into a review queue and separate evaluation fixtures."""
    standards = _load_json("real_bis_standards.json")
    navigator = _load_json("navigator-verified-standards.json")
    decision_tree = _load_json("bis_scheme_decision_tree.json")
    benchmarks = _load_json("evaluation_benchmarks.json")
    if not all(isinstance(value, list) for value in (standards, navigator, benchmarks)):
        raise ValueError("Standards, navigator, and benchmark imports must be JSON arrays")
    if not isinstance(decision_tree, dict):
        raise ValueError("Decision tree import must be a JSON object")

    nav_by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in navigator:
        nav_by_key[_standard_key(row.get("is_number"))].append(row)

    candidates: list[dict[str, Any]] = []
    conflict_count = 0
    for row in standards:
        key = _standard_key(row.get("standard_number"))
        related = nav_by_key.get(key, [])
        issues: list[str] = []
        year = str(row.get("year")) if row.get("year") is not None else None
        for other in related:
            nav_year = _year(other.get("is_number"))
            if year and nav_year and year != nav_year:
                issues.append(f"edition_year_conflict:{year}!={nav_year}")
            if other.get("verification_status") in {"corrected", "needs_review"}:
                issues.append(f"navigator_status:{other['verification_status']}")
            if isinstance(other.get("mandatory_qco"), bool) and other["mandatory_qco"] != row.get("mandatory_qco"):
                issues.append("mandatory_qco_conflict")
        issues = sorted(set(issues))
        if issues:
            conflict_count += 1
        candidates.append({
            **row,
            "_ingestion": {
                "source_file": "real_bis_standards.json",
                "review_status": "needs_review" if issues else "candidate_unverified",
                "review_issues": issues,
                "navigator_records": len(related),
                "live_retrieval_enabled": False,
                "training_enabled": False,
            },
        })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "candidate_standards.json").write_text(
        json.dumps(candidates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (OUTPUT_DIR / "scheme_decision_tree.json").write_text(
        json.dumps(decision_tree, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (OUTPUT_DIR / "evaluation_benchmarks.json").write_text(
        json.dumps(benchmarks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    report = {
        "status": "staged_for_review",
        "standards_received": len(standards),
        "navigator_records_received": len(navigator),
        "decision_tree_nodes": len(decision_tree.get("nodes", {})),
        "evaluation_benchmarks_received": len(benchmarks),
        "standards_with_cross_file_conflicts": conflict_count,
        "review_status_counts": dict(Counter(row["_ingestion"]["review_status"] for row in candidates)),
        "live_retrieval_enabled": False,
        "training_enabled": False,
        "outputs": [
            "candidate_standards.json",
            "scheme_decision_tree.json",
            "evaluation_benchmarks.json",
        ],
    }
    (OUTPUT_DIR / "ingestion_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
