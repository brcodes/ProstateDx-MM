"""WS7 documentation guards: research-use notice, checklist completeness, no invented results."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[2] / "docs"

# The Docker images exclude docs/ (.dockerignore); these repository-content checks run in the
# CI lint-test job on the git checkout.
pytestmark = pytest.mark.skipif(not DOCS.is_dir(), reason="docs/ not present (Docker image)")

WS7_DOCS = [
    "INTENDED_USE.md",
    "PRIVACY_SECURITY.md",
    "REGULATORY_NOTES.md",
    "MODEL_CARD.md",
    "checklists/TRIPOD_AI.md",
    "checklists/CLAIM_2024.md",
]

# TRIPOD+AI (Collins et al., BMJ 2024;385:e078378): 27 items, 52 subitems.
TRIPOD_AI_ITEMS = [
    "1",
    "2",
    "3a",
    "3b",
    "3c",
    "4",
    "5a",
    "5b",
    "6a",
    "6b",
    "6c",
    "7",
    "8a",
    "8b",
    "8c",
    "9a",
    "9b",
    "9c",
    "10",
    "11",
    "12a",
    "12b",
    "12c",
    "12d",
    "12e",
    "12f",
    "12g",
    "13",
    "14",
    "15",
    "16",
    "17",
    "18a",
    "18b",
    "18c",
    "18d",
    "18e",
    "18f",
    "19",
    "20a",
    "20b",
    "20c",
    "21",
    "22",
    "23a",
    "23b",
    "24",
    "25",
    "26",
    "27a",
    "27b",
    "27c",
]
CLAIM_2024_ITEMS = [str(i) for i in range(1, 45)]
STATUSES = re.compile(r"\b(ready|PENDING|N/A)\b")


def _first_cells(path: Path) -> list[str]:
    rows = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.startswith("| ")]
    return [r.split("|")[1].strip() for r in rows[1:]]  # skip header row


@pytest.mark.parametrize("name", WS7_DOCS)
def test_research_use_notice(name: str) -> None:
    assert "Research use only" in (DOCS / name).read_text(encoding="utf-8")


def test_tripod_ai_items_complete_and_in_order() -> None:
    assert len(TRIPOD_AI_ITEMS) == 52
    assert _first_cells(DOCS / "checklists/TRIPOD_AI.md") == TRIPOD_AI_ITEMS


def test_claim_items_complete_and_in_order() -> None:
    assert _first_cells(DOCS / "checklists/CLAIM_2024.md") == CLAIM_2024_ITEMS


@pytest.mark.parametrize("name", ["checklists/TRIPOD_AI.md", "checklists/CLAIM_2024.md"])
def test_every_checklist_row_has_a_status(name: str) -> None:
    # Separator rows start with "|-", so [1:] skips only the header and keeps item 1.
    rows = [
        ln for ln in (DOCS / name).read_text(encoding="utf-8").splitlines() if ln.startswith("| ")
    ][1:]
    assert rows[0].split("|")[1].strip() == "1"
    for row in rows:
        assert STATUSES.search(row.split("|")[-2]), row


def _gate5_passed() -> bool:
    """GATE 5 counts as passed only when the STATUS.md gate log records it (an explicit signal)."""
    log = (
        (DOCS / "STATUS.md")
        .read_text(encoding="utf-8")
        .split("## Gate log", 1)[1]
        .split("\n## ", 1)[0]
    )
    return any(
        "GATE 5" in row and re.search(r"\bpassed\b", row, re.IGNORECASE)
        for row in log.splitlines()
        if row.startswith("| ")
    )


def _model_card_result_rows() -> list[list[str]]:
    """Data rows of the model card's §7 tables (header and separator rows dropped)."""
    text = (DOCS / "MODEL_CARD.md").read_text(encoding="utf-8")
    section = text.split("## 7. Quantitative analyses", 1)[1].split("## 8.", 1)[0]
    rows: list[list[str]] = []
    lines = section.splitlines()
    for i, line in enumerate(lines):
        is_header = i + 1 < len(lines) and lines[i + 1].startswith("|-")
        if line.startswith("| ") and not is_header:
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows


def test_model_card_results_are_placeholders_until_gate5() -> None:
    """Before GATE 5 every result cell is PENDING or a not-applicable dash (allowlist)."""
    if _gate5_passed():
        pytest.skip("GATE 5 passed; test_model_card_results_cite_a_source applies")
    rows = _model_card_result_rows()
    assert rows
    for row in rows:
        for cell in row[1:]:  # first column names the model or analysis
            assert cell == "—" or cell.startswith("PENDING"), f"non-placeholder result: {row}"


def test_model_card_results_cite_a_source() -> None:
    """Any filled result row must name its source (MLflow run ID or output path; rule 7)."""
    for row in _model_card_result_rows():
        filled = [c for c in row[1:-1] if c != "—" and not c.startswith("PENDING")]
        if filled:
            assert row[-1] not in {"", "—"} and not row[-1].startswith("PENDING"), row
