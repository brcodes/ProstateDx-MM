"""WS7 documentation guards: research-use notice, checklist completeness, no invented results."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[2] / "docs"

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
    rows = [ln for ln in path.read_text().splitlines() if ln.startswith("| ")]
    return [r.split("|")[1].strip() for r in rows[1:]]  # skip header row


@pytest.mark.parametrize("name", WS7_DOCS)
def test_research_use_notice(name: str) -> None:
    assert "Research use only" in (DOCS / name).read_text()


def test_tripod_ai_items_complete_and_in_order() -> None:
    assert len(TRIPOD_AI_ITEMS) == 52
    assert _first_cells(DOCS / "checklists/TRIPOD_AI.md") == TRIPOD_AI_ITEMS


def test_claim_items_complete_and_in_order() -> None:
    assert _first_cells(DOCS / "checklists/CLAIM_2024.md") == CLAIM_2024_ITEMS


@pytest.mark.parametrize("name", ["checklists/TRIPOD_AI.md", "checklists/CLAIM_2024.md"])
def test_every_checklist_row_has_a_status(name: str) -> None:
    rows = [ln for ln in (DOCS / name).read_text().splitlines() if ln.startswith("| ")][2:]
    for row in rows:
        assert STATUSES.search(row.split("|")[-2]), row


def test_model_card_results_are_placeholders() -> None:
    """Until WS5 writes docs/RESULTS.md, the model card's result cells must stay PENDING."""
    if (DOCS / "RESULTS.md").exists():
        pytest.skip("results exist; numbers are checked against RESULTS.md citations instead")
    text = (DOCS / "MODEL_CARD.md").read_text()
    section = text.split("## 7. Quantitative analyses", 1)[1].split("## 8.", 1)[0]
    result_cells = [
        cell
        for row in section.splitlines()
        if row.startswith("| ")
        for cell in row.split("|")[2:]  # first column names the model or analysis
    ]
    for cell in result_cells:
        assert not re.search(r"\d\.\d", cell), f"a numeric result appeared before WS5: {cell}"
