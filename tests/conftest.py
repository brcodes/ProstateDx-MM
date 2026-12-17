"""Shared fixtures. Unit tests use synthetic data only."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from prostatedx.data.marksheet import EXPECTED_COLUMNS


@pytest.fixture
def synthetic_marksheet(tmp_path: Path) -> Path:
    """A 4-row marksheet with the real schema and fake values."""
    rows = [
        ["900", "9000", "2020-01-01", 60, 5.0, 0.10, 50, "MRBx", "4", "3+4", "2", 2, "YES", "RUMC"],
        ["901", "9001", "2020-01-02", 70, None, None, 40, None, "2", None, None, 0, "NO", "ZGT"],
        [
            "902",
            "9002",
            "2020-01-03",
            65,
            9.0,
            0.30,
            30,
            "SysBx",
            "5",
            "4+4",
            "4",
            4,
            "YES",
            "PCNN",
        ],
        ["903", "9003", "2020-01-04", 55, 4.0, 0.05, 80, None, "1", None, None, 0, "NO", "RUMC"],
    ]
    p = tmp_path / "marksheet.csv"
    pd.DataFrame(rows, columns=list(EXPECTED_COLUMNS)).to_csv(p, index=False)
    return p
