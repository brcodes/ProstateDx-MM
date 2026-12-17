"""data-facts helpers on synthetic data."""

from __future__ import annotations

import math

import pandas as pd

from prostatedx.data.facts import md_table, patient_disjoint, single_variable_auroc


def test_patient_disjoint_detects_overlap() -> None:
    folds = {0: ["1_10", "2_20"], 1: ["1_11", "3_30"]}
    assert patient_disjoint(folds) == {"0-1": 1}


def test_auroc_perfect_and_missing() -> None:
    x = pd.Series([1.0, 2.0, None, 4.0])
    y = pd.Series([0, 0, 1, 1])
    auc, n = single_variable_auroc(x, y)
    assert n == 3
    assert math.isclose(auc, 1.0)


def test_md_table() -> None:
    assert md_table([{"a": 1, "b": 0.5}]).splitlines()[2] == "| 1 | 0.500 |"
