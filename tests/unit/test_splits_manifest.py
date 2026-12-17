"""Official fold manifest integrity (hard rule 6: patient-disjoint)."""

from __future__ import annotations

from prostatedx.data.facts import load_folds, patient_disjoint


def test_five_folds_1500_unique_studies() -> None:
    folds = load_folds()
    assert sorted(folds) == [0, 1, 2, 3, 4]
    keys = [k for v in folds.values() for k in v]
    assert len(keys) == len(set(keys)) == 1500


def test_folds_are_patient_disjoint() -> None:
    assert all(v == 0 for v in patient_disjoint(load_folds()).values())
