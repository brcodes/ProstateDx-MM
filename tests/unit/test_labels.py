"""Label definitions: lesion binarization, source selection, case-label checks, flow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from prostatedx.data.labels import (
    FLOW_BEGIN,
    FLOW_END,
    LESION_DIR,
    LabelError,
    LesionSource,
    binarize_lesion_mask,
    check_label_consistency,
    label_flow,
    lesion_source_table,
    render_flow,
    replace_block,
    select_lesion_source,
    verification,
)
from prostatedx.data.marksheet import load_marksheet

HUMAN = LesionSource.HUMAN_RESAMPLED
POOCH = LesionSource.HUMAN_POOCH25
AI = LesionSource.AI_BOSMA22A


def test_human_isup_values_binarize_to_cspca() -> None:
    mask = np.array([[0, 2, 3], [4, 5, 0]], dtype=np.uint8)
    assert binarize_lesion_mask(mask, HUMAN).tolist() == [[0, 1, 1], [1, 1, 0]]


@pytest.mark.parametrize("src", [POOCH, AI])
def test_binary_sources_keep_ones(src: LesionSource) -> None:
    mask = np.array([0, 1, 1, 0], dtype=np.int16)
    assert binarize_lesion_mask(mask, src).tolist() == [0, 1, 1, 0]


def test_value_one_is_invalid_in_original_human_annotations() -> None:
    with pytest.raises(LabelError, match=r"\[1\]"):
        binarize_lesion_mask(np.array([0, 1, 2]), HUMAN)


@pytest.mark.parametrize("src", [POOCH, AI])
def test_isup_values_are_invalid_in_binary_sources(src: LesionSource) -> None:
    with pytest.raises(LabelError):
        binarize_lesion_mask(np.array([0, 3]), src)


def test_float_masks_with_integer_values_are_accepted() -> None:
    out = binarize_lesion_mask(np.array([0.0, 2.0, 5.0]), HUMAN)
    assert out.dtype == np.uint8
    assert out.tolist() == [0, 1, 1]


def test_non_integer_values_rejected() -> None:
    with pytest.raises(LabelError, match="non-integer"):
        binarize_lesion_mask(np.array([0.0, 0.5]), POOCH)


@given(
    arrays(np.uint8, st.tuples(*[st.integers(1, 6)] * 3), elements=st.sampled_from([0, 2, 3, 4, 5]))
)
def test_human_binarization_properties(mask: np.ndarray) -> None:
    out = binarize_lesion_mask(mask, HUMAN)
    assert out.shape == mask.shape
    assert set(np.unique(out)) <= {0, 1}
    assert np.array_equal(out == 1, mask >= 2)


def test_source_preference() -> None:
    assert select_lesion_source({HUMAN, POOCH, AI}) is HUMAN
    assert select_lesion_source({POOCH, AI}) is POOCH
    assert select_lesion_source({AI}) is None
    assert select_lesion_source({AI}, allow_ai=True) is AI
    assert select_lesion_source(set()) is None


def test_lesion_source_table(tmp_path: Path) -> None:
    for src, key in [(HUMAN, "1_1"), (POOCH, "2_2"), (AI, "2_2"), (AI, "3_3")]:
        d = tmp_path / LESION_DIR / src.value
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{key}.nii.gz").touch()
    t = lesion_source_table(tmp_path, ["1_1", "2_2", "3_3", "4_4"])
    assert t.loc["1_1", "source"] == HUMAN.value
    assert t.loc["2_2", "source"] == POOCH.value
    assert pd.isna(t.loc["3_3", "source"])
    assert bool(t.loc["3_3", AI.value])
    assert pd.isna(t.loc["4_4", "source"])


def test_verification(synthetic_marksheet: Path) -> None:
    v = verification(load_marksheet(synthetic_marksheet))
    assert v.tolist() == ["histology", "mri_only", "histology", "mri_only"]


def test_consistent_labels_pass(synthetic_marksheet: Path) -> None:
    check_label_consistency(load_marksheet(synthetic_marksheet))


def test_label_isup_mismatch_rejected(synthetic_marksheet: Path) -> None:
    ms = load_marksheet(synthetic_marksheet)
    ms.loc["900_9000", "case_ISUP"] = 1
    with pytest.raises(LabelError, match="disagrees"):
        check_label_consistency(ms)


def test_positive_without_histology_rejected(synthetic_marksheet: Path) -> None:
    ms = load_marksheet(synthetic_marksheet)
    ms.loc["900_9000", "histopath_type"] = np.nan
    with pytest.raises(LabelError, match="without a histology"):
        check_label_consistency(ms)


def _flow_fixture(synthetic_marksheet: Path) -> tuple[pd.DataFrame, dict[int, list[str]]]:
    ms = load_marksheet(synthetic_marksheet)
    folds = {0: ["900_9000"], 1: ["901_9001"], 2: ["902_9002"], 3: [], 4: ["903_9003"]}
    return ms, folds


def test_label_flow_counts(synthetic_marksheet: Path) -> None:
    ms, folds = _flow_fixture(synthetic_marksheet)
    flow = label_flow(ms, folds)
    assert flow["dev"] == {
        "studies": 3,
        "patients": 3,
        "positive": 2,
        "negative_histology": 0,
        "negative_mri_only": 1,
    }
    assert flow["not_in_folds"] == 0


def test_locked_fold_flow_is_counts_only(synthetic_marksheet: Path) -> None:
    ms, folds = _flow_fixture(synthetic_marksheet)
    locked = label_flow(ms, folds)["folds"][4]
    assert set(locked) == {"studies", "patients", "positive"}


def test_render_and_replace_block(synthetic_marksheet: Path) -> None:
    ms, folds = _flow_fixture(synthetic_marksheet)
    body = render_flow(label_flow(ms, folds), "ce4a4723d7c4")
    assert "mermaid" in body and "4 (LOCKED)" in body
    doc = f"intro\n{FLOW_BEGIN}\nSTALE-BODY\n{FLOW_END}\noutro\n"
    new = replace_block(doc, body)
    assert "STALE-BODY" not in new and new.startswith("intro") and new.endswith("outro\n")
    assert replace_block(new, body) == new  # idempotent


def test_replace_block_requires_markers() -> None:
    with pytest.raises(ValueError):
        replace_block("no markers", "x")
