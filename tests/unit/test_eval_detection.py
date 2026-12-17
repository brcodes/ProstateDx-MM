"""picai_eval wrappers: known answers on tiny synthetic detection maps."""

from __future__ import annotations

import numpy as np
import pytest

from prostatedx.evaluate.detection import (
    bootstrap_detection,
    detection_map_from_softmax,
    evaluate_detection,
    lesion_sensitivity_at_fp,
    permutation_test,
    summarize,
)

SHAPE = (6, 16, 16)


def _blob(z: int, y: int, x: int, value: float = 1.0) -> np.ndarray:
    a = np.zeros(SHAPE, dtype=np.float32)
    a[z : z + 2, y : y + 3, x : x + 3] = value
    return a


def _three_cases() -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
    """case a: lesion hit at 0.9; case b (benign): false positive at 0.95;
    case c: lesion hit at 0.5. Lesion list sorted by confidence: FP .95, TP .9, TP .5.
    PR points: (R .5, P .5), (R 1, P 2/3) -> AP = .5*.5 + .5*2/3 = 7/12."""
    labels = [
        _blob(1, 2, 2).astype(np.int32),
        np.zeros(SHAPE, np.int32),
        _blob(2, 8, 8).astype(np.int32),
    ]
    dets = [_blob(1, 2, 2, 0.9), _blob(3, 10, 10, 0.95), _blob(2, 8, 8, 0.5)]
    return dets, labels, ["a", "b", "c"]


def test_ap_known_answer() -> None:
    dets, labels, ids = _three_cases()
    m = evaluate_detection(dets, labels, ids)
    assert pytest.approx(7 / 12) == m.AP
    assert m.num_lesions == 2 and m.num_cases == 3


def test_case_auroc_and_ranking_score() -> None:
    dets, labels, ids = _three_cases()
    m = evaluate_detection(dets, labels, ids)
    # case scores (max of map): a .9 (pos), b .95 (neg), c .5 (pos) -> AUROC 0
    assert m.auroc == pytest.approx(0.0)
    # a case head that ranks both positives above the negative -> AUROC 1
    m2 = evaluate_detection(dets, labels, ids, case_scores={"a": 0.8, "b": 0.1, "c": 0.7})
    s = summarize(m2, case_score_source="case_head")
    assert s.case_auroc == pytest.approx(1.0)
    assert s.ranking_score == pytest.approx((1.0 + 7 / 12) / 2)
    assert s.case_score_source == "case_head"


def test_sensitivity_at_fp_matches_picai() -> None:
    dets, labels, ids = _three_cases()
    m = evaluate_detection(dets, labels, ids)
    flat = m.lesion_results_flat
    # 0 FP/case allowed: nothing above the FP at .95 -> 0; 1/3 FP/case allows the FP: both hits
    assert lesion_sensitivity_at_fp(flat, 3, 0.0) == 0.0
    assert lesion_sensitivity_at_fp(flat, 3, 1 / 3) == 1.0
    # picai_eval drops its lowest-threshold point when no lesion is missed (documented quirk)
    assert m.lesion_TPR_at_FPR(1 / 3) == pytest.approx(0.5)


def test_sensitivity_at_fp_equals_picai_when_a_lesion_is_missed() -> None:
    dets, labels, ids = _three_cases()
    labels.append(_blob(1, 2, 2).astype(np.int32))  # case d: lesion, no detection
    dets.append(np.zeros(SHAPE, np.float32))
    m = evaluate_detection(dets, labels, [*ids, "d"])
    flat = m.lesion_results_flat
    for f in (0.0, 0.2, 0.25, 1.0):
        assert lesion_sensitivity_at_fp(flat, 4, f) == pytest.approx(m.lesion_TPR_at_FPR(f))
    assert lesion_sensitivity_at_fp(flat, 4, 0.25) == pytest.approx(2 / 3)


def test_missed_lesion_is_false_negative() -> None:
    labels = [_blob(1, 2, 2).astype(np.int32)]
    dets = [_blob(3, 10, 10, 0.7)]  # no overlap with the lesion
    m = evaluate_detection(dets, labels, ["x"])
    assert lesion_sensitivity_at_fp(m.lesion_results_flat, 1, 10.0) == 0.0


def test_softmax_is_rejected_but_extracted_map_is_accepted() -> None:
    soft = np.zeros(SHAPE, dtype=np.float32)
    soft[1:4, 2:8, 2:8] = np.linspace(0.3, 0.9, 6)[None, None, :]
    label = (soft > 0).astype(np.int32)
    with pytest.raises(ValueError, match="softmax"):
        evaluate_detection([soft], [label], ["s"])
    det = detection_map_from_softmax(soft)
    vals = set(np.unique(det)) - {0.0}
    assert len(vals) == 1  # one component, one confidence
    assert evaluate_detection([det], [label], ["s"]).num_lesions == 1


def test_clustered_detection_bootstrap() -> None:
    dets, labels, ids = _three_cases()
    m = evaluate_detection(dets, labels, ids, case_scores={"a": 0.8, "b": 0.1, "c": 0.7})
    ci = bootstrap_detection(m, {"a": "p1", "b": "p2", "c": "p1"}, np.random.default_rng(0), 50)
    assert ci["lesion_ap"].estimate == pytest.approx(7 / 12)
    assert ci["case_auroc"].lo == ci["case_auroc"].hi == 1.0
    assert 0 < ci["lesion_ap"].n_used <= 50  # replicates without any lesion are skipped


def test_permutation_test_exact_known_answer() -> None:
    # 3 vs 3 runs, all alternative runs better: exact one-sided p = 1 / C(6, 3) = 0.05
    p = permutation_test([0.70, 0.71, 0.72], [0.80, 0.81, 0.82])
    assert p == pytest.approx(0.05)
    assert permutation_test([0.80, 0.81, 0.82], [0.70, 0.71, 0.72]) == pytest.approx(1.0)


def test_duplicate_subject_ids_rejected() -> None:
    dets, labels, _ = _three_cases()
    with pytest.raises(ValueError):
        evaluate_detection(dets, labels, ["a", "a", "b"])


def test_count_mismatch_rejected() -> None:
    """picai_eval zips its inputs; a missing prediction must not silently shrink the cohort."""
    dets, labels, ids = _three_cases()
    with pytest.raises(ValueError, match="count mismatch"):
        evaluate_detection(dets[:2], labels, ids)


def test_sensitivity_at_fp_with_ties_matches_brute_force() -> None:
    rng = np.random.default_rng(0)
    flat = [(int(rng.random() < 0.4), float(np.round(rng.random(), 1)), 0.0) for _ in range(300)]
    flat += [(1, 0.0, 0.0)] * 5  # missed lesions
    arr = np.array(flat)
    n_les = int(arr[:, 0].sum())
    for f in (0.0, 0.1, 0.5, 2.0):
        best = 0.0
        for th in np.unique(arr[arr[:, 1] > 0, 1]):
            above = arr[:, 1] >= th
            if ((above) & (arr[:, 0] == 0)).sum() / 100 <= f:
                best = max(best, ((above) & (arr[:, 0] == 1)).sum() / n_les)
        assert lesion_sensitivity_at_fp(flat, 100, f) == pytest.approx(best)
