"""GATE 3 fold scoring: known answers, the pre-specified checks and the refusals."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from prostatedx.evaluate import fold
from prostatedx.evaluate.fold import CaseResult, FoldPredictions
from prostatedx.publish import check_aggregate
from prostatedx.train.data import SyntheticCaseDataset, SyntheticSpec
from prostatedx.train.module import ProstateDxModule

KEYS = [f"{10000 + i}_{1000000 + i}" for i in range(12)]


def _preds(shift_ml: float = 0.0) -> FoldPredictions:
    """Every positive has one perfectly found lesion; the head reads ``shift_ml`` too high."""
    p = FoldPredictions([], {}, {})
    for i, k in enumerate(KEYS):
        lesion = np.zeros((4, 32, 32), np.uint8)
        if i % 2:
            lesion[1:3, 8:16, 8:16] = 1
        p.lesions[k] = lesion
        p.det_maps[k] = lesion * np.float32(0.9)
        mask = 40.0 + 3 * i
        report = mask + (2.0 if i % 4 < 2 else -2.0)
        p.cases.append(
            CaseResult(k, i % 2, 2.0 * (i % 2) - 1, 0.9, mask + shift_ml, mask, report, i % 2)
        )
    return p


def test_perfect_fold_passes_every_check_and_is_publishable(tmp_path: Path) -> None:
    m = fold.score_fold(_preds(), seed=0, n_boot=20)
    assert m["detection"]["case_auroc"] == 1.0 and m["detection"]["lesion_ap"] == pytest.approx(1)
    assert m["n_pos"] == 6 and m["gland"]["volume_model_vs_mask"]["difference_ml"]["bias"] == 0
    m["gate3_checks"] = fold.gate3_checks(m)
    assert all(c["passed"] is True for c in m["gate3_checks"].values())
    (tmp_path / "metrics.json").write_text(json.dumps(m))
    check_aggregate(tmp_path / "metrics.json")  # no study keys or per-study values


def test_gate_auroc_counts_studies_without_a_lesion_target() -> None:
    p = _preds()
    worst = p.cases[1]  # a positive scored below every negative, with no usable target
    p.cases[1] = CaseResult(**{**worst.__dict__, "case_logit": -9.0, "has_lesion_target": 0})
    del p.det_maps[worst.study_key], p.lesions[worst.study_key]
    m = fold.score_fold(p, seed=0, n_boot=5)
    assert m["n_without_lesion_target"] == 1 and m["detection"]["case_auroc"] == 1.0
    assert fold.gate3_checks(m)["case_auroc"]["value"] == pytest.approx(5 / 6)


def test_volume_bias_fails_only_the_bias_check() -> None:
    c = fold.gate3_checks(fold.score_fold(_preds(shift_ml=6.0), seed=0, n_boot=5))
    assert c["volume_bias_ml"]["value"] == pytest.approx(6.0)
    assert c["volume_bias_ml"]["passed"] is False
    assert c["volume_loa_half_width_ml"]["passed"] is True  # a constant shift adds no spread


def test_missing_report_volumes_leave_the_check_open() -> None:
    p = _preds()
    p.cases = [CaseResult(**{**c.__dict__, "volume_report_ml": math.nan}) for c in p.cases]
    c = fold.gate3_checks(fold.score_fold(p, seed=0, n_boot=5))
    assert c["volume_bias_ml"]["passed"] is None and c["case_auroc"]["passed"] is True


def test_comparison_is_this_run_minus_the_other() -> None:
    p = _preds()
    other = {c.study_key: -c.case_logit for c in p.cases}  # perfectly wrong
    m = fold.score_fold(p, seed=0, n_boot=20, other_logits=other, other_name="img")
    assert m["comparison"]["a"] == "img"
    assert m["comparison"]["paired_bootstrap"]["delta"] == 1.0
    with pytest.raises(ValueError, match="same studies"):
        fold.score_fold(p, seed=0, n_boot=5, other_logits={KEYS[0]: 0.0})


def test_logits_must_match_the_runs_own_predictions() -> None:
    cases = _preds().cases
    oof = {c.study_key: c.case_logit + 0.01 for c in cases}
    assert fold.check_same_model(cases, oof) == pytest.approx(0.01)
    with pytest.raises(ValueError, match="differ from the run"):
        fold.check_same_model(cases, {**oof, KEYS[0]: 5.0})
    with pytest.raises(ValueError, match="studies differ"):
        fold.check_same_model(cases, {KEYS[0]: 0.0})


@pytest.mark.parametrize("val_fold", [None, 4])
def test_runs_without_a_development_fold_are_refused(val_fold: int | None) -> None:
    prov = {"config": {"data": {"source": "preprocessed", "val_fold": val_fold}}}
    with pytest.raises(ValueError, match="development fold"):
        fold._data_config(prov)


def test_evaluate_run_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checkpoint on disk -> metrics.json, with the real network on synthetic studies."""
    ds: Any = SyntheticCaseDataset(SyntheticSpec(n=4))
    ds.records = [SimpleNamespace(key=f"synthetic_{i}") for i in range(4)]
    module = ProstateDxModule(
        model={"filters": [4, 8, 8, 8, 8, 8]}, loss={}, optim={"max_epochs": 1}
    )
    import lightning as L  # noqa: N812

    trainer = L.Trainer(max_epochs=0, logger=False, enable_checkpointing=False, accelerator="cpu")
    trainer.strategy.connect(module)
    (tmp_path / "checkpoints").mkdir()
    trainer.save_checkpoint(tmp_path / "checkpoints" / "last.ckpt")
    data = {"source": "preprocessed", "val_fold": 0, "marksheet": "unused.csv"}
    prov = {"seed": 1, "experiment": "mm_fold0", "dataset_fingerprint": "f"}
    (tmp_path / "provenance.json").write_text(json.dumps({**prov, "config": {"data": data}}))
    with torch.no_grad():
        module.eval()
        rows = [
            (
                it["key"],
                float(module(it["image"][None], it["age"][None], it["psa"][None]).case_logit),
            )
            for it in (ds[i] for i in range(4))
        ]
    with (tmp_path / "oof.csv").open("w", newline="") as f:
        csv.writer(f).writerows([("study_key", "case_logit"), *rows])

    fake = SimpleNamespace(setup=lambda: None, fingerprint="f", val_ds=ds)
    monkeypatch.setattr(fold, "ProstateDataModule", lambda *a, **k: fake)
    monkeypatch.setattr(
        fold, "report_volumes", lambda *_: {f"synthetic_{i}": 30.0 + i for i in range(4)}
    )
    monkeypatch.setattr(fold, "detection_map_from_softmax", lambda p: (p > 2) * p)  # slow on noise
    monkeypatch.setattr(fold, "patient_of", lambda k: k)  # synthetic_<i> has no patient part
    monkeypatch.setattr(fold.provenance, "require_clean_tree", lambda _: None)
    m = json.loads(fold.evaluate_run(tmp_path, n_boot=5).read_text())
    assert m["n_studies"] == 4 and len(m["evaluation"]["checkpoint_sha256"]) == 64
    assert set(m["gate3_checks"]) == {
        "case_auroc",
        "lesion_ap",
        "volume_bias_ml",
        "volume_loa_half_width_ml",
    }
    with (tmp_path / "eval_cases.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 4

    fake.fingerprint = "changed"
    with pytest.raises(ValueError, match="data here differ"):
        fold.evaluate_run(tmp_path)
