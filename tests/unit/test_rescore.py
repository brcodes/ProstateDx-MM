"""Service-crop rescoring: the crop follows the network, networks are averaged, fixed rule."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
import torch

from prostatedx.clinical.case_score import NetworkNumbers, average_features
from prostatedx.data.labels import LESION_DIR, LesionSource
from prostatedx.data.marksheet import EXPECTED_COLUMNS
from prostatedx.data.splits import dev_folds
from prostatedx.evaluate import rescore as rs
from prostatedx.evaluate.ensemble import (
    NetworkEnsemble,
    full_grid,
    paste,
    score_raw_study,
    service_fov_issues,
    trim,
)
from prostatedx.io.synthetic import PhantomSpec, make_phantom, write_picai_layout
from prostatedx.preprocess import geometry as geo
from prostatedx.preprocess.config import PreprocessConfig
from prostatedx.preprocess.run import GLAND_SUBDIR
from prostatedx.publish import check_aggregate
from prostatedx.utils import provenance, test_lock

OFF_CENTRE = PhantomSpec(gland_center_mm=(12.0, -10.0, 3.0), t2w_size_xyz=(256, 256, 24))

#: 3.6 mm slices: the annotation's grid is not a multiple of the 3.0 mm crop grid.
THICK = PhantomSpec(t2w_size_xyz=(192, 192, 20), t2w_spacing_xyz=(0.6, 0.6, 3.6))


class Reader(torch.nn.Module):
    """A stand-in network that reads the phantom: bright DWI = gland, dark ADC there = lesion."""

    def __init__(self, lesion_logit: float = 3.0, clinical: bool = False) -> None:
        super().__init__()
        self.lesion_logit = lesion_logit
        self.calls = 0
        self.model_cfg = SimpleNamespace(
            clinical=clinical,
            spacing_zyx=(3.0, 0.5, 0.5),
            top_k_fraction=0.001,
            voxel_volume_ml=0.00075,
        )

    def forward(self, x: torch.Tensor, age: torch.Tensor, psa: torch.Tensor) -> Any:
        assert torch.isnan(age).all() and torch.isnan(psa).all()  # image-only
        self.calls += 1
        adc, hbv = x[:, 1], x[:, 2]
        lesion = torch.where((adc < -0.6) & (hbv > 2.0), self.lesion_logit, -6.0)
        gland = torch.where(hbv > 1.4, 8.0, -8.0)
        vol = torch.sigmoid(gland).flatten(1).sum(1) * self.model_cfg.voxel_volume_ml
        seg = torch.stack([lesion, gland], dim=1)
        return SimpleNamespace(
            seg_logits=seg, gland_volume_ml=vol, case_logit=lesion.flatten(1).amax(1)
        )


def _ensemble(*nets: Reader) -> NetworkEnsemble:
    return NetworkEnsemble(list(nets))  # type: ignore[arg-type]


def test_the_crop_follows_the_networks_and_the_mask_only_checks() -> None:
    ph = make_phantom(OFF_CENTRE)
    net = Reader()
    pre, out = score_raw_study(ph.raw(), _ensemble(net), gland_mask=ph.gland)
    assert out is not None and pre.sidecar["crop_strategy"] == "two_pass"
    np.testing.assert_allclose(
        pre.sidecar["crop"]["center_lps_mm"], OFF_CENTRE.gland_center_mm, atol=2.0
    )
    assert pre.sidecar["crop"]["gland_fraction_outside"] < 0.01
    # the final crop is the last one the gland search saw, so it is not computed again
    assert net.calls == pre.sidecar["gland_predictions"]
    # a wrong supplied mask moves nothing
    shifted = sitk.Image(ph.gland)
    shifted.SetOrigin([o + 20 for o in ph.gland.GetOrigin()])
    again, _ = score_raw_study(ph.raw(), _ensemble(Reader()), gland_mask=shifted)
    assert again.sidecar["crop"]["center_lps_mm"] == pre.sidecar["crop"]["center_lps_mm"]


def test_networks_share_one_crop_and_keep_their_own_numbers() -> None:
    ph = make_phantom(OFF_CENTRE)
    _, both = score_raw_study(ph.raw(), _ensemble(Reader(3.0), Reader(0.0)))
    _, one = score_raw_study(ph.raw(), _ensemble(Reader(3.0)))
    assert both is not None and one is not None
    assert both.numbers[0] == one.numbers[0]
    assert both.numbers[1].lesion_max_prob == pytest.approx(0.5)
    want = (both.numbers[0].lesion_max_prob + 0.5) / 2
    assert float(both.lesion_prob.max()) == pytest.approx(want, abs=1e-6)


def test_networks_with_clinical_inputs_are_refused() -> None:
    with pytest.raises(ValueError, match="image-only"):
        _ensemble(Reader(clinical=True))


@pytest.mark.parametrize("scale", [1.0, 0.45])
def test_the_service_field_of_view_check_is_the_services(scale: float) -> None:
    """Same verdict as the pipeline run without a mask, as the service runs it."""
    ph = make_phantom(OFF_CENTRE.with_(dwi_fov_scale=scale))
    pre, _ = score_raw_study(ph.raw(), _ensemble(Reader()))
    codes = {"FOV_MISMATCH", "PARTIAL_DWI_COVERAGE"}
    assert service_fov_issues(ph.raw()) == sorted(codes & {*pre.qc.errors, *pre.qc.warnings})
    assert bool(pre.qc.errors) == (scale < 1)


def test_each_sequence_gets_its_own_field_of_view_code(monkeypatch: pytest.MonkeyPatch) -> None:
    shares = iter([0.80, 0.90])  # ADC refused, high-b only warned about
    monkeypatch.setattr(geo, "coverage", lambda *_: next(shares))
    got = service_fov_issues(make_phantom(OFF_CENTRE).raw())
    assert got == ["FOV_MISMATCH", "PARTIAL_DWI_COVERAGE"]


def test_averaged_inputs_are_those_of_the_shared_case_score() -> None:
    key = dev_folds()[1][0]
    ms = pd.DataFrame({"patient_age": [60.0], "psa": [7.0]}, index=pd.Index([key]))
    nets = [NetworkNumbers(0.9, 0.5, 2.0, 30.0), NetworkNumbers(0.3, 0.1, 0.0, 80.0)]
    oofs = [
        pd.DataFrame({"y": 1, "case_logit": i, **vars(n)}, index=ms.index)
        for i, n in enumerate(nets)
    ]
    table, x = rs.ensemble_table(oofs, ms)
    assert table["case_logit"].iloc[0] == 0.5
    want = average_features(nets, 60.0, 7.0)
    assert {c: float(x[c].iloc[0]) for c in x} == pytest.approx(want)


def test_reading_and_next_step() -> None:
    assert rs.read_crop_effect(-0.015, 0.01) == "kept"
    assert rs.read_crop_effect(-0.05, -0.021) == "worse"
    assert rs.read_crop_effect(-0.03, 0.01) == "undetermined"
    assert rs.read_crop_effect(float("nan"), float("nan")) == "undetermined"
    kept = {"scores": {n: {"reading": "kept"} for n in rs.SCORES}}
    assert rs.next_step(kept, -0.03) == "recipe_unchanged"
    assert rs.next_step(kept, -0.031) == "stop_and_decide"
    assert rs.next_step(kept, None) == "stop_and_decide"
    one = {"scores": {"image": {"reading": "kept"}, "x": {"reading": "undetermined"}}}
    assert rs.next_step(one, 0.0) == "stop_and_decide"


def test_a_checkpoint_that_does_not_reproduce_its_rows_is_refused() -> None:
    oof = pd.DataFrame({"case_logit": [1.0]}, index=["a"])
    assert rs.check_control([{"study_key": "a", "case_logits": [1.05]}], [oof]) < 0.1
    with pytest.raises(ValueError, match="not the same checkpoint"):  # a NaN after a finite gap
        good = {"study_key": "a", "case_logits": [1.0]}
        rs.check_control([good, {"study_key": "a", "case_logits": [float("nan")]}, good], [oof])
    for bad in (1.2, float("nan")):
        with pytest.raises(ValueError, match="not the same checkpoint"):
            rs.check_control([{"study_key": "a", "case_logits": [bad]}], [oof])


# ------------------------------------------------------------------- the whole command
@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, list[Path]]:
    """Folds 1-3 with four phantom studies each, and one run per fold."""
    monkeypatch.delenv(test_lock.UNLOCK_ENV, raising=False)
    monkeypatch.setattr(rs, "data_root", lambda: tmp_path)
    monkeypatch.setattr(
        rs,
        "load_sources",
        lambda: {
            "picai_labels": {"local_dir": "labels"},
            "zenodo": {"picai_images": {"local_dir": "images"}},
        },
    )
    monkeypatch.setattr(provenance, "require_clean_tree", lambda _: None)
    monkeypatch.setattr(rs, "check_official", lambda *_: None)
    monkeypatch.setattr(
        rs.NetworkEnsemble, "load", classmethod(lambda cls, c: _ensemble(*[Reader() for _ in c]))
    )
    labels = tmp_path / "labels"
    spec = THICK
    phantoms = {1: make_phantom(spec), 0: make_phantom(spec.with_(lesion_radius_mm=0.1))}
    net = _ensemble(Reader())
    numbers = {}
    for y, ph in phantoms.items():
        _, out = score_raw_study(ph.raw(), net, crop="gland", gland_mask=ph.gland)
        assert out is not None
        numbers[y] = {**vars(out.numbers[0]), "case_logit": out.case_logits[0]}
    lesions = labels / LESION_DIR / LesionSource.HUMAN_RESAMPLED.value
    lesions.mkdir(parents=True)
    rows, runs = [], []
    for f in (1, 2, 3):
        oof = []
        for i, key in enumerate(dev_folds()[f][:4]):
            y = i % 2
            ph = phantoms[y]
            ph.spec = spec.with_(key=key)
            write_picai_layout(ph, tmp_path / "images", labels / GLAND_SUBDIR)
            if y:
                sitk.WriteImage(ph.lesion * 3, str(lesions / f"{key}.nii.gz"))
            oof.append({"study_key": key, "y": y, **numbers[y]})
            row = dict.fromkeys(EXPECTED_COLUMNS, "")
            pid, sid = key.split("_")
            row |= {"patient_id": pid, "study_id": sid, "patient_age": str(60 + i)}
            row |= {"psa": "" if i == 3 else str(4 + i), "case_csPCa": "YES" if y else "NO"}
            rows.append(row)
        run = tmp_path / "runs/train" / f"img_fold{f}" / "r1"
        (run / "checkpoints").mkdir(parents=True)
        (run / "checkpoints/last.ckpt").write_text(f"fold {f}")
        pd.DataFrame(oof).to_csv(run / "oof.csv", index=False)
        (run / "metrics.json").write_text(json.dumps({"detection": {"lesion_ap": 0.9}}))
        runs.append(run)
    (labels / "clinical_information").mkdir()
    pd.DataFrame(rows).to_csv(labels / "clinical_information/marksheet.csv", index=False)
    return tmp_path, runs


def test_whole_command_writes_aggregates_and_resumes(
    data: tuple[Path, list[Path]], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, runs = data
    out = rs.rescore(runs, workers=0, n_boot=10)
    check_aggregate(out / "metrics.json")
    m = json.loads((out / "metrics.json").read_text())
    assert m["crop_effect"]["folds"] == [1, 2, 3]
    for s in m["crop_effect"]["scores"].values():
        assert s["delta"] == 0.0 and s["reading"] == "kept"  # the reader finds every gland
    assert m["lesion_ap_change"] == 0.0
    assert m["per_fold"]["1"]["lesion_ap_eval_fold"] == 0.9  # listed, not compared
    assert m["next_step"] == "recipe_unchanged"
    fold = m["per_fold"]["1"]
    assert fold["n_studies"] == 4 and fold["detection"]["n_lesions"] == 2
    assert fold["n_annotated_lesion_studies"] == 2 and fold["n_lesion_partly_outside"] == 0
    rows = pd.read_csv(out / "networks.csv")
    assert len(rows) == 12 and set(rows["network"]) == {f"img_fold{f}/r1" for f in (1, 2, 3)}

    def explode(*_: Any) -> None:
        raise AssertionError("a finished study was scored again")

    monkeypatch.setattr(rs, "_work", explode)
    with pytest.raises(FileExistsError):  # same second, same folder name: never overwritten
        monkeypatch.setattr(rs.provenance, "run_dir", lambda *_: out.mkdir())
        rs.rescore(runs, workers=0, n_boot=10)


def test_only_complete_and_unchanged_studies_are_reused(data: tuple[Path, list[Path]]) -> None:
    root, _ = data
    inputs = rs.Inputs(root / "images", root / "labels" / GLAND_SUBDIR, root / "labels",
                       PreprocessConfig())  # fmt: skip
    task = rs.Task(dev_folds()[1][1], 1, LesionSource.HUMAN_RESAMPLED.value)
    cases = root / "cases"
    cases.mkdir()
    rs._WORKER.update(inputs=inputs, networks=_ensemble(Reader()))
    assert not rs.finished(task, inputs, cases)
    rs._work(task, cases)
    assert rs.finished(task, inputs, cases)
    assert not rs.finished(rs.Task(task.key, 1, LesionSource.HUMAN_POOCH25.value), inputs, cases)
    maps = cases / f"{task.key}.npz"
    maps.rename(maps.with_suffix(".away"))
    assert not rs.finished(task, inputs, cases)
    maps.with_suffix(".away").rename(maps)
    lesion = rs._lesion_file(task, inputs)
    sitk.WriteImage(sitk.ReadImage(str(lesion)) * 0, str(lesion))
    assert not rs.finished(task, inputs, cases)
    rs._work(rs.Task(task.key, 1, None), cases)  # the annotation is gone: its old maps go too
    assert not maps.exists()


def test_a_lesion_outside_the_crop_counts_as_missed(tmp_path: Path) -> None:
    ph = make_phantom(THICK)
    grid = full_grid(ph.t2w, PreprocessConfig())
    on_grid = sitk.GetArrayFromImage(geo.resample_to_reference(ph.lesion, grid, geo.NEAREST, 0))
    size, at = list(grid.GetSize()), [0, 0, 0]
    size[0] = int(np.nonzero(on_grid)[2].min())  # a crop that ends where the lesion begins
    crop = sitk.RegionOfInterest(grid, size, at)
    half = np.zeros(crop.GetSize()[::-1], np.float32)
    half[2:4, 2:5, 2:5] = 0.3  # a false alarm inside that crop
    for name, det in (("det", paste(half, crop, grid)), ("det_mask_crop", on_grid * 0.9)):
        assert det.shape == on_grid.shape
        maps = {"lesion": on_grid, name: det.astype(np.float32)}
        np.savez(tmp_path / f"{name}.npz", **trim(maps))
    missed = rs.detection_of_fold(tmp_path, ["det"], 5)
    found = rs.detection_of_fold(tmp_path, ["det_mask_crop"], 5, "det_mask_crop")
    assert (missed["lesion_ap"], missed["n_lesions"]) == (0.0, 1)
    assert found["lesion_ap"] == 1.0


def test_a_trial_must_be_scratch_and_fold_4_is_refused(
    data: tuple[Path, list[Path]], tmp_path: Path
) -> None:
    _, runs = data
    with pytest.raises(ValueError, match="scratch"):
        rs.rescore(runs, limit=2, workers=0)
    oof = pd.read_csv(runs[0] / "oof.csv")
    locked = sorted(test_lock.locked_study_keys())[0]
    oof.loc[0, "study_key"] = locked
    oof.to_csv(runs[0] / "oof.csv", index=False)
    with pytest.raises(test_lock.TestSetLockedError):
        rs.rescore(runs, workers=0)
    with pytest.raises(ValueError, match="given twice"):
        rs.group_runs([runs[1], runs[1]])


def test_lesion_cut_by_the_crop_is_measured(data: tuple[Path, list[Path]]) -> None:
    root, _ = data
    inputs = rs.Inputs(root / "images", root / "labels" / GLAND_SUBDIR, root / "labels",
                       PreprocessConfig())  # fmt: skip
    key = dev_folds()[1][1]
    task = rs.Task(key, 1, LesionSource.HUMAN_RESAMPLED.value)
    facts, maps = rs.score_study(task, inputs, _ensemble(Reader()))
    assert maps["lesion"].any()
    assert facts["lesion_inside"] == 1.0  # exact: no resampling error in the share
    ref = make_phantom(THICK).t2w
    away = sitk.Image(ref)
    away.SetOrigin([o + 500 for o in ref.GetOrigin()])
    target, inside = rs._lesion_target(task, inputs, away, ref)
    assert inside == 0.0 and target is not None and target.any()  # still in the target
    half = sitk.RegionOfInterest(ref, [ref.GetWidth(), ref.GetHeight(), 10], [0, 0, 0])
    _, inside = rs._lesion_target(task, inputs, half, ref)
    assert inside is not None and 0.2 < inside < 0.8
    assert rs._lesion_target(rs.Task(key, 1, None), inputs, ref, ref) == (None, None)


def test_gland_outside_the_crop_counts_as_missed() -> None:
    """A crop that cuts the gland must not look like perfect agreement."""
    inside = np.zeros((2, 4, 4), bool)
    inside[0] = True  # 16 voxels predicted and in the mask, 16 more of the mask were cut off
    assert rs.whole_gland_agreement(inside, inside, 16) == 1.0
    assert rs.whole_gland_agreement(inside, inside, 32) == pytest.approx(2 / 3)


def test_a_repo_that_changes_during_the_run_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    prov = {"git_sha": provenance.git_sha(), "git_dirty": provenance.git_dirty()}
    rs.check_code_unchanged(prov)
    monkeypatch.setattr(provenance, "git_sha", lambda: "b" * 40)
    with pytest.raises(RuntimeError, match="repo changed"):
        rs.check_code_unchanged(prov)
