"""Rescore the development folds on the crop the service uses (SAP decision D6). CPU, free.

Every development score so far (``docs/RESULTS.md`` R1-R4) used a crop centred on the supplied
whole-gland mask. The service has no such mask: the network finds the gland itself. This command
repeats the out-of-fold scoring of folds 0-3 from the raw images with that crop
(:mod:`prostatedx.evaluate.ensemble`), refits the case equations across folds on the new numbers
(:mod:`prostatedx.evaluate.fusion_nested`), and compares both crops study by study.

**Rule (written before the first real run; ``docs/EVALUATION.md``).**

* Scores compared: the ``image`` equation and the multimodal equation with the image fallback for
  studies without PSA (:data:`SCORES`), each refitted on its own crop's rows.
* Headline: mean AUROC of folds 1-3, service crop minus mask crop, 95 % paired patient bootstrap.
  ``kept`` = the whole interval is above -:data:`MARGIN`; ``worse`` = the whole interval is below
  it; otherwise ``undetermined``.
* :func:`next_step`: if both scores are ``kept`` and the mean lesion AP of folds 1-3 is at most
  :data:`MAX_AP_DROP` lower than on the mask crop, the recipe stays as it is and the extra seeds
  may start. Anything else stops the plan: the causes are looked at and B decides. Lesions of both
  crops are judged on the uncropped grid, so a lesion that a crop misses counts as missed.

Everything else is descriptive: gland Dice and volume, distance between the two crop centres,
share of the gland outside the crop, lesions cut by the crop, and how many studies the service's
field-of-view check would flag or refuse (they are scored all the same, SAP §3).

Several networks per fold (more seeds) may be given: they share one crop found with their mean
gland map, and their numbers are averaged in the equations' form.

Output: ``$PROSTATEDX_DATA/runs/rescore_service_crop/<stamp>_<sha>/`` with ``metrics.json`` and
``provenance.json`` (aggregates, publishable) and ``networks.csv`` (one row per study and network;
never committed), the input of the final fit. Finished studies are kept in
``$PROSTATEDX_DATA/rescored/`` and reused when the command is repeated at the same commit.
Fold 4 is refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk

from prostatedx.data.labels import LESION_DIR, LesionSource, lesion_source_table
from prostatedx.data.manifests import data_root, load_sources
from prostatedx.data.marksheet import load_marksheet
from prostatedx.data.splits import patient_of
from prostatedx.evaluate.bootstrap import N_BOOT_DEFAULT
from prostatedx.evaluate.detection import (
    bootstrap_detection,
    detection_map_from_softmax,
    evaluate_detection,
    summarize,
)
from prostatedx.evaluate.ensemble import (
    EnsembleOutput,
    NetworkEnsemble,
    full_grid,
    paste,
    score_raw_study,
    service_fov_issues,
    trim,
)
from prostatedx.evaluate.fold import MAX_LOGIT_GAP
from prostatedx.evaluate.fusion_check import build_features, read_oof
from prostatedx.evaluate.fusion_nested import (
    HEADLINE_FOLDS,
    PSA_FALLBACK,
    FoldScores,
    _interval,
    check_official,
    describe_run,
    fold_aurocs,
    nested_scores,
)
from prostatedx.evaluate.fusion_nested import summarize as summarize_nested
from prostatedx.evaluate.gland import bland_altman, volume_ml
from prostatedx.io.mha import read_gland_mask, read_picai_study, study_paths
from prostatedx.preprocess import geometry as geo
from prostatedx.preprocess.config import PREPROCESS_VERSION, CropStrategy, PreprocessConfig
from prostatedx.preprocess.run import GLAND_SUBDIR
from prostatedx.train.targets import lesion_on_crop_grid
from prostatedx.utils import provenance
from prostatedx.utils.logging import get_logger, log_fields, safe_id
from prostatedx.utils.test_lock import assert_none_locked

log = get_logger(__name__)

EXPERIMENT = "rescore_service_crop"
SEED = 20270102
#: Scores the rule is about: MRI only, and multimodal with the fallback for a missing PSA.
SCORES: tuple[str, str] = ("image", PSA_FALLBACK)
MARGIN = 0.02  # AUROC; the non-inferiority margin proposed in the SAP (D2)
MAX_AP_DROP = 0.03
#: Studies per fold scored on the training crop first: the checkpoint must reproduce its own rows.
N_CONTROL = 3
NUMBERS = ("lesion_max_prob", "lesion_topk_prob", "lesion_volume_ml", "gland_volume_ml")


@dataclass(frozen=True)
class Inputs:
    """Folders a worker reads from."""

    images: Path
    glands: Path
    labels: Path
    cfg: PreprocessConfig


@dataclass(frozen=True)
class Task:
    """One study: its label and which lesion annotation it has (None = none)."""

    key: str
    y: int
    source: str | None


# ------------------------------------------------------------------------------ one study
def _lesion_target(
    task: Task, inputs: Inputs, reference: sitk.Image, grid: sitk.Image
) -> tuple[np.ndarray | None, float | None]:
    """Target on the uncropped ``grid`` (None = no usable target) and the lesion's share inside
    the crop ``reference``.

    The crop is cut from ``grid``, so counting voxels on both gives exactly the part the crop
    removes, without resampling error.
    """
    if task.source is None:
        shape = grid.GetSize()[::-1]
        return (np.zeros(shape, np.uint8), None) if task.y == 0 else (None, None)
    src = LesionSource(task.source)
    lesion = sitk.ReadImage(str(_lesion_file(task, inputs)))
    target = lesion_on_crop_grid(lesion, src, grid)
    whole = int(target.sum())
    inside = int(lesion_on_crop_grid(lesion, src, reference).sum())
    return target, None if whole == 0 else inside / whole


def _lesion_file(task: Task, inputs: Inputs) -> Path:
    return inputs.labels / LESION_DIR / str(task.source) / f"{task.key}.nii.gz"


def fingerprint(task: Task, inputs: Inputs) -> str:
    """Identifies what a kept study was made from: its label, annotation, gland mask and images.

    The two small label files are hashed. The images (md5-verified at download) go in by name,
    size and modification time, so the check stays cheap.
    """
    parts = [task.key, str(task.y), str(task.source)]
    small = [inputs.glands / f"{task.key}.nii.gz"]
    if task.source is not None:
        small.append(_lesion_file(task, inputs))
    parts += [_sha256(p) if p.is_file() else "missing" for p in small]
    for seq, p in sorted(study_paths(inputs.images, task.key).items()):
        st = p.stat() if p.is_file() else None
        parts.append(f"{seq} {st.st_size} {st.st_mtime_ns}" if st else f"{seq} missing")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def finished(task: Task, inputs: Inputs, cases: Path) -> bool:
    """Was this study kept in full, from the same inputs?"""
    path = cases / f"{task.key}.json"
    if not path.is_file():
        return False
    facts = json.loads(path.read_text())
    maps_there = not facts["has_maps"] or (cases / f"{task.key}.npz").is_file()
    return maps_there and facts["inputs"] == fingerprint(task, inputs)


def whole_gland_agreement(
    predicted: np.ndarray, mask_in_crop: np.ndarray, whole_voxels: int
) -> float:
    """Dice against the whole supplied mask: gland outside the crop counts as missed."""
    total = int(predicted.sum()) + whole_voxels
    return 1.0 if total == 0 else float(2 * np.sum(predicted & mask_in_crop) / total)


def score_study(
    task: Task, inputs: Inputs, networks: NetworkEnsemble, crop: CropStrategy = "two_pass"
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Everything kept about one study: JSON-ready facts, and detection maps + lesion target."""
    raw = read_picai_study(inputs.images, task.key)  # refuses locked fold 4
    mask = read_gland_mask(inputs.glands, task.key)
    pre, out = score_raw_study(raw, networks, inputs.cfg, crop=crop, gland_mask=mask)
    facts: dict[str, Any] = {
        "study_key": task.key,
        "y": task.y,
        "errors": pre.qc.errors,
        "warnings": pre.qc.warnings,
        "service_fov": service_fov_issues(raw, inputs.cfg),
    }
    if out is None or pre.reference is None or raw.t2w is None:
        return facts, {}
    facts |= {
        "networks": [asdict(n) for n in out.numbers],
        "case_logits": list(out.case_logits),
        "gland_volume_ml": out.gland_volume_ml,
        "gland_predictions": pre.sidecar.get("gland_predictions"),
        "crop_center_lps_mm": pre.sidecar["crop"]["center_lps_mm"],
        "gland_fraction_outside": pre.sidecar["crop"].get("gland_fraction_outside"),
    }
    if crop != "two_pass":  # the control needs the networks' numbers only
        return facts, {}
    spacing = inputs.cfg.spacing_zyx
    grid = full_grid(raw.t2w, inputs.cfg)
    if mask is not None and "gland" in pre.masks:
        on_t2w = geo.resample_to_reference(mask, raw.t2w, geo.NEAREST, 0)
        whole = sitk.GetArrayFromImage(geo.resample_to_spacing(on_t2w, spacing, geo.NEAREST)) > 0
        facts["mask_volume_ml"] = volume_ml(whole, spacing)
        facts["gland_dice"] = whole_gland_agreement(
            out.gland_prob > 0.5, pre.masks["gland"] > 0, int(whole.sum())
        )
    target, facts["lesion_inside"] = _lesion_target(task, inputs, pre.reference, grid)
    if target is None:
        return facts, {}
    # Lesions of both crops are judged on the uncropped grid against one target, so a lesion that
    # a crop misses is a missed lesion.
    maps = {"lesion": target, "det": _detection_on(grid, out, pre.reference)}
    pre_mask, out_mask = score_raw_study(raw, networks, inputs.cfg, crop="gland", gland_mask=mask)
    if out_mask is None or pre_mask.reference is None:
        raise ValueError("the supplied-mask crop was refused by the quality check")
    maps["det_mask_crop"] = _detection_on(grid, out_mask, pre_mask.reference)
    return facts, trim(maps)


def _detection_on(grid: sitk.Image, out: EnsembleOutput, reference: sitk.Image) -> np.ndarray:
    det = detection_map_from_softmax(out.lesion_prob).astype(np.float32)
    return paste(det, reference, grid)


_WORKER: dict[str, Any] = {}


def _start_worker(checkpoints: list[Path], inputs: Inputs, threads: int) -> None:
    import torch

    torch.set_num_threads(threads)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(threads)
    _WORKER.update(networks=NetworkEnsemble.load(checkpoints), inputs=inputs)


def _work(task: Task, cases: Path) -> str:
    """Score one study and keep it; the JSON is written last, so it marks a finished study."""
    made_from = fingerprint(task, _WORKER["inputs"])  # before reading, so a change is noticed
    facts, maps = score_study(task, _WORKER["inputs"], _WORKER["networks"])
    facts |= {"inputs": made_from, "has_maps": bool(maps)}
    (cases / f"{task.key}.npz").unlink(missing_ok=True)  # of an attempt with other inputs
    if maps:
        tmp = cases / f".{task.key}.npz"
        with tmp.open("wb") as f:
            np.savez_compressed(f, **maps)  # type: ignore[arg-type]
        os.replace(tmp, cases / f"{task.key}.npz")
    tmp = cases / f".{task.key}.json"
    tmp.write_text(json.dumps(facts))
    os.replace(tmp, cases / f"{task.key}.json")
    return task.key


def _control(task: Task) -> dict[str, Any]:
    return score_study(task, _WORKER["inputs"], _WORKER["networks"], crop="gland")[0]


def check_control(facts: Sequence[dict[str, Any]], oofs: Sequence[pd.DataFrame]) -> float:
    """The checkpoints, run from the raw images on the training crop, must give their own rows.

    Returns the largest case-logit gap; raises if it is too large (another checkpoint, other data
    or changed preprocessing).
    """
    gaps = []
    for f in facts:
        if "case_logits" not in f:
            raise ValueError("a control study was refused by the quality check")
        for logit, oof in zip(f["case_logits"], oofs, strict=True):
            gaps.append(abs(logit - float(oof.loc[f["study_key"], "case_logit"])))
    worst = float(np.max(gaps))  # NaN if any gap is NaN, which the check below refuses
    if not worst <= MAX_LOGIT_GAP:
        raise ValueError(
            f"on the training crop the networks differ from their own out-of-fold file by up to "
            f"{worst:.3g}: not the same checkpoint, data or preprocessing"
        )
    return worst


def score_fold_studies(
    fold: int,
    tasks: list[Task],
    oofs: list[pd.DataFrame],
    checkpoints: list[Path],
    inputs: Inputs,
    cases: Path,
    workers: int,
) -> float:
    """Score every study of one fold that is not finished yet; returns the control's gap."""
    assert_none_locked([t.key for t in tasks], "service-crop rescoring")
    cases.mkdir(parents=True, exist_ok=True)
    todo = [t for t in tasks if not finished(t, inputs, cases)]
    threads = max(1, (os.cpu_count() or 1) // max(1, workers))
    init: dict[str, Any] = {
        "initializer": _start_worker,
        "initargs": (checkpoints, inputs, threads),
    }
    made: Executor
    if workers == 0:  # debugging and tests: everything in this process
        made = ThreadPoolExecutor(1, **init)
    else:
        spawn = multiprocessing.get_context("spawn")
        made = ProcessPoolExecutor(workers, mp_context=spawn, **init)
    failed = 0
    with made as pool:
        try:
            gap = check_control(list(pool.map(_control, tasks[:N_CONTROL])), oofs)
            log.info("fold started", extra=log_fields(fold=fold, to_do=len(todo), of=len(tasks)))
            t0 = time.monotonic()
            jobs = {pool.submit(_work, t, cases): t for t in todo}
            for i, job in enumerate(as_completed(jobs), start=1):
                try:
                    job.result()
                except BrokenProcessPool:
                    raise
                except Exception as e:  # finish the others, then stop
                    failed += 1
                    log.error(
                        "study failed",
                        extra=log_fields(study=safe_id(jobs[job].key), error=type(e).__name__),
                    )
                if i % 25 == 0 or i == len(todo):
                    left = (time.monotonic() - t0) / i * (len(todo) - i) / 60
                    log.info(
                        "scored",
                        extra=log_fields(fold=fold, n=i, of=len(todo), minutes_left=round(left)),
                    )
        except BrokenProcessPool as e:
            raise RuntimeError(
                "a worker process died (out of memory?). Repeat the command with fewer --workers; "
                "finished studies are kept"
            ) from e
    if failed:
        raise RuntimeError(f"{failed} studies of fold {fold} failed; the others are kept")
    return gap


# ------------------------------------------------------------------------------ aggregates
def ensemble_table(
    oofs: Sequence[pd.DataFrame], marksheet: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Networks of one fold -> (rows with label and mean learned logit, averaged inputs).

    The inputs are averaged after the transformation, as in ``clinical.case_score``.
    """
    first = oofs[0]
    others = [o.loc[first.index] for o in oofs]
    if any(set(o.index) != set(first.index) for o in oofs):
        raise ValueError("the networks of a fold were not scored on the same studies")
    table = first.copy()
    table["case_logit"] = np.mean([o["case_logit"].to_numpy(float) for o in others], axis=0)
    feats = [build_features(o, marksheet) for o in others]
    mean = np.mean([f.to_numpy(float) for f in feats], axis=0)
    return table, pd.DataFrame(mean, index=first.index, columns=feats[0].columns)


def nested_for(folds: dict[int, list[pd.DataFrame]], marksheet: pd.DataFrame) -> FoldScores:
    """Nested equation scores with each fold's networks averaged."""
    made = {f: ensemble_table(oofs, marksheet) for f, oofs in folds.items()}
    return nested_scores(
        {f: t for f, (t, _) in made.items()}, marksheet, feats={f: x for f, (_, x) in made.items()}
    )


def read_crop_effect(lo: float, hi: float) -> str:
    """``kept`` / ``worse`` / ``undetermined`` against -:data:`MARGIN` (module docstring)."""
    if np.isfinite(lo) and lo > -MARGIN:
        return "kept"
    if np.isfinite(hi) and hi < -MARGIN:
        return "worse"
    return "undetermined"


def crop_effect(
    service: FoldScores, mask: FoldScores, rng: np.random.Generator, n_boot: int
) -> dict[str, Any]:
    """Paired AUROC differences, service crop minus mask crop, over the headline folds."""
    both: FoldScores = {}
    for f, (y, groups, s) in service.items():
        y_mask, groups_mask, m = mask[f]
        if not (np.array_equal(y, y_mask) and np.array_equal(groups, groups_mask)):
            raise ValueError("the two crops were not scored on the same studies")
        both[f] = (
            y,
            groups,
            {f"{n}@{c}": d[n] for n in SCORES for c, d in (("service", s), ("mask", m))},
        )
    point, boot = fold_aurocs(both, rng, n_boot)
    cols = [i for i, f in enumerate(both) if f in HEADLINE_FOLDS]
    out: dict[str, Any] = {"folds": [f for f in both if f in HEADLINE_FOLDS], "scores": {}}
    for n in SCORES:
        d = point[f"{n}@service"] - point[f"{n}@mask"]
        ci = _interval((boot[f"{n}@service"] - boot[f"{n}@mask"])[:, cols].mean(axis=1))
        out["scores"][n] = {
            "service_crop": float(point[f"{n}@service"][cols].mean()),
            "mask_crop": float(point[f"{n}@mask"][cols].mean()),
            "delta": float(d[cols].mean()),
            **ci,
            "reading": read_crop_effect(ci["lo"], ci["hi"]),
            "delta_per_fold": {str(f): float(v) for f, v in zip(both, d, strict=True)},
        }
    return out


def next_step(effect: dict[str, Any], ap_change: float | None) -> str:
    """The pre-stated consequence: ``recipe_unchanged`` or ``stop_and_decide``."""
    kept = all(s["reading"] == "kept" for s in effect["scores"].values())
    if kept and ap_change is not None and ap_change >= -MAX_AP_DROP:
        return "recipe_unchanged"
    return "stop_and_decide"


def _spread(values: Sequence[float | None]) -> dict[str, float] | None:
    v = np.array([x for x in values if x is not None], dtype=float)
    if v.size < 5:
        return None
    return {
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "p05": float(np.percentile(v, 5)),
        "p95": float(np.percentile(v, 95)),
    }


def describe_fold(
    facts: list[dict[str, Any]], mask_centers: dict[str, list[float] | None]
) -> dict[str, Any]:
    """Crop, gland and quality-check counts of one fold (no per-study values)."""
    shift = []
    for f in facts:
        a, b = f["crop_center_lps_mm"], mask_centers.get(f["study_key"])
        if a is not None and b is not None:
            shift.append(float(np.linalg.norm(np.subtract(a, b))))
    with_mask = [f for f in facts if "mask_volume_ml" in f]
    model = np.array([f["gland_volume_ml"] for f in with_mask])
    ref = np.array([f["mask_volume_ml"] for f in with_mask])
    inside = [f["lesion_inside"] for f in facts if f["lesion_inside"] is not None]
    return {
        "n_studies": len(facts),
        "gland_dice": _spread([f.get("gland_dice") for f in facts]),
        "volume_model_vs_mask_ml": bland_altman(model, ref) if len(model) >= 3 else None,
        "crop_center_shift_mm": _spread(shift),
        "n_shift_over_10_mm": sum(s > 10 for s in shift),
        "gland_fraction_outside": _spread([f.get("gland_fraction_outside") for f in facts]),
        "n_annotated_lesion_studies": len(inside),
        "n_lesion_partly_outside": sum(v < 0.9 for v in inside),
        "n_lesion_fully_outside": sum(v == 0 for v in inside),
        "gland_predictions": {
            str(k): n for k, n in sorted(Counter(f["gland_predictions"] for f in facts).items())
        },
        "qc_warnings": dict(sorted(Counter(w for f in facts for w in f["warnings"]).items())),
        "service_field_of_view_check": dict(
            sorted(Counter(w for f in facts for w in f["service_fov"]).items())
        ),
    }


def detection_of_fold(
    cases: Path, keys: list[str], n_boot: int, det: str = "det"
) -> dict[str, Any]:
    """Lesion AP of one fold on the uncropped grid; ``det`` names the crop's detection map."""
    used = [k for k in keys if (cases / f"{k}.npz").is_file()]
    dets, lesions = [], []
    for k in used:
        with np.load(cases / f"{k}.npz") as z:
            dets.append(z[det])
            lesions.append(z["lesion"])
    metrics = evaluate_detection(dets, lesions, used)
    ci = bootstrap_detection(
        metrics, {k: patient_of(k) for k in used}, np.random.default_rng(SEED), n_boot
    )["lesion_ap"]
    s = summarize(metrics)
    return {
        "lesion_ap": s.lesion_ap,
        "lesion_ap_ci": ci.as_dict(),
        "sensitivity_at_fp": {str(k): v for k, v in s.sensitivity_at_fp.items()},
        "n_studies": len(used),
        "n_lesions": s.num_lesions,
    }


def eval_fold_ap(run_dirs: Sequence[Path]) -> float | None:
    """Lesion AP of ``make eval-fold`` (target cut to the mask crop; single network only)."""
    path = run_dirs[0] / "metrics.json"
    if len(run_dirs) != 1 or not path.is_file():
        return None
    return float(json.loads(path.read_text())["detection"]["lesion_ap"])


def ap_change(service: dict[int, float], mask: dict[int, float]) -> float | None:
    """Mean change of the lesion AP over the headline folds, None if a fold is missing."""
    diffs = []
    for f in HEADLINE_FOLDS:
        if f not in service or f not in mask:
            return None
        diffs.append(service[f] - mask[f])
    return float(np.mean(diffs))


# ------------------------------------------------------------------------------ command
def group_runs(run_dirs: Sequence[Path]) -> dict[int, list[tuple[Path, pd.DataFrame]]]:
    """Runs per development fold; the networks of a fold must cover the same studies."""
    out: dict[int, list[tuple[Path, pd.DataFrame]]] = {}
    for d in run_dirs:
        oof = read_oof(d / "oof.csv")  # refuses fold 4 and mixed folds
        out.setdefault(int(oof.attrs["fold"]), []).append((d, oof))
    for f, runs in out.items():
        if len({d.resolve() for d, _ in runs}) != len(runs):
            raise ValueError(f"a run of fold {f} was given twice")
        if any(set(o.index) != set(runs[0][1].index) for _, o in runs):
            raise ValueError(f"the runs of fold {f} cover different studies")
    return dict(sorted(out.items()))


def check_code_unchanged(prov: dict[str, Any]) -> None:
    """Refuse to go on if the repo was pulled or edited since the run began."""
    now = (provenance.git_sha(), provenance.git_dirty())
    if now != (prov["git_sha"], prov["git_dirty"]):
        raise RuntimeError(
            "the repo changed while this was running, so the result could not be tied to one "
            "version of the code. Repeat the command and leave the repo alone until it ends"
        )


def trial_keys(oof: pd.DataFrame, limit: int) -> list[str]:
    """The first ``limit`` studies, half of each label, so that a small trial can be fitted."""
    half = max(1, limit // 2)
    return [str(k) for y in (1, 0) for k in oof.index[oof["y"] == y][:half]]


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def network_rows(
    facts: list[dict[str, Any]], runs: Sequence[Path], fold: int
) -> list[pd.DataFrame]:
    """One out-of-fold table per network, in the columns the equations need."""
    out = []
    for i, d in enumerate(runs):
        rows = [
            {
                "study_key": f["study_key"],
                "fold": fold,
                "network": f"{d.parent.name}/{d.name}",
                "y": f["y"],
                "case_logit": f["case_logits"][i],
                **{c: f["networks"][i][c] for c in NUMBERS},
            }
            for f in facts
        ]
        out.append(pd.DataFrame(rows).set_index("study_key"))
    return out


def rescore(
    run_dirs: Sequence[Path],
    *,
    experiment: str = EXPERIMENT,
    out_base: Path | None = None,
    workers: int = 5,
    limit: int | None = None,
    n_boot: int = N_BOOT_DEFAULT,
) -> Path:
    """Run the whole comparison (see the module docstring); returns the run folder."""
    provenance.require_clean_tree(experiment)
    scratch = experiment == provenance.SCRATCH
    if limit is not None and not scratch:
        raise ValueError("--limit is for a trial only: add --experiment scratch")
    root = data_root()
    sources = load_sources()
    labels_dir = root / sources["picai_labels"]["local_dir"]
    inputs = Inputs(
        images=root / sources["zenodo"]["picai_images"]["local_dir"],
        glands=labels_dir / GLAND_SUBDIR,
        labels=labels_dir,
        cfg=PreprocessConfig(),
    )
    groups = group_runs(run_dirs)
    described = [describe_run(d) for d in run_dirs]
    if not scratch:
        check_official(described, {f: runs[0][1] for f, runs in groups.items()})
    marksheet = load_marksheet(labels_dir / "clinical_information" / "marksheet.csv")
    marksheet = marksheet.loc[[k for runs in groups.values() for k in runs[0][1].index]]
    # taken before the hours of scoring: this is the code that runs
    prov = provenance.collect(
        experiment, SEED, {"n_boot": n_boot, "preprocess_version": PREPROCESS_VERSION}
    )
    sha = str(prov["git_sha"])
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    service: dict[int, list[pd.DataFrame]] = {}
    mask: dict[int, list[pd.DataFrame]] = {}
    per_fold: dict[str, Any] = {}
    ap_service: dict[int, float] = {}
    ap_mask: dict[int, float] = {}
    checkpoints: dict[str, str] = {}
    for f, runs in groups.items():
        dirs = [d for d, _ in runs]
        ckpts = [d / "checkpoints" / "last.ckpt" for d in dirs]
        shas = [_sha256(c) for c in ckpts]
        checkpoints |= {f"{d.parent.name}/{d.name}": s for d, s in zip(dirs, shas, strict=True)}
        keys = trial_keys(runs[0][1], limit) if limit else list(runs[0][1].index)
        oofs = [o.loc[keys] for _, o in runs]
        src = lesion_source_table(labels_dir, keys)["source"]
        y = oofs[0]["y"]
        tasks = [Task(k, int(y[k]), None if pd.isna(src[k]) else str(src[k])) for k in keys]
        tag = stamp if scratch else hashlib.sha256("".join([sha, *shas]).encode()).hexdigest()[:12]
        kept = (out_base or root) if scratch else root
        cases = kept / "rescored" / f"v{PREPROCESS_VERSION}" / f"fold{f}_{tag}"
        check_code_unchanged(prov)  # worker processes import the code again for every fold
        gap = score_fold_studies(f, tasks, oofs, ckpts, inputs, cases, workers)
        facts = [json.loads((cases / f"{k}.json").read_text()) for k in keys]
        refused = sum(bool(x["errors"]) for x in facts)
        if refused:  # the governing check passed all of them in the v1.2.0 run
            raise ValueError(f"{refused} studies of fold {f} no longer pass the quality check")
        centers = {
            k: json.loads(p.read_text())["crop"]["center_lps_mm"]
            for k in keys
            if (p := root / "preprocessed" / f"v{PREPROCESS_VERSION}" / f"{k}.json").is_file()
        }
        detection = detection_of_fold(cases, keys, n_boot)
        on_mask = detection_of_fold(cases, keys, n_boot, "det_mask_crop")
        ap_service[f], ap_mask[f] = detection["lesion_ap"], on_mask["lesion_ap"]
        per_fold[str(f)] = {
            **describe_fold(facts, centers),
            "detection": detection,
            "detection_mask_crop": on_mask,
            "lesion_ap_eval_fold": eval_fold_ap(dirs),
            "control_max_logit_gap": gap,
        }
        service[f] = network_rows(facts, dirs, f)
        mask[f] = oofs

    s_scores, m_scores = nested_for(service, marksheet), nested_for(mask, marksheet)
    one_each = all(len(runs) == 1 for runs in groups.values())
    effect = crop_effect(s_scores, m_scores, np.random.default_rng(SEED), n_boot)
    change = ap_change(ap_service, ap_mask)
    result = {
        "status": "development folds; not a test result",
        # the rule is about one network per fold; with more seeds there is nothing to decide
        "next_step": next_step(effect, change) if one_each else None,
        "crop_effect": effect,
        "lesion_ap_change": change,
        "service_crop": summarize_nested(s_scores, np.random.default_rng(SEED), n_boot),
        "mask_crop": summarize_nested(m_scores, np.random.default_rng(SEED), n_boot),
        "per_fold": per_fold,
        "runs": described,
        "checkpoint_sha256": checkpoints,
        "rule": {
            "margin_auroc": MARGIN,
            "max_lesion_ap_drop": MAX_AP_DROP,
            "scores": list(SCORES),
            "headline_folds": list(HEADLINE_FOLDS),
        },
    }
    check_code_unchanged(prov)
    prov["created_utc"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = provenance.run_dir(out_base or root / "runs", experiment, sha)
    pd.concat([t for tables in service.values() for t in tables]).to_csv(out / "networks.csv")
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    (out / "provenance.json").write_text(json.dumps(prov, indent=2))
    log.info(
        "rescoring done",
        extra=log_fields(
            out=str(out),
            next_step=result["next_step"],
            lesion_ap_change=None if change is None else round(change, 3),
            **{
                n: {k: round(v[k], 3) for k in ("service_crop", "mask_crop", "delta", "lo", "hi")}
                for n, v in effect["scores"].items()
            },
        ),
    )
    return out


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description="Development scores on the service's own crop")
    ap.add_argument("--run-dir", type=Path, nargs="+", required=True, help="image-only runs")
    ap.add_argument("--experiment", default=EXPERIMENT, help="'scratch' allows a dirty tree")
    ap.add_argument("--out", type=Path, default=None, help="default: $PROSTATEDX_DATA/runs")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None, help="trial: N studies per fold (scratch)")
    ap.add_argument("--n-boot", type=int, default=N_BOOT_DEFAULT)
    args = ap.parse_args(argv)
    rescore(
        args.run_dir,
        experiment=args.experiment,
        out_base=args.out,
        workers=args.workers,
        limit=args.limit,
        n_boot=args.n_boot,
    )


if __name__ == "__main__":
    main()
