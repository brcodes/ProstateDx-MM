"""Exploratory check: do age, PSA and PSA density add to the lesion map of a finished run?

Reads the out-of-fold file (``oof.csv``) of trained fold runs and the development rows of the
marksheet, on the CPU. Nothing is trained on images and no GPU is used. Fold 4 is refused.

**Rule, fixed before the first run on real data (31 Dec 2026, ``docs/EVALUATION.md``).**

* Inputs. Image numbers: highest lesion-map value, mean of the top 0.1 % of the map, and
  ``log(1 + suspicious volume in mL)``; all three always enter together. Clinical numbers: age
  and ``log PSA``. Density numbers: ``log(PSA / model gland volume)`` and ``log(model gland
  volume)``. The report's PSAD and volume are never read (hard rule 4).
* Ladder of logistic regressions (:data:`LADDER`), each the pipeline of the clinical baseline
  (median imputation with missing flags, standardization, L2, no tuning).
* A run's studies were held out for its network but not for these equations, so every equation
  is cross-fitted inside the run's fold: patient-grouped, stratified 5-fold cross-validation,
  repeated :data:`REPEATS` times with fixed seeds; a study's score is its mean held-out logit.
* Reported: AUROC of every rung and of the run's own case head, and paired AUROC differences
  (:data:`COMPARISONS`) with patient-clustered percentile bootstrap intervals. The bootstrap
  resamples patients with the cross-fitted scores held fixed, so it leaves out the variation
  from refitting the equations and from retraining the network.
* Primary comparison: ``image_clinical_psad`` minus ``image``. Reading of its 95 % interval
  (:func:`read_delta`): lower bound above 0 = ``gain``; anything else = ``undetermined``.
  One fold never reads as "no gain": the larger equation loses more to fitting inside a fold,
  which pulls the difference below its true value, and the interval leaves refitting out.
  Only the primary comparison carries a reading.
* Secondary, descriptive only, no reading attached (primary pair; the groups
  also show ``clinical_model_psad``): specificity at 90 % sensitivity (threshold re-chosen in
  every bootstrap replicate); AUROCs
  among studies whose label rests on histology (``labels.verification``; a stratifier, never
  an input); AUROCs in the image-equivocal third (middle third of the cross-fitted ``image``
  score). Selecting on the image score lowers the image AUROC inside that third by
  construction, and biopsy was itself decided from MRI and PSA, so neither group gives an
  unbiased gain. A group with fewer than :data:`MIN_PER_CLASS` studies of a class is skipped.
* No interaction terms: a logistic equation already lets clinical numbers move the probability
  most where the image is undecided, and one fold has too few positives to fit more.
* Primary run: the image-only network trained for 40 epochs
  (``img_fold0/20261231T035303Z_d1237c1``), because no clinical value ever reached it.

**Exploratory, not a performance estimate.** The finished networks were partly shaped by the
case loss, the multimodal one with clinical inputs behind it; fold 0 guided the recipe; one
seed per run. The result chooses the next experiment and changes no gate decision.

Usage: ``make fusion-check`` or
``python -m prostatedx.evaluate.fusion_check --run-dir <run> [<run> ...]``
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from prostatedx.clinical.baseline import LOG_FLOOR, make_model
from prostatedx.data.labels import verification
from prostatedx.data.manifests import data_root, load_sources
from prostatedx.data.marksheet import FeatureSet, feature_frame, labels, load_marksheet
from prostatedx.data.splits import dev_folds, patient_of
from prostatedx.evaluate.bootstrap import N_BOOT_DEFAULT, bootstrap_metric, paired_bootstrap_delta
from prostatedx.evaluate.metrics import METRICS
from prostatedx.evaluate.operating_points import threshold_at_sensitivity
from prostatedx.utils import provenance
from prostatedx.utils.logging import get_logger, log_fields
from prostatedx.utils.test_lock import assert_none_locked

log = get_logger(__name__)

IMAGE: tuple[str, ...] = ("lesion_max_prob", "lesion_topk_prob", "log1p_lesion_volume")
CLINICAL: tuple[str, ...] = ("age", "log_psa")
DENSITY: tuple[str, ...] = ("log_psad_model", "log_volume_model")

#: Smallest gland volume used for the density, mL (the model's own floor, ADR-0010).
VOLUME_FLOOR_ML = 1.0
N_SPLITS = 5
REPEATS = 20
SEED = 20261231
#: The pre-specified primary run (``<experiment>/<run name>``): the image-only 40-epoch network.
PRIMARY_RUN = "img_fold0/20261231T035303Z_d1237c1"
CASE_HEAD = "case_head"
#: Sensitivity at which specificity (biopsies avoided among negatives) is compared.
TARGET_SENSITIVITY = 0.90
#: Smallest number of positives and of negatives for a subgroup to be scored.
MIN_PER_CLASS = 10
#: Rungs shown in the descriptive subgroup tables.
SUBGROUP_RUNGS: tuple[str, ...] = ("image", "clinical_model_psad", "image_clinical_psad")


@dataclass(frozen=True)
class Rung:
    """One pre-specified equation of the ladder."""

    name: str
    features: tuple[str, ...]


LADDER: tuple[Rung, ...] = (
    Rung("clinical", CLINICAL),
    Rung("clinical_model_psad", CLINICAL + DENSITY),
    Rung("image", IMAGE),
    Rung("image_clinical", IMAGE + CLINICAL),
    Rung("image_clinical_psad", IMAGE + CLINICAL + DENSITY),
)
PRIMARY: tuple[str, str] = ("image", "image_clinical_psad")
#: Paired differences reported, each as second minus first.
COMPARISONS: tuple[tuple[str, str], ...] = (
    PRIMARY,
    ("image", "image_clinical"),
    ("image_clinical", "image_clinical_psad"),
    ("clinical", "image"),
    (CASE_HEAD, "image"),
    (CASE_HEAD, "image_clinical_psad"),
)
OOF_NEEDED: tuple[str, ...] = (
    "study_key",
    "y",
    "case_logit",
    "gland_volume_ml",
    "lesion_max_prob",
    "lesion_topk_prob",
    "lesion_volume_ml",
)


def read_oof(path: Path) -> pd.DataFrame:
    """A run's ``oof.csv`` indexed by study key; refuses locked studies and mixed folds."""
    oof = pd.read_csv(path, dtype={"study_key": str})
    missing = set(OOF_NEEDED) - set(oof.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    oof = oof.set_index("study_key")
    if oof.index.has_duplicates:
        raise ValueError("duplicate study keys in the out-of-fold file")
    assert_none_locked(oof.index, "fusion check")
    fold_of = {k: f for f, keys in dev_folds().items() for k in keys}
    unknown = [k for k in oof.index if k not in fold_of]
    if unknown:
        raise ValueError(f"{len(unknown)} studies are not in a development fold")
    folds = {fold_of[k] for k in oof.index}
    if len(folds) != 1:
        raise ValueError(f"the run's studies come from several folds: {sorted(folds)}")
    oof.attrs["fold"] = folds.pop()
    return oof


def build_features(oof: pd.DataFrame, marksheet: pd.DataFrame) -> pd.DataFrame:
    """The equations' inputs, one row per study of ``oof`` (NaN where a value is missing).

    Units: age in years, PSA in ng/mL, volumes in mL, density in ng/mL². Only age and PSA are
    read from the marksheet (``FeatureSet.PRIMARY``); volume and density are the model's own.
    """
    clin = feature_frame(marksheet.loc[oof.index], FeatureSet.PRIMARY)
    psa = pd.to_numeric(clin["psa"], errors="coerce").clip(lower=LOG_FLOOR)
    volume = oof["gland_volume_ml"].astype(float).clip(lower=VOLUME_FLOOR_ML)
    return pd.DataFrame(
        {
            "lesion_max_prob": oof["lesion_max_prob"].astype(float),
            "lesion_topk_prob": oof["lesion_topk_prob"].astype(float),
            "log1p_lesion_volume": np.log1p(oof["lesion_volume_ml"].astype(float).clip(lower=0)),
            "age": pd.to_numeric(clin["patient_age"], errors="coerce"),
            "log_psa": np.log(psa),
            "log_psad_model": np.log(psa / volume),
            "log_volume_model": np.log(volume),
        },
        index=oof.index,
    )


def cross_fitted_scores(
    x: pd.DataFrame,
    y: npt.NDArray[Any],
    groups: npt.NDArray[Any],
    repeats: int = REPEATS,
    seed: int = SEED,
) -> npt.NDArray[np.float64]:
    """Mean held-out logit per row over repeated patient-grouped stratified K-fold CV.

    No row is ever scored by an equation fitted on its own patient.
    """
    total = np.zeros(len(y), dtype=np.float64)
    for r in range(repeats):
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed + r)
        for tr, te in cv.split(x, y, groups):
            if set(groups[tr]) & set(groups[te]):  # pragma: no cover - guards the splitter
                raise RuntimeError("a patient is on both sides of a split")
            model = make_model().fit(x.iloc[tr], y[tr])
            total[te] += model.decision_function(x.iloc[te])
    return total / repeats


def read_delta(lo: float, hi: float) -> str:
    """Pre-specified reading of the 95 % interval of the primary AUROC difference.

    ``gain`` if the whole interval is above 0, else ``undetermined``. There is no "no gain"
    reading on one fold (see the module docstring).
    """
    return "gain" if lo > 0 and hi > 0 else "undetermined"


def specificity_at_target(y: npt.NDArray[Any], score: npt.NDArray[Any]) -> float:
    """Specificity at the highest threshold with sensitivity >= :data:`TARGET_SENSITIVITY`."""
    t = threshold_at_sensitivity(y, score, TARGET_SENSITIVITY)
    neg = np.asarray(y) == 0
    return float(np.mean(np.asarray(score)[neg] < t))


def describe_subgroup(
    mask: npt.NDArray[np.bool_],
    y: npt.NDArray[Any],
    groups: npt.NDArray[Any],
    scores: dict[str, npt.NDArray[np.float64]],
    rng: np.random.Generator,
    n_boot: int,
) -> dict[str, Any]:
    """AUROCs of :data:`SUBGROUP_RUNGS` and the primary difference inside ``mask``."""
    n_pos = int(y[mask].sum())
    out: dict[str, Any] = {"n_studies": int(mask.sum()), "n_pos": n_pos}
    if min(n_pos, int(mask.sum()) - n_pos) < MIN_PER_CLASS:
        out["skipped"] = f"fewer than {MIN_PER_CLASS} studies of one class"
        return out
    auroc = METRICS["auroc"]
    ys, gs = y[mask], groups[mask]
    out["auroc"] = {
        name: bootstrap_metric(ys, scores[name][mask], gs, auroc, rng, n_boot=n_boot).as_dict()
        for name in SUBGROUP_RUNGS
    }
    a, b = PRIMARY
    out[f"{b}_minus_{a}"] = paired_bootstrap_delta(
        ys, scores[a][mask], scores[b][mask], gs, auroc, rng, n_boot=n_boot
    ).as_dict()
    return out


def check_run(
    oof: pd.DataFrame,
    marksheet: pd.DataFrame,
    rng: np.random.Generator,
    n_boot: int = N_BOOT_DEFAULT,
    repeats: int = REPEATS,
    seed: int = SEED,
) -> dict[str, Any]:
    """Ladder AUROCs and paired differences for one run (aggregates only)."""
    y_ref = labels(marksheet.loc[oof.index]).to_numpy()
    y = oof["y"].to_numpy().astype(int)
    if not np.array_equal(y, y_ref):
        raise ValueError("labels in the out-of-fold file differ from the marksheet")
    groups = np.array([patient_of(k) for k in oof.index])
    feats = build_features(oof, marksheet)
    scores: dict[str, npt.NDArray[np.float64]] = {
        CASE_HEAD: oof["case_logit"].to_numpy().astype(np.float64)
    }
    for rung in LADDER:
        scores[rung.name] = cross_fitted_scores(
            feats[list(rung.features)], y, groups, repeats=repeats, seed=seed
        )
    auroc = METRICS["auroc"]
    out: dict[str, Any] = {
        "fold": oof.attrs.get("fold"),
        "n_studies": len(y),
        "n_patients": len(set(groups)),
        "n_pos": int(y.sum()),
        "n_psa_missing": int(feats["log_psa"].isna().sum()),
        "auroc": {
            name: bootstrap_metric(y, s, groups, auroc, rng, n_boot=n_boot).as_dict()
            for name, s in scores.items()
        },
        "delta_auroc": {},
    }
    for a, b in COMPARISONS:
        d = paired_bootstrap_delta(y, scores[a], scores[b], groups, auroc, rng, n_boot=n_boot)
        out["delta_auroc"][f"{b}_minus_{a}"] = d.as_dict()
    out["primary"] = f"{PRIMARY[1]}_minus_{PRIMARY[0]}"
    primary = out["delta_auroc"][out["primary"]]
    primary["reading"] = read_delta(primary["lo"], primary["hi"])
    a, b = PRIMARY
    out["secondary_descriptive"] = {
        "specificity_at_sensitivity": {
            "target_sensitivity": TARGET_SENSITIVITY,
            **paired_bootstrap_delta(
                y, scores[a], scores[b], groups, specificity_at_target, rng, n_boot=n_boot
            ).as_dict(),
        },
        "histology_verified": describe_subgroup(
            (verification(marksheet.loc[oof.index]) == "histology").to_numpy(),
            y,
            groups,
            scores,
            rng,
            n_boot,
        ),
        "image_equivocal_third": describe_subgroup(
            _middle_third(scores["image"]), y, groups, scores, rng, n_boot
        ),
    }
    return out


def _middle_third(score: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
    """Rows whose score lies between the 1/3 and 2/3 quantiles (inclusive below)."""
    lo, hi = np.quantile(score, [1 / 3, 2 / 3])
    mask: npt.NDArray[np.bool_] = (score >= lo) & (score < hi)
    return mask


def main(argv: list[str] | None = None) -> None:
    """Run the check for each run and write ``fusion_check.json`` into its folder."""
    ap = argparse.ArgumentParser(description="Exploratory fusion check on finished fold runs")
    ap.add_argument("--run-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--marksheet", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=N_BOOT_DEFAULT)
    args = ap.parse_args(argv)

    ms_path = args.marksheet or (
        data_root()
        / load_sources()["picai_labels"]["local_dir"]
        / "clinical_information/marksheet.csv"
    )
    marksheet = load_marksheet(ms_path)
    prov = provenance.collect("fusion_check", SEED, {"n_boot": args.n_boot, "repeats": REPEATS})
    for run_dir in args.run_dir:
        oof = read_oof(run_dir / "oof.csv")
        result = check_run(oof, marksheet, np.random.default_rng(SEED), n_boot=args.n_boot)
        result["exploratory"] = True
        run_name = f"{run_dir.parent.name}/{run_dir.name}"
        result["run"] = run_name
        result["primary_run"] = run_name == PRIMARY_RUN
        result["rule"] = {
            "n_splits": N_SPLITS,
            "repeats": REPEATS,
            "seed": SEED,
            "primary_run": PRIMARY_RUN,
            "ladder": {r.name: list(r.features) for r in LADDER},
        }
        result["provenance"] = {k: prov.get(k) for k in ("git_sha", "git_dirty", "created_utc")}
        (run_dir / "fusion_check.json").write_text(json.dumps(result, indent=2))
        primary = result["delta_auroc"][result["primary"]]
        log.info(
            "fusion check",
            extra=log_fields(
                run=run_name,
                primary_run=result["primary_run"],
                n=result["n_studies"],
                head=round(result["auroc"][CASE_HEAD]["estimate"], 3),
                **{r.name: round(result["auroc"][r.name]["estimate"], 3) for r in LADDER},
                gain=round(primary["delta"], 3),
                gain_lo=round(primary["lo"], 3),
                gain_hi=round(primary["hi"], 3),
                reading=primary["reading"],
            ),
        )


if __name__ == "__main__":
    main()
