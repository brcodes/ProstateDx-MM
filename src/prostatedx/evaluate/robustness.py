"""Robustness of the development result: input error, cut-off transfer, subgroups, misses.

Descriptive companion of :mod:`prostatedx.evaluate.fusion_nested` (ADR-0015) for the two main
case scores, the ``image`` and ``image_clinical_psad`` equations on the image-only networks. It
reads the out-of-fold files of one image-only run per development fold and the development rows
of the marksheet, on the CPU. Fold 4 is refused. Nothing here carries a reading or a claim.

**Rule, written on 2 Jan 2027 before this tool ran on real data** (``docs/EVALUATION.md``). The
across-folds result (``docs/RESULTS.md`` R4) was known; none of the numbers below were.

* Equations: fitted for fold ``k`` on the out-of-fold rows of the other three development
  folds, exactly as in ``fusion_nested``. Results are the unweighted mean over folds 1, 2 and 3.
* Cut-off: for each fold and score, the highest threshold with at least 90 % sensitivity
  **on the fitting rows** (:data:`TARGET_SENSITIVITY`). It is then applied to the held-out fold,
  the way a frozen cut-off would be used. The fitting rows are in-sample for the equation,
  which has at most ten coefficients.
* Check 1, cut-off transfer: sensitivity and specificity of both scores on the held-out folds
  at that cut-off, with a 95 % patient bootstrap within folds (cut-offs held fixed).
* Check 2, systematic input error: PSA, or the model's gland volume, multiplied by each factor
  of :data:`FACTORS` for every study, equations and cut-offs unchanged. A common factor shifts
  every score by the same amount, so the AUROC cannot change; reported are sensitivity,
  specificity and the share of studies whose call flips.
* Check 3, random input error: each study's PSA, or volume, multiplied by its own log-normal
  factor (standard deviation of the log in :data:`NOISE_SD`, median 1), :data:`NOISE_DRAWS`
  seeded draws. Reported: mean and 2.5-97.5 percentile range of the AUROC change and of the
  share of flipped calls.
* Check 4, subgroups: AUROC of both scores and their difference in strata by center, label
  verification, PSA band, age band, model gland volume band and, when a QC table is given, each
  preprocessing warning. A stratum counts in a fold only with at least
  :data:`MIN_PER_CLASS` studies of each class there; the mean is over the folds that count.
  No intervals: these are small and many, and are read as a pattern, not one by one.
* Check 5, missed cancers: positives below the cut-off of the ``image`` score, by ISUP grade
  group, with medians of PSA, model volume and the lesion map's highest probability, next to
  the positives it calls, and how many of the misses the multimodal score calls.

Marksheet columns that must never be model inputs (``center``, ``histopath_type``,
``case_ISUP``) are used here only to form strata of finished predictions (hard rule 4 concerns
features; PI-RADS is not used at all). Only counts and summary statistics are written.

Usage: ``make robustness RUNS="runs/train/<exp>/<run> ..."``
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

from prostatedx.clinical.baseline import make_model
from prostatedx.data.labels import verification
from prostatedx.data.manifests import data_root, load_sources
from prostatedx.data.marksheet import labels, load_marksheet
from prostatedx.data.splits import patient_of
from prostatedx.evaluate.bootstrap import N_BOOT_DEFAULT, cluster_resamples, percentile_ci
from prostatedx.evaluate.fusion_check import LADDER, PRIMARY, build_features
from prostatedx.evaluate.fusion_nested import (
    HEADLINE_FOLDS,
    SCRATCH,
    check_official,
    describe_run,
    load_folds,
)
from prostatedx.evaluate.metrics import METRICS
from prostatedx.evaluate.operating_points import threshold_at_sensitivity
from prostatedx.evaluate.subgroups import AGE_EDGES, PSA_EDGES, VOLUME_EDGES, band
from prostatedx.utils import provenance
from prostatedx.utils.logging import get_logger, log_fields

log = get_logger(__name__)

SEED = 20270102
EXPERIMENT = "robustness"
RESULT_FILE = "metrics.json"
TARGET_SENSITIVITY = 0.90
FACTORS = (0.8, 0.9, 1.1, 1.2)
NOISE_SD = (0.1, 0.2)
NOISE_DRAWS = 200
MIN_PER_CLASS = 10
SCORES = PRIMARY  # ("image", "image_clinical_psad")
INPUTS = ("psa", "volume")
ISUP_GROUPS = (2, 3, 4, 5)


@dataclass(frozen=True)
class FoldFit:
    """One held-out fold with the equations and cut-offs fitted on the other folds."""

    y: npt.NDArray[np.int_]
    groups: npt.NDArray[Any]
    feats: pd.DataFrame
    models: dict[str, Any]
    thresholds: dict[str, float]

    def score(self, name: str, feats: pd.DataFrame | None = None) -> npt.NDArray[np.float64]:
        """Scores of equation ``name`` on this fold's studies (or on changed inputs)."""
        cols = list(next(r.features for r in LADDER if r.name == name))
        x = self.feats if feats is None else feats
        return np.asarray(self.models[name].decision_function(x[cols]), dtype=np.float64)


def fit_folds(folds: dict[int, pd.DataFrame], marksheet: pd.DataFrame) -> dict[int, FoldFit]:
    """Equations and 90 %-sensitivity cut-offs for each fold, from the other folds only."""
    for f, oof in folds.items():
        absent = oof.index.difference(marksheet.index)
        if len(absent):
            raise ValueError(f"{len(absent)} studies of fold {f} are not in the marksheet")
    feats = {f: build_features(oof, marksheet) for f, oof in folds.items()}
    ys = {f: oof["y"].to_numpy().astype(int) for f, oof in folds.items()}
    for f, oof in folds.items():
        if not np.array_equal(ys[f], labels(marksheet.loc[oof.index]).to_numpy()):
            raise ValueError("labels in an out-of-fold file differ from the marksheet")
    groups = {f: np.array([patient_of(k) for k in oof.index]) for f, oof in folds.items()}
    out: dict[int, FoldFit] = {}
    for f in folds:
        others = [g for g in folds if g != f]
        if set(groups[f]) & {p for g in others for p in groups[g]}:
            raise ValueError("a patient appears in more than one fold")
        x_train = pd.concat([feats[g] for g in others])
        y_train = np.concatenate([ys[g] for g in others])
        models: dict[str, Any] = {}
        thresholds: dict[str, float] = {}
        for rung in LADDER:
            if rung.name not in SCORES:
                continue
            cols = list(rung.features)
            models[rung.name] = make_model().fit(x_train[cols], y_train)
            fitted = models[rung.name].decision_function(x_train[cols])
            thresholds[rung.name] = threshold_at_sensitivity(y_train, fitted, TARGET_SENSITIVITY)
        out[f] = FoldFit(ys[f], groups[f], feats[f], models, thresholds)
    return out


def scale_input(
    feats: pd.DataFrame, which: str, factor: float | npt.NDArray[np.float64]
) -> pd.DataFrame:
    """Inputs as if PSA (ng/mL) or the model's gland volume (mL) were ``factor`` times larger.

    Density is PSA / volume, so its log moves with PSA and against volume. Missing PSA stays
    missing.
    """
    shift = np.log(factor)
    out = feats.copy()
    if which == "psa":
        out["log_psa"] = out["log_psa"] + shift
        out["log_psad_model"] = out["log_psad_model"] + shift
    elif which == "volume":
        out["log_volume_model"] = out["log_volume_model"] + shift
        out["log_psad_model"] = out["log_psad_model"] - shift
    else:
        raise ValueError(f"unknown input {which!r}")
    return out


def _rates(y: npt.NDArray[np.int_], called: npt.NDArray[np.bool_]) -> tuple[float, float]:
    """Sensitivity and specificity of the calls (NaN without that class)."""
    pos, neg = y == 1, y == 0
    sens = float(called[pos].mean()) if pos.any() else float("nan")
    spec = float((~called[neg]).mean()) if neg.any() else float("nan")
    return sens, spec


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def cutoff_transfer(
    fits: dict[int, FoldFit], rng: np.random.Generator, n_boot: int
) -> dict[str, Any]:
    """Check 1: sensitivity and specificity on held-out folds at the transferred cut-offs."""
    draws = {f: list(cluster_resamples(fit.groups, rng, n_boot)) for f, fit in fits.items()}
    out: dict[str, Any] = {}
    for name in SCORES:
        called = {f: fit.score(name) >= fit.thresholds[name] for f, fit in fits.items()}
        per_fold = {f: _rates(fit.y, called[f]) for f, fit in fits.items()}
        boot = np.array(
            [
                np.nanmean([_rates(fits[f].y[d[b]], called[f][d[b]]) for f, d in draws.items()], 0)
                for b in range(n_boot)
            ]
        ).reshape(n_boot, 2)
        entry: dict[str, Any] = {"per_fold": {}}
        for j, key in enumerate(("sensitivity", "specificity")):
            lo, hi = percentile_ci(boot[:, j][np.isfinite(boot[:, j])].tolist())
            entry[key] = {"mean_of_folds": _mean([r[j] for r in per_fold.values()]), "lo": lo}
            entry[key]["hi"] = hi
        for f, (sens, spec) in per_fold.items():
            entry["per_fold"][str(f)] = {"sensitivity": sens, "specificity": spec}
        out[name] = entry
    return out


def _effect(fits: dict[int, FoldFit], changed: dict[int, pd.DataFrame]) -> dict[str, float]:
    """Mean over folds of the multimodal score's AUROC change, rates and flipped calls."""
    name = PRIMARY[1]
    auroc = METRICS["auroc"]
    d_auc, sens, spec, flips = [], [], [], []
    for f, fit in fits.items():
        base, new = fit.score(name), fit.score(name, changed[f])
        d_auc.append(auroc(fit.y, new) - auroc(fit.y, base))
        s, p = _rates(fit.y, new >= fit.thresholds[name])
        sens.append(s)
        spec.append(p)
        flips.append(
            float(((new >= fit.thresholds[name]) != (base >= fit.thresholds[name])).mean())
        )
    return {
        "delta_auroc": _mean(d_auc),
        "sensitivity": _mean(sens),
        "specificity": _mean(spec),
        "share_of_calls_flipped": _mean(flips),
    }


def systematic_error(fits: dict[int, FoldFit]) -> dict[str, Any]:
    """Check 2: every study's PSA or volume off by the same factor."""
    return {
        which: {
            str(factor): _effect(
                fits, {f: scale_input(fit.feats, which, factor) for f, fit in fits.items()}
            )
            for factor in FACTORS
        }
        for which in INPUTS
    }


def random_error(fits: dict[int, FoldFit], rng: np.random.Generator) -> dict[str, Any]:
    """Check 3: each study's PSA or volume off by its own log-normal factor."""
    out: dict[str, Any] = {}
    for which in INPUTS:
        out[which] = {}
        for sd in NOISE_SD:
            runs = [
                _effect(
                    fits,
                    {
                        f: scale_input(fit.feats, which, np.exp(rng.normal(0.0, sd, len(fit.y))))
                        for f, fit in fits.items()
                    },
                )
                for _ in range(NOISE_DRAWS)
            ]
            summary: dict[str, Any] = {"draws": NOISE_DRAWS}
            for key in runs[0]:
                values = np.array([r[key] for r in runs])
                lo, hi = np.quantile(values, [0.025, 0.975])
                summary[key] = {"mean": float(values.mean()), "lo": float(lo), "hi": float(hi)}
            out[which][str(sd)] = summary
    return out


def strata_table(
    folds: dict[int, pd.DataFrame], marksheet: pd.DataFrame, qc: pd.DataFrame | None = None
) -> pd.DataFrame:
    """One column of stratum labels per grouping, indexed by study (stratification only)."""
    keys = pd.Index([k for oof in folds.values() for k in oof.index])
    ms = marksheet.loc[keys]
    volume = pd.concat([oof["gland_volume_ml"] for oof in folds.values()]).astype(float)
    table = pd.DataFrame(
        {
            "center": ms["center"].astype(str),
            "verification": verification(ms),
            "psa_band": band(pd.to_numeric(ms["psa"], errors="coerce"), PSA_EDGES, "ng/mL"),
            "age_band": band(pd.to_numeric(ms["patient_age"], errors="coerce"), AGE_EDGES, "y"),
            "model_volume_band": band(volume, VOLUME_EDGES, "mL"),
        },
        index=keys,
    )
    if qc is not None:
        absent = keys.difference(qc.index)
        if len(absent):
            raise ValueError(f"{len(absent)} studies are not in the QC table")
        warnings = qc.loc[keys, "warnings"].fillna("").astype(str).str.split(";")
        for code in sorted({w for ws in warnings for w in ws if w}):
            flagged = warnings.map(lambda ws, code=code: code in ws)
            table[f"qc_{code}"] = flagged.map({True: "yes", False: "no"})
    return table


def subgroups(fits: dict[int, FoldFit], strata: pd.DataFrame) -> dict[str, Any]:
    """Check 4: AUROC of both scores per stratum, mean over the folds where it counts."""
    auroc = METRICS["auroc"]
    out: dict[str, Any] = {}
    for by in strata.columns:
        out[by] = {}
        for level in sorted(strata[by].dropna().astype(str).unique()):
            n = n_pos = 0
            per_score: dict[str, list[float]] = {name: [] for name in SCORES}
            for fit in fits.values():
                mask = (strata.loc[fit.feats.index, by].astype(str) == level).to_numpy()
                y = fit.y[mask]
                n += int(mask.sum())
                n_pos += int(y.sum())
                if min(int(y.sum()), int((1 - y).sum())) < MIN_PER_CLASS:
                    continue
                for name in SCORES:
                    per_score[name].append(auroc(y, fit.score(name)[mask]))
            entry: dict[str, Any] = {
                "n": n,
                "n_pos": n_pos,
                "folds_counted": len(per_score[SCORES[0]]),
            }
            for name in SCORES:
                entry[name] = _mean(per_score[name])
            entry["difference"] = entry[SCORES[1]] - entry[SCORES[0]]
            out[by][level] = entry
    return out


def _medians(feats: pd.DataFrame) -> dict[str, float]:
    if feats.empty:
        return {
            "psa_ng_ml": float("nan"),
            "model_volume_ml": float("nan"),
            "lesion_max_prob": float("nan"),
        }
    return {
        "psa_ng_ml": float(np.exp(feats["log_psa"].median())),
        "model_volume_ml": float(np.exp(feats["log_volume_model"].median())),
        "lesion_max_prob": float(feats["lesion_max_prob"].median()),
    }


def missed_cancers(fits: dict[int, FoldFit], marksheet: pd.DataFrame) -> dict[str, Any]:
    """Check 5: positives the image score calls negative at its cut-off (counts and medians)."""
    rows = []
    for fit in fits.values():
        pos = fit.y == 1
        frame = fit.feats.loc[pos].copy()
        frame["missed"] = (fit.score(SCORES[0]) < fit.thresholds[SCORES[0]])[pos]
        frame["called_by_multimodal"] = (fit.score(SCORES[1]) >= fit.thresholds[SCORES[1]])[pos]
        frame["isup"] = pd.to_numeric(marksheet.loc[frame.index, "case_ISUP"], errors="coerce")
        rows.append(frame)
    allpos = pd.concat(rows)
    missed, called = allpos[allpos["missed"]], allpos[~allpos["missed"]]
    return {
        "positives": len(allpos),
        "missed_by_image": len(missed),
        "of_those_called_by_multimodal": int(missed["called_by_multimodal"].sum()),
        "called_by_image_but_missed_by_multimodal": int((~called["called_by_multimodal"]).sum()),
        "by_isup": {
            str(g): {
                "positives": int((allpos["isup"] == g).sum()),
                "missed_by_image": int((missed["isup"] == g).sum()),
            }
            for g in ISUP_GROUPS
        },
        "medians_missed": _medians(missed),
        "medians_called": _medians(called),
    }


def analyse(
    folds: dict[int, pd.DataFrame],
    marksheet: pd.DataFrame,
    qc: pd.DataFrame | None = None,
    n_boot: int = N_BOOT_DEFAULT,
    seed: int = SEED,
) -> dict[str, Any]:
    """All five checks on the headline folds (aggregates only)."""
    fits = {f: fit for f, fit in fit_folds(folds, marksheet).items() if f in HEADLINE_FOLDS}
    if not fits:
        raise ValueError("none of the headline folds was given")
    rng = np.random.default_rng(seed)
    scored = {f: folds[f] for f in fits}
    return {
        "status": "development folds, one training seed per fold; descriptive, no claims",
        "folds": list(fits),
        "n_studies": int(sum(len(fit.y) for fit in fits.values())),
        "n_pos": int(sum(fit.y.sum() for fit in fits.values())),
        "cutoff_transfer": cutoff_transfer(fits, rng, n_boot),
        "systematic_input_error": systematic_error(fits),
        "random_input_error": random_error(fits, rng),
        "subgroups": subgroups(fits, strata_table(scored, marksheet, qc)),
        "missed_cancers": missed_cancers(fits, marksheet),
    }


def read_qc_table(path: Path) -> pd.DataFrame:
    """The preprocessing QC table indexed by study key (warning codes only are used)."""
    qc = pd.read_csv(path, dtype=str).set_index("study_key")
    if "warnings" not in qc.columns:
        raise ValueError(f"{path.name} has no warnings column")
    return qc


def main(argv: list[str] | None = None) -> None:
    """Run the robustness checks and write ``metrics.json`` into a new run folder."""
    ap = argparse.ArgumentParser(description="Robustness checks on finished fold runs")
    ap.add_argument("--run-dir", type=Path, nargs="+", required=True, help="one run per fold")
    ap.add_argument("--marksheet", type=Path, default=None)
    ap.add_argument("--qc-table", type=Path, default=None, help="preprocessing qc_table.csv")
    ap.add_argument("--n-boot", type=int, default=N_BOOT_DEFAULT)
    ap.add_argument("--experiment", default=EXPERIMENT, help="'scratch' allows a dirty tree")
    ap.add_argument("--out", type=Path, default=None, help="default: $PROSTATEDX_DATA/runs")
    args = ap.parse_args(argv)

    provenance.require_clean_tree(args.experiment)
    ms_path = args.marksheet or (
        data_root()
        / load_sources()["picai_labels"]["local_dir"]
        / "clinical_information/marksheet.csv"
    )
    marksheet = load_marksheet(ms_path)
    folds = load_folds(args.run_dir)
    runs = [describe_run(p) for p in args.run_dir]
    if args.experiment != SCRATCH:
        check_official(runs, folds)
    qc = read_qc_table(args.qc_table) if args.qc_table else None
    result = analyse(folds, marksheet, qc, args.n_boot)
    result["runs"] = runs
    result["rule"] = {
        "seed": SEED,
        "target_sensitivity": TARGET_SENSITIVITY,
        "factors": list(FACTORS),
        "noise_sd": list(NOISE_SD),
        "noise_draws": NOISE_DRAWS,
        "min_per_class": MIN_PER_CLASS,
        "qc_table": bool(args.qc_table),
    }
    prov = provenance.collect(args.experiment, SEED, {"n_boot": args.n_boot})
    out = provenance.run_dir(args.out or data_root() / "runs", args.experiment, prov["git_sha"])
    (out / RESULT_FILE).write_text(json.dumps(result, indent=2))
    (out / "provenance.json").write_text(json.dumps(prov, indent=2))
    transfer = result["cutoff_transfer"]
    log.info(
        "robustness",
        extra=log_fields(
            out=str(out),
            folds=result["folds"],
            **{
                f"{name}_{key}": round(transfer[name][key]["mean_of_folds"], 3)
                for name in SCORES
                for key in ("sensitivity", "specificity")
            },
            missed_by_image=result["missed_cancers"]["missed_by_image"],
            positives=result["missed_cancers"]["positives"],
        ),
    )


if __name__ == "__main__":
    main()
