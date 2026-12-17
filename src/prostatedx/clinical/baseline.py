"""Clinical-only comparators on development CV (folds 0-3): logistic regressions + PSAD rules.

These are the comparators for the multimodal model (PROJECT_PLAN §2.6) and the GATE 1 sanity
check of the label/split pipeline. They see only clinical marksheet columns allowed for the
clinical comparator (``FeatureSet.CLINICAL_COMPARATOR``: age, PSA, report PSAD, report
volume); the leakage guard enforces this. Fold 4 is never loaded into anything here.

Pre-specified models (no hyperparameter tuning):

* ``lr_psa``: log PSA (+ missing flag).
* ``lr_age_psa``: age, log PSA (+ missing flag): the clinical inputs the primary model gets.
* ``lr_report``: age, log PSA, log report PSAD, log report volume (+ missing flags).

Each pipeline: median imputation with missing indicators (fit on the training folds only)
-> standardization -> L2 logistic regression (``alpha = 1``). Out-of-fold predictions on
each development fold come from a model fitted on the other three.

PSAD rules: "biopsy if report PSAD >= t" for t in {0.10, 0.15, 0.20} ng/mL². A study with
missing PSAD is **referred for biopsy** (conservative: the rule never avoids a biopsy it
cannot compute). The rule is fixed, so it is evaluated on pooled development studies.

Usage: ``make clinical-baseline`` or
``python -m prostatedx.clinical.baseline [--experiment scratch]``
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from prostatedx.data.labels import check_label_consistency
from prostatedx.data.manifests import data_root, load_sources
from prostatedx.data.marksheet import FeatureSet, feature_frame, labels, load_marksheet
from prostatedx.data.splits import CVSplit, cv_splits, dev_study_keys, patient_of
from prostatedx.evaluate.metrics import (
    METRICS,
    calibration_summary,
    cluster_bootstrap_ci,
    rule_operating_point,
)
from prostatedx.utils import provenance
from prostatedx.utils.logging import get_logger, log_fields
from prostatedx.utils.seeding import seed_everything
from prostatedx.utils.test_lock import assert_none_locked

log = get_logger(__name__)

LOG_FLOOR = 1e-2  # clip before log: PSA/PSAD/volume are positive; guards a reported 0
PSAD_THRESHOLDS: tuple[float, ...] = (0.10, 0.15, 0.20)  # ng/mL^2


@dataclass(frozen=True)
class ModelSpec:
    """A pre-specified clinical logistic regression."""

    name: str
    features: tuple[str, ...]


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec("lr_psa", ("log_psa",)),
    ModelSpec("lr_age_psa", ("age", "log_psa")),
    ModelSpec("lr_report", ("age", "log_psa", "log_psad", "log_volume")),
)


def clinical_features(marksheet: pd.DataFrame) -> pd.DataFrame:
    """Model-ready clinical features (NaN where missing), via the leakage guard.

    Columns: ``age`` (years), ``log_psa`` (ln ng/mL), ``log_psad`` (ln ng/mL²),
    ``log_volume`` (ln mL), and raw ``psa`` / ``psad`` (for the PSAD rules and sanity check).
    """
    raw = feature_frame(marksheet, FeatureSet.CLINICAL_COMPARATOR)

    def log_(col: str) -> pd.Series:
        x = pd.to_numeric(raw[col], errors="coerce")
        return pd.Series(np.log(np.clip(x, LOG_FLOOR, None)), index=raw.index)

    return pd.DataFrame(
        {
            "age": pd.to_numeric(raw["patient_age"], errors="coerce"),
            "log_psa": log_("psa"),
            "log_psad": log_("psad"),
            "log_volume": log_("prostate_volume"),
            "psa": pd.to_numeric(raw["psa"], errors="coerce"),
            "psad": pd.to_numeric(raw["psad"], errors="coerce"),
        },
        index=raw.index,
    )


def make_model() -> Pipeline:
    """Median impute (+ missing indicators) -> standardize -> L2 logistic regression."""
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(alpha=1.0, max_iter=1000),
    )


def psad_rule(psad: pd.Series, threshold: float) -> pd.Series:
    """Biopsy (1) if PSAD >= threshold or PSAD is missing; else no biopsy (0)."""
    return ((psad >= threshold) | psad.isna()).astype("int8")


def run_cv(
    feats: pd.DataFrame, y: pd.Series, splits: list[CVSplit], models: tuple[ModelSpec, ...]
) -> pd.DataFrame:
    """Out-of-fold probabilities for every model (one row per development study)."""
    parts = []
    for sp in splits:
        assert_none_locked([*sp.train, *sp.val], "clinical baseline CV")
        tr, va = list(sp.train), list(sp.val)
        out = pd.DataFrame(index=pd.Index(va, name="study_key"))
        out["fold"] = sp.val_fold
        for m in models:
            cols = list(m.features)
            model = make_model().fit(feats.loc[tr, cols], y.loc[tr])
            out[m.name] = model.predict_proba(feats.loc[va, cols])[:, 1]
        parts.append(out)
    oof = pd.concat(parts)
    oof.insert(0, "patient_id", [patient_of(k) for k in oof.index])
    oof.insert(1, "y", y.loc[oof.index].to_numpy())
    oof["psa"] = feats.loc[oof.index, "psa"]
    oof["psad"] = feats.loc[oof.index, "psad"]
    return oof


def single_variable_auroc(score: pd.Series, y: pd.Series) -> tuple[float, int]:
    """AUROC of a raw variable on rows where it is present (``nan`` if undefined)."""
    m = score.notna()
    if m.sum() < 2 or y[m].nunique() < 2:
        return float("nan"), int(m.sum())
    return METRICS["auroc"](y[m].to_numpy(), score[m].to_numpy()), int(m.sum())


def evaluate(oof: pd.DataFrame, rng: np.random.Generator, n_boot: int = 2000) -> dict[str, Any]:
    """Pooled OOF metrics with patient-clustered CIs, per-fold AUROC, PSAD rules, sanity check."""
    y = oof["y"].to_numpy()
    groups = oof["patient_id"].to_numpy()
    res: dict[str, Any] = {"n_studies": len(oof), "n_positive": int(y.sum()), "models": {}}
    for m in MODELS:
        p = oof[m.name].to_numpy()
        entry: dict[str, Any] = {"features": list(m.features)}
        for name, fn in METRICS.items():
            est, lo, hi = cluster_bootstrap_ci(y, p, groups, fn, rng, n_boot=n_boot)
            entry[name] = {"estimate": est, "ci95": [lo, hi]}
        entry["per_fold_auroc"] = {
            f: METRICS["auroc"](g["y"].to_numpy(), g[m.name].to_numpy())
            for f in sorted(oof["fold"].unique().tolist())
            for g in [oof[oof["fold"] == f]]
        }
        entry["calibration"] = calibration_summary(y, p)
        res["models"][m.name] = entry
    psad = oof["psad"]
    res["psad_rules"] = {
        f"psad_ge_{t:.2f}": {
            **rule_operating_point(y, psad_rule(psad, t).to_numpy()),
            "missing_psad_referred": int(psad.isna().sum()),
        }
        for t in PSAD_THRESHOLDS
    }
    res["gate1_sanity"] = gate1_sanity(oof)
    return res


def gate1_sanity(oof: pd.DataFrame) -> dict[str, Any]:
    """Compare CV AUROCs with single-variable AUROCs on the same development rows.

    GATE 1 asks that the clinical-only CV AUROC be consistent with the marksheet profile
    (PROJECT_PLAN §1.2). Pre-specified checks (B reviews; this function does not pass the
    gate by itself):

    * ``lr_psa`` within 0.03 of raw-PSA AUROC (a monotone model of one variable should match
      it up to the missing-PSA rows, which the model scores at the median);
    * ``lr_report`` at least raw-PSAD AUROC - 0.05 (on rows with PSAD; adding inputs should
      not make it much worse) and below 0.90 (higher would suggest leakage).
    """
    y = oof["y"]
    psa_auc, n_psa = single_variable_auroc(oof["psa"], y)
    psad_auc, n_psad = single_variable_auroc(oof["psad"], y)
    has_psad = oof["psad"].notna()
    report_on_psad, _ = single_variable_auroc(oof.loc[has_psad, "lr_report"], y[has_psad])
    lr_psa = METRICS["auroc"](y.to_numpy(), oof["lr_psa"].to_numpy())
    lr_report = METRICS["auroc"](y.to_numpy(), oof["lr_report"].to_numpy())
    checks = {
        "lr_psa_matches_raw_psa": bool(abs(lr_psa - psa_auc) <= 0.03),
        "lr_report_not_worse_than_psad": bool(report_on_psad >= psad_auc - 0.05),
        "lr_report_below_leakage_ceiling": bool(lr_report < 0.90),
    }
    return {
        "raw_psa_auroc": psa_auc,
        "raw_psa_n": n_psa,
        "raw_psad_auroc": psad_auc,
        "raw_psad_n": n_psad,
        "lr_psa_auroc": lr_psa,
        "lr_report_auroc": lr_report,
        "lr_report_auroc_on_psad_rows": report_on_psad,
        "checks": checks,
        "all_pass": all(checks.values()),
    }


def main(argv: list[str] | None = None) -> None:
    """Run the clinical baseline CV and write ``oof.csv``, ``metrics.json``, ``provenance.json``."""
    ap = argparse.ArgumentParser(description="Clinical-only comparators on development CV")
    ap.add_argument("--experiment", default="clinical_baseline")
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--marksheet", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None, help="default: $PROSTATEDX_DATA/runs")
    args = ap.parse_args(argv)

    provenance.require_clean_tree(args.experiment)
    rng = seed_everything(args.seed)
    sources = load_sources()
    ms_path = args.marksheet or (
        data_root() / sources["picai_labels"]["local_dir"] / "clinical_information/marksheet.csv"
    )
    dev_keys = dev_study_keys()
    ms = load_marksheet(ms_path).loc[dev_keys]  # fold 4 rows dropped before anything else
    assert_none_locked(ms.index, "clinical baseline")
    check_label_consistency(ms)

    feats = clinical_features(ms)
    oof = run_cv(feats, labels(ms), list(cv_splits()), MODELS)
    metrics = evaluate(oof, rng, n_boot=args.n_boot)

    prov = provenance.collect(args.experiment, args.seed, {"n_boot": args.n_boot})
    out = provenance.run_dir(args.out or data_root() / "runs", args.experiment, prov["git_sha"])
    oof.to_csv(out / "oof.csv")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "provenance.json").write_text(json.dumps(prov, indent=2))
    log.info(
        "clinical baseline written",
        extra=log_fields(
            out=str(out),
            **{m: round(v["auroc"]["estimate"], 3) for m, v in metrics["models"].items()},
        ),
    )


if __name__ == "__main__":
    main()
