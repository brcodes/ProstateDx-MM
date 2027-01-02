"""Across-folds case equations: what do age, PSA and model PSAD add to the lesion map?

Implements points 3 and 4 of ADR-0015. The across-folds companion of
:mod:`prostatedx.evaluate.fusion_check`, whose within-fold mode is pinned by ADR-0010
amendment 2 and is not changed here. It reads the out-of-fold file (``oof.csv``) of one
image-only run per development fold plus the development rows of the marksheet, on the CPU.
Fold 4 is refused.

**Rule (ADR-0015, ``docs/EVALUATION.md``).** Written on 31 Dec 2026, before any run of folds
1-3 existed and before this tool ran on real data; the within-fold result on fold 0 was known.

* Same inputs, same ladder and same pipeline as ``fusion_check`` (:data:`fusion_check.LADDER`).
* Nested fitting. A fold's studies were scored by a network that never trained on them. The
  equations for fold ``k`` are fitted on those out-of-fold rows of the other three development
  folds and applied to fold ``k``. No study is scored by an equation fitted on its own fold, so
  no patient is on both sides (folds are patient-disjoint; checked). Nothing is tuned and
  nothing is random in the fit. Fold 0 rows come from :data:`fusion_check.PRIMARY_RUN`.
* Headline of every score: the unweighted mean of the AUROCs of folds 1, 2 and 3
  (:data:`HEADLINE_FOLDS`). Fold 0 guided the recipe, so the mean over all four folds is
  secondary. The equations of folds 1-3 are fitted partly on fold 0 rows: "without fold 0"
  refers to the studies scored, not to the fitting. Scores of different folds share no scale,
  so the AUROC over all studies pooled is secondary too.
* Paired differences are differences of those means. Intervals: 95 % percentile bootstrap,
  patients resampled within each fold, one set of resamples shared by every score and
  difference, trained networks and fitted equations held fixed (retraining and refitting
  variation are left out).
* Primary comparison: ``image_clinical_psad`` minus ``image`` on the image-only networks, folds
  1-3. Reading (:func:`read_interval`): whole interval above 0 = ``gain``, whole interval below
  0 = ``lower``, anything else = ``undetermined``. Neither "no gain" nor "no harm" is ever read.
* Secondary, descriptive: all four folds; the learned case head of other runs on the same folds
  and studies (``--compare-run-dir``, the multimodal networks) as ``case_head_compare``; and
  :data:`PSA_FALLBACK`, where a study without PSA gets the ``image`` equation's score instead
  of an imputed PSA (the proposed behaviour of the service).

Residual dependence, stated: the networks of the other folds trained on fold ``k``'s studies,
so the rows an equation is fitted on were produced by networks that saw fold ``k``'s labels.
This is the usual second-order dependence of stacking; it does not put a study's own label
into its own score.

The result is a development-fold result from one training seed per fold. It is written as
``metrics.json`` so that ``make publish-results`` can publish it (aggregates only).

Usage: ``make fusion-nested RUNS="runs/train/<exp>/<run> ..." [COMPARE="..."]`` or
``python -m prostatedx.evaluate.fusion_nested --run-dir <run> <run> ...``
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from prostatedx.clinical.baseline import make_model
from prostatedx.data.manifests import data_root, load_sources
from prostatedx.data.marksheet import labels, load_marksheet
from prostatedx.data.splits import patient_of
from prostatedx.evaluate.bootstrap import N_BOOT_DEFAULT, cluster_resamples, percentile_ci
from prostatedx.evaluate.fusion_check import (
    CASE_HEAD,
    COMPARISONS,
    LADDER,
    PRIMARY,
    PRIMARY_RUN,
    build_features,
    read_oof,
)
from prostatedx.evaluate.metrics import METRICS
from prostatedx.utils import provenance
from prostatedx.utils.logging import get_logger, log_fields

log = get_logger(__name__)

SEED = 20261231
COMPARE_HEAD = "case_head_compare"
#: ``image_clinical_psad`` where PSA is known, ``image`` where it is missing.
PSA_FALLBACK = "image_clinical_psad_psa_fallback"
EXPERIMENT = "fusion_nested"
#: Fold 0 comparator of ADR-0015: the multimodal 40-epoch run.
COMPARE_RUN = "mm_fold0/20261231T035303Z_d1237c1"
SCRATCH = "scratch"
DEV_FOLDS = (0, 1, 2, 3)
#: Folds of the headline (ADR-0015): fold 0 guided the recipe and is scored as secondary only.
HEADLINE_FOLDS = (1, 2, 3)
RESULT_FILE = "metrics.json"

#: fold -> (labels, patient of each row, score name -> scores), rows in one fixed order.
FoldScores = dict[int, tuple[npt.NDArray[Any], npt.NDArray[Any], dict[str, npt.NDArray[Any]]]]


def load_folds(run_dirs: list[Path]) -> dict[int, pd.DataFrame]:
    """One out-of-fold table per development fold; refuses a fold given twice or fewer than two."""
    folds: dict[int, pd.DataFrame] = {}
    for run_dir in run_dirs:
        oof = read_oof(run_dir / "oof.csv")
        fold = int(oof.attrs["fold"])
        if fold in folds:
            raise ValueError(f"fold {fold} was given more than once")
        folds[fold] = oof
    if len(folds) < 2:
        raise ValueError("nested fitting needs runs of at least two folds")
    return dict(sorted(folds.items()))


def nested_scores(
    folds: dict[int, pd.DataFrame],
    marksheet: pd.DataFrame,
    compare: dict[int, pd.DataFrame] | None = None,
    feats: dict[int, pd.DataFrame] | None = None,
) -> FoldScores:
    """Scores of every rung for every fold, each from equations fitted on the other folds.

    ``feats`` replaces the equations' inputs computed from ``folds``, for inputs averaged over
    several networks of a fold (:mod:`prostatedx.evaluate.rescore`).
    """
    for f, oof in folds.items():
        absent = oof.index.difference(marksheet.index)
        if len(absent):
            raise ValueError(f"{len(absent)} studies of fold {f} are not in the marksheet")
        if oof["case_logit"].isna().any():
            raise ValueError(f"the out-of-fold file of fold {f} has an empty case_logit")
    if compare is not None and set(compare) != set(folds):
        raise ValueError("the comparator runs must cover exactly the folds of the main runs")
    if feats is None:
        feats = {f: build_features(oof, marksheet) for f, oof in folds.items()}
    if any(not feats[f].index.equals(oof.index) for f, oof in folds.items()):
        raise ValueError("the equations' inputs and the out-of-fold rows differ in studies")
    ys: dict[int, npt.NDArray[Any]] = {}
    groups: dict[int, npt.NDArray[Any]] = {}
    for f, oof in folds.items():
        y = oof["y"].to_numpy().astype(int)
        if not np.array_equal(y, labels(marksheet.loc[oof.index]).to_numpy()):
            raise ValueError("labels in an out-of-fold file differ from the marksheet")
        ys[f] = y
        groups[f] = np.array([patient_of(k) for k in oof.index])
    out: FoldScores = {}
    for f, oof in folds.items():
        others = [g for g in folds if g != f]
        if set(groups[f]) & {p for g in others for p in groups[g]}:
            raise ValueError("a patient appears in more than one fold")
        x_train = pd.concat([feats[g] for g in others])
        y_train = np.concatenate([ys[g] for g in others])
        scores: dict[str, npt.NDArray[Any]] = {
            CASE_HEAD: oof["case_logit"].to_numpy().astype(np.float64)
        }
        for rung in LADDER:
            cols = list(rung.features)
            model = make_model().fit(x_train[cols], y_train)
            scores[rung.name] = model.decision_function(feats[f][cols])
        no_psa = feats[f]["log_psa"].isna().to_numpy()
        scores[PSA_FALLBACK] = np.where(no_psa, scores[PRIMARY[0]], scores[PRIMARY[1]])
        if compare is not None:
            other = compare[f]
            if set(other.index) != set(oof.index):
                raise ValueError(f"the comparator run of fold {f} has other studies")
            if not np.array_equal(other.loc[oof.index, "y"].to_numpy().astype(int), ys[f]):
                raise ValueError(f"the comparator run of fold {f} has other labels")
            scores[COMPARE_HEAD] = other.loc[oof.index, "case_logit"].to_numpy().astype(np.float64)
        out[f] = (ys[f], groups[f], scores)
    return out


def read_interval(lo: float, hi: float) -> str:
    """ADR-0015 wording: ``gain`` above 0, ``lower`` below 0, otherwise ``undetermined``."""
    if np.isfinite(lo) and lo > 0:
        return "gain"
    if np.isfinite(hi) and hi < 0:
        return "lower"
    return "undetermined"


def fold_aurocs(
    data: FoldScores, rng: np.random.Generator, n_boot: int
) -> tuple[dict[str, npt.NDArray[np.float64]], dict[str, npt.NDArray[np.float64]]]:
    """Per-fold AUROC of every score: observed (folds,) and bootstrap (n_boot, folds).

    One set of patient resamples per fold is drawn and used for every score, so all scores and
    differences are paired and no interval depends on which other scores are present. A
    replicate of a fold with one class only is NaN.
    """
    auroc = METRICS["auroc"]
    names = list(next(iter(data.values()))[2])
    point = {n: np.array([auroc(y, s[n]) for y, _, s in data.values()]) for n in names}
    boot = {n: np.full((n_boot, len(data)), np.nan) for n in names}
    for j, (y, groups, scores) in enumerate(data.values()):
        for b, idx in enumerate(cluster_resamples(groups, rng, n_boot)):
            if np.unique(y[idx]).size < 2:
                continue
            for n in names:
                boot[n][b, j] = auroc(y[idx], scores[n][idx])
    return point, boot


def _interval(values: npt.NDArray[np.float64]) -> dict[str, Any]:
    used = values[np.isfinite(values)]
    lo, hi = percentile_ci(used.tolist())
    return {"lo": lo, "hi": hi, "n_boot": len(values), "n_used": len(used)}


def _block(
    data: FoldScores,
    point: dict[str, npt.NDArray[np.float64]],
    boot: dict[str, npt.NDArray[np.float64]],
    use: list[int],
) -> dict[str, Any]:
    """Mean-of-folds AUROCs and paired differences over the folds in ``use``."""
    folds = list(data)
    cols = [folds.index(f) for f in use]
    out: dict[str, Any] = {"folds": use, "auroc": {}, "delta_auroc": {}}
    for n in point:
        out["auroc"][n] = {
            "mean_of_folds": float(point[n][cols].mean()),
            **_interval(boot[n][:, cols].mean(axis=1)),
        }
    pairs = [*COMPARISONS, (PRIMARY[1], PSA_FALLBACK), (PRIMARY[0], PSA_FALLBACK)]
    if COMPARE_HEAD in point:
        pairs += [(PRIMARY[0], COMPARE_HEAD), (PRIMARY[1], COMPARE_HEAD)]
    for a, b in pairs:
        out["delta_auroc"][f"{b}_minus_{a}"] = {
            "delta": float((point[b][cols] - point[a][cols]).mean()),
            **_interval((boot[b][:, cols] - boot[a][:, cols]).mean(axis=1)),
        }
    return out


def summarize(
    data: FoldScores,
    rng: np.random.Generator,
    n_boot: int = N_BOOT_DEFAULT,
    headline_folds: tuple[int, ...] = HEADLINE_FOLDS,
) -> dict[str, Any]:
    """Headline (``headline_folds``), all folds, per-fold and pooled AUROCs (aggregates only)."""
    auroc = METRICS["auroc"]
    use = [f for f in data if f in headline_folds]
    if not use:
        raise ValueError("none of the headline folds was given")
    point, boot = fold_aurocs(data, rng, n_boot)
    y_all = np.concatenate([y for y, _, _ in data.values()])
    headline = _block(data, point, boot, use)
    primary = f"{PRIMARY[1]}_minus_{PRIMARY[0]}"
    delta = headline["delta_auroc"][primary]
    delta["reading"] = read_interval(delta["lo"], delta["hi"])
    return {
        "status": "development folds, one training seed per fold; not a test result",
        "primary": primary,
        "headline": headline,
        "all_folds_secondary": _block(data, point, boot, list(data)),
        "per_fold": {
            str(f): {
                "n_studies": len(y),
                "n_pos": int(y.sum()),
                "n_patients": int(np.unique(g).size),
                "auroc": {n: float(point[n][j]) for n in point},
            }
            for j, (f, (y, g, _)) in enumerate(data.items())
        },
        "pooled_auroc_secondary": {
            n: auroc(y_all, np.concatenate([s[n] for _, _, s in data.values()])) for n in point
        },
    }


def describe_run(run_dir: Path) -> dict[str, Any]:
    """Name, input hash and training facts of one run (from its ``provenance.json``)."""
    out: dict[str, Any] = {
        "run": f"{run_dir.parent.name}/{run_dir.name}",
        "oof_sha256": hashlib.sha256((run_dir / "oof.csv").read_bytes()).hexdigest(),
    }
    prov_path = run_dir / "provenance.json"
    if prov_path.is_file():
        prov = json.loads(prov_path.read_text())
        model = prov.get("config", {}).get("model", {})
        out |= {
            "git_sha": prov.get("git_sha"),
            "git_dirty": prov.get("git_dirty"),
            "seed": prov.get("seed"),
            "clinical_inputs": model.get("clinical"),
        }
    return out


def check_official(runs: list[dict[str, Any]], folds: dict[int, pd.DataFrame]) -> None:
    """ADR-0015 conditions of an official result (skipped for ``--experiment scratch``)."""
    if tuple(folds) != DEV_FOLDS:
        raise ValueError(f"an official result needs one run for each of folds {DEV_FOLDS}")
    if PRIMARY_RUN not in [r["run"] for r in runs]:
        raise ValueError(f"fold 0 rows must come from {PRIMARY_RUN} (ADR-0015)")
    for r in runs:
        if r.get("clinical_inputs") is not False:
            raise ValueError(f"{r['run']} is not recorded as an image-only network")
        if r.get("git_dirty") is not False:
            raise ValueError(f"{r['run']} was not trained from a clean tree")


def check_official_compare(runs: list[dict[str, Any]]) -> None:
    """The comparator is the multimodal network's learned head, traceable like the main runs."""
    if COMPARE_RUN not in [r["run"] for r in runs]:
        raise ValueError(f"the fold 0 comparator must be {COMPARE_RUN} (ADR-0015)")
    for r in runs:
        if r.get("clinical_inputs") is not True:
            raise ValueError(f"{r['run']} is not recorded as a multimodal network")
        if r.get("git_dirty") is not False:
            raise ValueError(f"{r['run']} was not trained from a clean tree")


def main(argv: list[str] | None = None) -> None:
    """Run the across-folds check and write ``metrics.json`` into a new run folder."""
    ap = argparse.ArgumentParser(description="Across-folds case equations on finished fold runs")
    ap.add_argument("--run-dir", type=Path, nargs="+", required=True, help="one run per fold")
    ap.add_argument("--compare-run-dir", type=Path, nargs="*", default=[])
    ap.add_argument("--marksheet", type=Path, default=None)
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
    compare_runs = [describe_run(p) for p in args.compare_run_dir]
    if args.experiment != SCRATCH:
        check_official(runs, folds)
        if compare_runs:
            check_official_compare(compare_runs)
    compare = load_folds(args.compare_run_dir) if args.compare_run_dir else None
    result = summarize(
        nested_scores(folds, marksheet, compare), np.random.default_rng(SEED), args.n_boot
    )
    for f, oof in folds.items():
        no_psa = build_features(oof, marksheet)["log_psa"].isna()
        result["per_fold"][str(f)]["n_psa_missing"] = int(no_psa.sum())
    result["runs"] = runs
    result["compare_runs"] = compare_runs
    result["rule"] = {
        "adr": "docs/adr/0015-image-only-network-and-case-equations.md",
        "seed": SEED,
        "headline_folds": list(HEADLINE_FOLDS),
        "ladder": {r.name: list(r.features) for r in LADDER},
    }
    prov = provenance.collect(args.experiment, SEED, {"n_boot": args.n_boot})
    out = provenance.run_dir(args.out or data_root() / "runs", args.experiment, prov["git_sha"])
    (out / RESULT_FILE).write_text(json.dumps(result, indent=2))
    (out / "provenance.json").write_text(json.dumps(prov, indent=2))
    delta = result["headline"]["delta_auroc"][result["primary"]]
    log.info(
        "fusion nested",
        extra=log_fields(
            out=str(out),
            headline_folds=result["headline"]["folds"],
            **{n: round(v["mean_of_folds"], 3) for n, v in result["headline"]["auroc"].items()},
            gain=round(delta["delta"], 3),
            gain_lo=round(delta["lo"], 3),
            gain_hi=round(delta["hi"], 3),
            reading=delta["reading"],
        ),
    )


if __name__ == "__main__":
    main()
