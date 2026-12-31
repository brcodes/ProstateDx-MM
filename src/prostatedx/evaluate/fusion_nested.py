"""Across-folds case equations: what do age, PSA and model PSAD add to the lesion map?

The across-folds companion of :mod:`prostatedx.evaluate.fusion_check` (whose within-fold mode
is pinned by ADR-0010 amendment 2 and is not changed here). It reads the out-of-fold file
(``oof.csv``) of one trained run per development fold plus the development rows of the
marksheet, on the CPU. Fold 4 is refused.

**Rule, fixed before the first run on real data (31 Dec 2026, ``docs/EVALUATION.md``).**

* Same inputs, same ladder and same pipeline as ``fusion_check`` (:data:`fusion_check.LADDER`).
* Nested fitting. A fold's studies were scored by a network that never trained on them. The
  equations for fold ``k`` are fitted on those out-of-fold rows of all *other* given folds and
  applied to fold ``k``. No study is scored by an equation fitted on its own fold, so no patient
  is on both sides (folds are patient-disjoint; checked). Nothing is tuned and nothing is random
  in the fit.
* Headline of every score: the mean of the per-fold AUROCs. Scores of different folds come from
  different networks and equations and share no scale, so the AUROC over all studies pooled is
  reported as secondary only.
* Paired differences (:data:`fusion_check.COMPARISONS`) are differences of those headline
  means. Intervals: 95 % percentile bootstrap that resamples patients within each fold, with
  the scores held fixed; it leaves out refitting and retraining variation.
* Primary comparison: ``image_clinical_psad`` minus ``image`` on the image-only networks.
  Reading (:func:`fusion_check.read_delta`): whole interval above 0 = ``gain``, anything else =
  ``undetermined``. A non-inferiority margin, if any, is set in the SAP, not here.
* Optional comparator: the learned case head of other runs on the same folds and studies
  (``--compare-run-dir``, e.g. the multimodal networks), as ``case_head_compare``.
* Without fold 0. Fold 0 guided the recipe. Give only the runs of folds 1-3 to obtain results in
  which fold 0 neither is scored nor helps to fit an equation. When all four folds are given,
  fold 0 rows help to fit the equations of folds 1-3.

Residual dependence, stated: the networks of the other folds trained on fold ``k``'s studies,
so the rows an equation is fitted on were produced by networks that saw fold ``k``'s labels.
This is the usual second-order dependence of stacking; it does not put a study's own label
into its own score.

Usage: ``make fusion-nested RUNS="runs/train/<exp>/<run> ..." [COMPARE="..."]`` or
``python -m prostatedx.evaluate.fusion_nested --run-dir <run> <run> ...``
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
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
    build_features,
    read_delta,
    read_oof,
)
from prostatedx.evaluate.metrics import METRICS
from prostatedx.utils import provenance
from prostatedx.utils.logging import get_logger, log_fields

log = get_logger(__name__)

SEED = 20261231
COMPARE_HEAD = "case_head_compare"
EXPERIMENT = "fusion_nested"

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
) -> FoldScores:
    """Scores of every rung for every fold, each from equations fitted on the other folds."""
    feats = {f: build_features(oof, marksheet) for f, oof in folds.items()}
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
        if compare is not None:
            other = compare.get(f)
            if other is None or set(other.index) != set(oof.index):
                raise ValueError(f"the comparator run of fold {f} is missing or has other studies")
            scores[COMPARE_HEAD] = other.loc[oof.index, "case_logit"].to_numpy().astype(np.float64)
        out[f] = (ys[f], groups[f], scores)
    return out


def mean_fold_auroc(data: FoldScores, name: str, rows: dict[int, npt.NDArray[np.intp]]) -> float:
    """Mean over folds of the AUROC of score ``name`` on the given rows (NaN if undefined)."""
    auroc = METRICS["auroc"]
    values = []
    for f, (y, _, scores) in data.items():
        idx = rows[f]
        if np.unique(y[idx]).size < 2:
            return float("nan")
        values.append(auroc(y[idx], scores[name][idx]))
    return float(np.mean(values))


def stratified_bootstrap(
    data: FoldScores,
    stat: Callable[[dict[int, npt.NDArray[np.intp]]], float],
    rng: np.random.Generator,
    n_boot: int,
) -> tuple[float, float, int]:
    """95 % percentile interval of ``stat`` over resamples of patients within each fold."""
    per_fold = [cluster_resamples(g, rng, n_boot) for _, g, _ in data.values()]
    values: list[float] = []
    for draws in zip(*per_fold, strict=True):
        v = stat(dict(zip(data, draws, strict=True)))
        if np.isfinite(v):
            values.append(v)
    lo, hi = percentile_ci(values)
    return lo, hi, len(values)


def summarize(
    data: FoldScores, rng: np.random.Generator, n_boot: int = N_BOOT_DEFAULT
) -> dict[str, Any]:
    """Per-fold, mean-of-folds and pooled AUROCs plus the paired differences (aggregates only)."""
    auroc = METRICS["auroc"]
    full = {f: np.arange(len(y)) for f, (y, _, _) in data.items()}
    names = list(next(iter(data.values()))[2])
    y_all = np.concatenate([y for y, _, _ in data.values()])
    out: dict[str, Any] = {
        "folds": list(data),
        "n_studies": {str(f): len(y) for f, (y, _, _) in data.items()},
        "n_pos": {str(f): int(y.sum()) for f, (y, _, _) in data.items()},
        "auroc": {},
        "delta_auroc": {},
    }
    for name in names:

        def mean_auroc(rows: dict[int, npt.NDArray[np.intp]], name: str = name) -> float:
            return mean_fold_auroc(data, name, rows)

        lo, hi, used = stratified_bootstrap(data, mean_auroc, rng, n_boot)
        out["auroc"][name] = {
            "mean_of_folds": mean_fold_auroc(data, name, full),
            "lo": lo,
            "hi": hi,
            "n_boot": n_boot,
            "n_used": used,
            "per_fold": {str(f): auroc(y, s[name]) for f, (y, _, s) in data.items()},
            "pooled_secondary": auroc(
                y_all, np.concatenate([s[name] for _, _, s in data.values()])
            ),
        }
    pairs = list(COMPARISONS)
    if COMPARE_HEAD in names:
        pairs += [(COMPARE_HEAD, PRIMARY[0]), (COMPARE_HEAD, PRIMARY[1])]
    for a, b in pairs:

        def delta(rows: dict[int, npt.NDArray[np.intp]], a: str = a, b: str = b) -> float:
            return mean_fold_auroc(data, b, rows) - mean_fold_auroc(data, a, rows)

        lo, hi, used = stratified_bootstrap(data, delta, rng, n_boot)
        out["delta_auroc"][f"{b}_minus_{a}"] = {
            "delta": delta(full),
            "lo": lo,
            "hi": hi,
            "n_boot": n_boot,
            "n_used": used,
        }
    out["primary"] = f"{PRIMARY[1]}_minus_{PRIMARY[0]}"
    primary = out["delta_auroc"][out["primary"]]
    primary["reading"] = read_delta(primary["lo"], primary["hi"])
    return out


def main(argv: list[str] | None = None) -> None:
    """Run the across-folds check and write ``fusion_nested.json`` into a new run folder."""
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
    compare = load_folds(args.compare_run_dir) if args.compare_run_dir else None
    result = summarize(
        nested_scores(folds, marksheet, compare), np.random.default_rng(SEED), args.n_boot
    )

    def name(p: Path) -> str:
        return f"{p.parent.name}/{p.name}"

    result["runs"] = [name(p) for p in args.run_dir]
    result["compare_runs"] = [name(p) for p in args.compare_run_dir]
    result["rule"] = {"seed": SEED, "ladder": {r.name: list(r.features) for r in LADDER}}
    prov = provenance.collect(args.experiment, SEED, {"n_boot": args.n_boot})
    out = provenance.run_dir(args.out or data_root() / "runs", args.experiment, prov["git_sha"])
    (out / "fusion_nested.json").write_text(json.dumps(result, indent=2))
    (out / "provenance.json").write_text(json.dumps(prov, indent=2))
    primary = result["delta_auroc"][result["primary"]]
    log.info(
        "fusion nested",
        extra=log_fields(
            out=str(out),
            folds=result["folds"],
            **{n: round(v["mean_of_folds"], 3) for n, v in result["auroc"].items()},
            gain=round(primary["delta"], 3),
            gain_lo=round(primary["lo"], 3),
            gain_hi=round(primary["hi"], 3),
            reading=primary["reading"],
        ),
    )


if __name__ == "__main__":
    main()
