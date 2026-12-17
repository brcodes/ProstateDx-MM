"""Static figures for RESULTS.md: ROC/PR with bootstrap bands, reliability, decision curves,
subgroup forest plot and Bland-Altman.

Every function takes already-computed data and writes one PNG (light background). Colors are
fixed per entity in a fixed order (blue, orange, aqua), never cycled; at most three series per
plot; text uses neutral inks; reference lines are gray. Figures never invent data: the caller
passes logged outputs, and each figure's file name should be cited next to its run ID.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from prostatedx.evaluate.bootstrap import N_BOOT_DEFAULT, cluster_resamples

SERIES = ("#257de0", "#f47230", "#00b894")  # categorical slots 1-3 (validated default palette)
INK = "#191919"
INK_2 = "#666666"
REF = "#9c9c9c"
GRID = "#e6e6e6"
FPR_GRID = np.linspace(0, 1, 101)


def _style(ax: Any, xlabel: str, ylabel: str, title: str | None) -> None:
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    if title:
        ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.tick_params(colors=INK_2, labelsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(REF)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _check_series(scores: Mapping[str, Any]) -> None:
    if len(scores) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} series per plot; use small multiples")


def roc_band(
    y: npt.ArrayLike,
    score: npt.ArrayLike,
    groups: npt.ArrayLike,
    rng: np.random.Generator,
    n_boot: int = N_BOOT_DEFAULT,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Pointwise patient-clustered bootstrap band of TPR on a fixed FPR grid (vertical
    averaging)."""
    y_arr, s = np.asarray(y), np.asarray(score, dtype=float)
    fpr, tpr, _ = roc_curve(y_arr, s)
    point = np.interp(FPR_GRID, fpr, tpr)
    reps = []
    for idx in cluster_resamples(groups, rng, n_boot):
        if np.unique(y_arr[idx]).size < 2:
            continue
        f, t, _ = roc_curve(y_arr[idx], s[idx])
        reps.append(np.interp(FPR_GRID, f, t))
    lo, hi = np.quantile(np.asarray(reps), [alpha / 2, 1 - alpha / 2], axis=0)
    return pd.DataFrame({"fpr": FPR_GRID, "tpr": point, "tpr_lo": lo, "tpr_hi": hi})


def plot_roc(
    y: npt.ArrayLike,
    scores: Mapping[str, npt.ArrayLike],
    out: Path,
    bands: Mapping[str, pd.DataFrame] | None = None,
    title: str | None = None,
) -> Path:
    """Case-level ROC curves (one per model, fixed colors), optional bootstrap bands."""
    _check_series(scores)
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    ax.plot([0, 1], [0, 1], color=REF, linewidth=1, linestyle="--")
    for color, (name, s) in zip(SERIES, scores.items(), strict=False):
        fpr, tpr, _ = roc_curve(np.asarray(y), np.asarray(s, dtype=float))
        if bands and name in bands:
            b = bands[name]
            ax.fill_between(b["fpr"], b["tpr_lo"], b["tpr_hi"], color=color, alpha=0.15, lw=0)
        ax.plot(fpr, tpr, color=color, linewidth=2, label=name)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    _style(ax, "1 - specificity", "Sensitivity", title)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right")
    return _save(fig, out)


def plot_pr(
    y: npt.ArrayLike, scores: Mapping[str, npt.ArrayLike], out: Path, title: str | None = None
) -> Path:
    """Case-level precision-recall curves with the prevalence as the no-skill line."""
    _check_series(scores)
    y_arr = np.asarray(y)
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    ax.axhline(float(y_arr.mean()), color=REF, linewidth=1, linestyle="--")
    for color, (name, s) in zip(SERIES, scores.items(), strict=False):
        prec, rec, _ = precision_recall_curve(y_arr, np.asarray(s, dtype=float))
        ax.step(rec, prec, where="post", color=color, linewidth=2, label=name)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    _style(ax, "Recall (sensitivity)", "Precision (PPV)", title)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower left")
    return _save(fig, out)


def plot_reliability(
    tables: Mapping[str, pd.DataFrame], out: Path, title: str | None = None
) -> Path:
    """Reliability diagram from :func:`calibration.reliability_curve` tables (Wilson bars)."""
    _check_series(tables)
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    ax.plot([0, 1], [0, 1], color=REF, linewidth=1, linestyle="--")
    for color, (name, t) in zip(SERIES, tables.items(), strict=False):
        yerr = np.clip(  # float noise at k = 0 or k = n can make a bar length -1e-17
            np.vstack(
                [t["observed_rate"] - t["observed_lo"], t["observed_hi"] - t["observed_rate"]]
            ),
            0.0,
            None,
        )
        ax.errorbar(
            t["mean_predicted"],
            t["observed_rate"],
            yerr=yerr,
            color=color,
            marker="o",
            markersize=5,
            linewidth=2,
            capsize=0,
            elinewidth=1,
            label=name,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    _style(ax, "Mean predicted probability", "Observed csPCa rate", title)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    return _save(fig, out)


def plot_decision_curve(dca: pd.DataFrame, out: Path, title: str | None = None) -> Path:
    """Net benefit vs threshold probability from :func:`decision_curve.decision_curve`.

    Biopsy-all and biopsy-none are drawn as gray reference lines (dashed / solid); up to three
    other strategies get the categorical colors in order of first appearance.
    """
    others = [s for s in dict.fromkeys(dca["strategy"]) if s not in ("biopsy_all", "biopsy_none")]
    _check_series(dict.fromkeys(others))
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for name, style in (("biopsy_all", "--"), ("biopsy_none", "-")):
        d = dca[dca["strategy"] == name]
        ax.plot(d["threshold"], d["net_benefit"], color=REF, linestyle=style, lw=1.2, label=name)
    for color, name in zip(SERIES, others, strict=False):
        d = dca[dca["strategy"] == name]
        ax.plot(d["threshold"], d["net_benefit"], color=color, linewidth=2, label=name)
    lo = min(0.0, float(dca.loc[dca["strategy"] != "biopsy_all", "net_benefit"].min()))
    ax.set_ylim(lo - 0.01, float(dca["net_benefit"].max()) + 0.02)
    _style(ax, "Threshold probability for biopsy", "Net benefit", title)
    ax.legend(  # outside the plot: the curves fill the top-right corner
        frameon=False, fontsize=9, labelcolor=INK, loc="upper left", bbox_to_anchor=(1.01, 1.0)
    )
    return _save(fig, out)


def plot_forest(
    table: pd.DataFrame,
    out: Path,
    reference: float | None = None,
    xlabel: str = "AUROC (95% CI)",
    title: str | None = None,
) -> Path:
    """Forest plot from :mod:`subgroups` tables (``by``, ``stratum``, ``estimate`` or ``delta``,
    ``lo``, ``hi``, ``n``, ``n_pos``). Too-small strata are listed without a marker."""
    est_col = "delta" if "delta" in table.columns else "estimate"
    t = table.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.0, 0.34 * len(t) + 1.0))
    ypos = np.arange(len(t))[::-1]
    for yy, (_, r) in zip(ypos, t.iterrows(), strict=True):
        if np.isfinite(r[est_col]):
            ax.plot([r["lo"], r["hi"]], [yy, yy], color=SERIES[0], linewidth=2)
            ax.plot(r[est_col], yy, "o", color=SERIES[0], markersize=6)
    if reference is not None:
        ax.axvline(reference, color=REF, linewidth=1, linestyle="--")
    labels = [f"{r['by']}: {r['stratum']}  (n={r['n']}, pos={r['n_pos']})" for _, r in t.iterrows()]
    ax.set_yticks(ypos, labels)
    _style(ax, xlabel, "", title)
    ax.grid(True, axis="x", color=GRID)
    ax.grid(False, axis="y")
    return _save(fig, out)


def plot_bland_altman(
    method: npt.ArrayLike,
    reference: npt.ArrayLike,
    ba: Mapping[str, Any],
    out: Path,
    unit: str = "mL",
    title: str | None = None,
) -> Path:
    """Bland-Altman scatter with bias and limits of agreement from :func:`gland.bland_altman`
    (difference scale only)."""
    if ba.get("scale") != "difference":
        raise ValueError("plot_bland_altman draws the difference scale only")
    m = np.asarray(method, dtype=float)
    r = np.asarray(reference, dtype=float)
    ok = np.isfinite(m) & np.isfinite(r)
    m, r = m[ok], r[ok]
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.scatter((m + r) / 2, m - r, s=14, color=SERIES[0], alpha=0.7, linewidths=0)
    for key, style in (("bias", "-"), ("loa_lower", "--"), ("loa_upper", "--")):
        ax.axhline(ba[key], color=INK_2, linestyle=style, linewidth=1)
        ax.annotate(
            f"{key.replace('_', ' ')} {ba[key]:.1f}",
            xy=(1.0, ba[key]),
            xycoords=("axes fraction", "data"),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=INK_2,
        )
    _style(ax, f"Mean of methods ({unit})", f"Model - reference ({unit})", title)
    return _save(fig, out)
