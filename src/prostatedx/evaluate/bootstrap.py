"""Patient-clustered bootstrap: CIs for one score and paired differences between two scores.

Every replicate resamples **patients** with replacement and takes all of each drawn patient's
studies, because some patients contribute more than one study (PI-CAI: 1,500 studies from
1,476 patients). Resampling studies independently would understate the variance.

The SAP default is 2,000 replicates and a two-sided 95% percentile interval.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

N_BOOT_DEFAULT = 2000

Metric = Callable[[npt.NDArray[Any], npt.NDArray[Any]], float]


@dataclass(frozen=True)
class Estimate:
    """A point estimate with a percentile bootstrap CI.

    ``n_used`` is the number of replicates that produced a finite value (replicates with a
    single outcome class are skipped for rank metrics).
    """

    estimate: float
    lo: float
    hi: float
    n_boot: int
    n_used: int

    def as_dict(self) -> dict[str, float | int]:
        """Plain dict for JSON output."""
        return asdict(self)


@dataclass(frozen=True)
class PairedDelta:
    """Paired difference ``metric(b) - metric(a)`` with a bootstrap CI and two-sided p-value.

    The p-value is the percentile-bootstrap p (twice the smaller tail share of replicates on
    either side of zero, capped at 1). It is reported alongside, not instead of, the CI.
    """

    estimate_a: float
    estimate_b: float
    delta: float
    lo: float
    hi: float
    p_value: float
    n_boot: int
    n_used: int

    def as_dict(self) -> dict[str, float | int]:
        """Plain dict for JSON output."""
        return asdict(self)


def cluster_members(groups: npt.ArrayLike) -> list[npt.NDArray[np.intp]]:
    """Row indices of each cluster (patient), in sorted cluster order."""
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    order = np.argsort(inv, kind="stable")
    counts = np.bincount(inv)
    return list(np.split(order, np.cumsum(counts)[:-1]))


def cluster_resamples(
    groups: npt.ArrayLike, rng: np.random.Generator, n_boot: int = N_BOOT_DEFAULT
) -> Iterator[npt.NDArray[np.intp]]:
    """Yield ``n_boot`` row-index arrays, each a with-replacement resample of whole clusters."""
    members = cluster_members(groups)
    n = len(members)
    for _ in range(n_boot):
        pick = rng.integers(0, n, size=n)
        yield np.concatenate([members[g] for g in pick])


def percentile_ci(stats: list[float], alpha: float = 0.05) -> tuple[float, float]:
    """Two-sided percentile interval of bootstrap replicates (NaNs if there are none)."""
    if not stats:
        return float("nan"), float("nan")
    lo, hi = np.quantile(np.asarray(stats), [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def _has_both_classes(y: npt.NDArray[Any]) -> bool:
    return bool(np.unique(y).size >= 2)


def bootstrap_metric(
    y: npt.ArrayLike,
    score: npt.ArrayLike,
    groups: npt.ArrayLike,
    metric: Metric,
    rng: np.random.Generator,
    n_boot: int = N_BOOT_DEFAULT,
    alpha: float = 0.05,
    require_both_classes: bool = True,
) -> Estimate:
    """Point estimate of ``metric(y, score)`` with a patient-clustered percentile CI."""
    y_arr = np.asarray(y)
    s_arr = np.asarray(score)
    point = float(metric(y_arr, s_arr))
    stats: list[float] = []
    for idx in cluster_resamples(groups, rng, n_boot):
        if require_both_classes and not _has_both_classes(y_arr[idx]):
            continue
        v = float(metric(y_arr[idx], s_arr[idx]))
        if np.isfinite(v):
            stats.append(v)
    lo, hi = percentile_ci(stats, alpha)
    return Estimate(point, lo, hi, n_boot, len(stats))


def paired_bootstrap_delta(
    y: npt.ArrayLike,
    score_a: npt.ArrayLike,
    score_b: npt.ArrayLike,
    groups: npt.ArrayLike,
    metric: Metric,
    rng: np.random.Generator,
    n_boot: int = N_BOOT_DEFAULT,
    alpha: float = 0.05,
) -> PairedDelta:
    """Paired ``metric(y, b) - metric(y, a)`` on the same resampled patients each replicate.

    Use for ΔAUROC multimodal vs image-only vs clinical-only on the same studies.
    """
    y_arr = np.asarray(y)
    a = np.asarray(score_a)
    b = np.asarray(score_b)
    if not (len(y_arr) == len(a) == len(b)):
        raise ValueError("y, score_a and score_b must have the same length")
    ea, eb = float(metric(y_arr, a)), float(metric(y_arr, b))
    deltas: list[float] = []
    for idx in cluster_resamples(groups, rng, n_boot):
        if not _has_both_classes(y_arr[idx]):
            continue
        d = float(metric(y_arr[idx], b[idx])) - float(metric(y_arr[idx], a[idx]))
        if np.isfinite(d):
            deltas.append(d)
    lo, hi = percentile_ci(deltas, alpha)
    p = bootstrap_p_value(deltas)
    return PairedDelta(ea, eb, eb - ea, lo, hi, p, n_boot, len(deltas))


def bootstrap_p_value(deltas: list[float] | npt.NDArray[Any]) -> float:
    """Two-sided percentile-bootstrap p-value for H0: delta = 0.

    ``2 * min(P(delta <= 0), P(delta >= 0))`` over replicates, capped at 1. A replicate exactly
    at zero counts in both tails, so identical scores give p = 1.
    """
    d = np.asarray(deltas, dtype=float)
    if d.size == 0:
        return float("nan")
    p = 2 * min(float(np.mean(d <= 0)), float(np.mean(d >= 0)))
    return min(1.0, p)


def bootstrap_statistic(
    n_rows: int,
    groups: npt.ArrayLike,
    stat: Callable[[npt.NDArray[np.intp]], float],
    rng: np.random.Generator,
    n_boot: int = N_BOOT_DEFAULT,
    alpha: float = 0.05,
) -> Estimate:
    """General form: ``stat(row_indices)`` on all rows, then on each clustered resample.

    For statistics that need more than ``(y, score)``, e.g. lesion-level AP (indexes into a
    per-case list) or net benefit at a threshold. Non-finite replicate values are skipped.
    """
    groups_arr = np.asarray(groups)
    if len(groups_arr) != n_rows:
        raise ValueError("groups must have one entry per row")
    point = float(stat(np.arange(n_rows)))
    stats = [v for idx in cluster_resamples(groups_arr, rng, n_boot) if np.isfinite(v := stat(idx))]
    lo, hi = percentile_ci([float(v) for v in stats], alpha)
    return Estimate(point, lo, hi, n_boot, len(stats))
