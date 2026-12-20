"""Visual spot-check of preprocessed studies: ``python -m prostatedx.preprocess.spotcheck``
(``make qc-spotcheck-expert``; ``make qc-spotcheck`` is the old name).

This is the **expert** review (tier 3 of ADR-0013): two of its questions need a radiologist.
It is kept built and documented but is recorded as **not performed**: nobody on the project is
a radiologist, and the gland masks are therefore not radiologist-verified. The review a
non-radiologist can do is :mod:`prostatedx.preprocess.spotcheck_nonexpert`.

Draws, for a documented sample of **development-fold** studies, what a reviewer needs to answer
four questions about the preprocessing output:

1. **Mask on gland** - does the whole-gland mask (Bosma22b, AI-derived) sit on the prostate?
2. **Gland in crop** - is the gland inside the 20 x 256 x 256 crop box?
3. **ADC/HBV aligned** - do ADC and HBV line up with T2W (same outline on all three)?
4. **Neutral fill** - are the voxels outside the DWI field of view marked and exactly 0?

Outputs in a new folder under ``$PROSTATEDX_DATA/qc_review/v<version>/<run_id>/`` (derived image
data: never committed, hard rule 1): ``index.html`` (the report), ``studies/<key>.png`` (one
figure per study), ``review.csv`` (the template the reviewer fills in: the audit trail) and
``manifest.json`` (selection rule, seed, QC-table hash, code version, per-study hashes and
automated checks). ``--check-review review.csv`` validates a filled-in review.

Guards (CLAUDE.md hard rules 2-4):

* Only keys in the committed development folds 0-3 are accepted (an allowlist). A fold-4 key is
  refused outright, even when the test set is unlocked; anything else that is not a
  development key (Prostate158, typos) is refused too. Fold-4 rows of ``qc_table.csv`` are
  dropped while the table is read, before any selection or statistic.
* Label-blind: only the images, the whole-gland mask and the QC sidecar are read. No marksheet,
  no csPCa label, no lesion annotation or lesion target is opened, so nothing in a figure can
  reveal a case's label.

The upper row of each figure is re-derived from the raw MHA with the pipeline's own functions
(same resampling, same crop box, same DWI field-of-view mask: hard rule 8), which also gives
five automated consistency checks per study. The checks support the visual review; they do not
replace it.
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import json
import secrets
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
from matplotlib import patheffects
from matplotlib.patches import Rectangle

from prostatedx.data.manifests import data_root, load_sources
from prostatedx.data.splits import dev_study_keys
from prostatedx.io.mha import read_gland_mask, read_picai_study
from prostatedx.preprocess import geometry as geo
from prostatedx.preprocess.config import PreprocessConfig
from prostatedx.preprocess.pipeline import outside_dwi_fov
from prostatedx.preprocess.qc import Reason
from prostatedx.preprocess.run import GLAND_SUBDIR
from prostatedx.preprocess.sidecar import (
    code_version,
    file_sha256,
    verify_outputs,
    write_json_atomic,
)
from prostatedx.utils.logging import get_logger, log_fields
from prostatedx.utils.test_lock import REPO_ROOT, TestSetLockedError, locked_study_keys

log = get_logger(__name__)

SCHEMA = 1
DEFAULT_SEED = 20261220
DWI = ("adc", "hbv")
#: The four visual checks, in review order: (review.csv column, question shown in the report).
CHECKS: tuple[tuple[str, str], ...] = (
    ("mask_on_gland", "The yellow outline sits on the prostate on T2W (not bladder, rectum)."),
    (
        "gland_in_crop",
        "Upper row: the yellow gland (dashed = its full silhouette) is inside the cyan crop box "
        "in all three views.",
    ),
    (
        "adc_hbv_aligned",
        "The same outline fits the gland on ADC and HBV; the HBV overlay sits on the T2W anatomy.",
    ),
    (
        "fill_neutral",
        "Magenta = outside the DWI field of view (set to 0): it covers only where ADC/HBV "
        "have no signal, and not the gland. Use 'na' when nothing is magenta.",
    ),
)
VERDICTS = ("pass", "fail", "na")
#: Warnings with a sample group of their own; ``other`` = QC-passed studies with none of them.
TARGETED = frozenset({Reason.CROP_TRUNCATES_GLAND, Reason.PARTIAL_DWI_COVERAGE, Reason.OBLIQUE_T2W})
OUTPUT_NAMES = ("t2w", "adc", "hbv", "gland")
REVIEW_COLUMNS = (
    "study_key",
    "group",
    "selection_reason",
    "warnings",
    "gland_fraction_outside",
    "fov_coverage_min",
    "dwi_fov_filled_fraction",
    "automated_checks",
    "image_file",
    "image_sha256",
    *(name for name, _ in CHECKS),
    "overall",
    "notes",
    "reviewer",
    "reviewed_on",
)
EXIT_OK, EXIT_FAILED, EXIT_INCOMPLETE = 0, 1, 2

# drawing colours (overlays on greyscale images; chosen to stay distinct for colour-blind readers)
C_GLAND = "#ffd400"
C_CROP = "#00d5ff"
C_FILL = "#ff3db8"
INK = "#191919"
INK_2 = "#555555"


# --------------------------------------------------------------------------- selection


@dataclass(frozen=True)
class SampleRule:
    """How the review sample is drawn from ``qc_table.csv`` (development folds, QC-passed only).

    Groups are filled in this order, and a study already taken by an earlier group is skipped
    by later ones, so the group sizes are met whenever enough studies exist:

    1. ``truncated``: the ``n_truncated`` studies with ``CROP_TRUNCATES_GLAND`` and the largest
       ``gland_fraction_outside`` (worst first; deterministic).
    2. ``partial_dwi``: the ``n_partial_dwi`` studies with ``PARTIAL_DWI_COVERAGE`` and the
       lowest ADC/HBV coverage of the gland (worst first; deterministic).
    3. ``oblique``: ``n_oblique`` studies with ``OBLIQUE_T2W``, drawn at random.
    4. ``other``: ``n_other`` studies with none of the three warnings above, drawn at random.
       Studies whose only warnings are of another kind (thick slices, converted ADC units,
       low-b HBV) belong here, so every QC-passed study can be drawn.

    Random draws use ``numpy.random.default_rng([seed, group number])`` over the sorted keys
    still available to that group, without replacement. A draw therefore depends on the seed,
    the QC table and what the earlier groups and ``--keys`` took; all of these are in
    ``manifest.json``, so a run can be repeated exactly. Ties in the "worst first" groups are
    broken by study key; a study with no recorded value is ranked last.
    """

    n_truncated: int = 12
    n_partial_dwi: int = 8
    n_oblique: int = 6
    n_other: int = 12
    seed: int = DEFAULT_SEED


@dataclass(frozen=True)
class Selection:
    """One study chosen for review and why."""

    key: str
    group: str
    reason: str
    row: Mapping[str, str] = field(default_factory=dict)


def _dev_keys() -> frozenset[str]:
    return frozenset(dev_study_keys())


def require_dev_keys(keys: Iterable[str], dev_keys: frozenset[str] | None = None) -> list[str]:
    """Return ``keys`` if every one is a development-fold study; raise otherwise.

    A fold-4 key raises :class:`TestSetLockedError` whether or not the test set is unlocked
    (this tool never draws locked studies); any other unknown key (Prostate158, typo) raises
    ``ValueError``. Only the committed split manifest is consulted.
    """
    keys = list(keys)
    dev = _dev_keys() if dev_keys is None else dev_keys
    locked = locked_study_keys()
    n_locked = sum(1 for k in keys if k in locked)
    if n_locked:
        raise TestSetLockedError(
            f"{n_locked} requested studies are in the locked fold 4: the spot-check tool only "
            "draws development-fold studies (CLAUDE.md hard rule 2)."
        )
    unknown = [k for k in keys if k not in dev]
    if unknown:
        raise ValueError(
            f"not development-fold PI-CAI study keys: {', '.join(unknown[:5])}"
            + (" ..." if len(unknown) > 5 else "")
        )
    return keys


def read_qc_table(path: Path, dev_keys: frozenset[str] | None = None) -> list[dict[str, str]]:
    """Rows of ``qc_table.csv`` for development-fold studies only, sorted by study key.

    Every other row (fold 4, unknown keys) is dropped as it is read; nothing is computed on it.
    """
    dev = _dev_keys() if dev_keys is None else dev_keys
    with path.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("study_key") in dev]
    return sorted(rows, key=lambda r: r["study_key"])


def _warnings(row: Mapping[str, str]) -> list[str]:
    return [w for w in row.get("warnings", "").split(";") if w]


def _passed(row: Mapping[str, str]) -> bool:
    return str(row.get("passed", "")).strip().lower() == "true"


def _num(row: Mapping[str, str], col: str) -> float | None:
    try:
        return float(row.get(col, ""))
    except (TypeError, ValueError):
        return None


def _min_coverage(row: Mapping[str, str]) -> float | None:
    vals = [
        v for v in (_num(row, "fov_coverage_adc"), _num(row, "fov_coverage_hbv")) if v is not None
    ]
    return min(vals) if vals else None


def select_sample(
    rows: Sequence[Mapping[str, str]],
    rule: SampleRule | None = None,
    explicit_keys: Sequence[str] = (),
    dev_keys: frozenset[str] | None = None,
) -> list[Selection]:
    """Apply :class:`SampleRule` to development-fold QC rows; explicit keys come first.

    ``rows`` must already be restricted to development folds (:func:`read_qc_table`); this is
    re-checked. Explicit keys are taken as given (they must be QC-passed development studies)
    and form the group ``requested``.
    """
    rule = rule or SampleRule()
    dev = _dev_keys() if dev_keys is None else dev_keys
    require_dev_keys((r["study_key"] for r in rows), dev)
    by_key = {r["study_key"]: r for r in rows}
    passed = {k: r for k, r in by_key.items() if _passed(r)}
    chosen: list[Selection] = []
    taken: set[str] = set()

    def take(group: str, keys: Iterable[str], reason: Any) -> None:
        for k in keys:
            if k not in taken:
                taken.add(k)
                chosen.append(Selection(k, group, reason(k), passed[k]))

    for k in require_dev_keys(explicit_keys, dev):
        if k not in by_key:
            raise ValueError(f"{k} is not in the QC table")
        if k not in passed:
            raise ValueError(
                f"{k} did not pass QC ({by_key[k].get('errors', '')}): it has no preprocessed "
                "images to draw"
            )
    take("requested", explicit_keys, lambda k: "requested by key")

    def flagged(code: Reason) -> list[str]:
        return sorted(k for k, r in passed.items() if code in _warnings(r) and k not in taken)

    def worst(keys: list[str], n: int, score: Any) -> list[str]:
        return sorted(keys, key=lambda k: (score(k), k))[: max(0, n)]

    def draw(keys: list[str], n: int, group_no: int) -> list[str]:
        n = max(0, min(n, len(keys)))
        if n == 0:
            return []
        rng = np.random.default_rng([rule.seed, group_no])
        return sorted(str(k) for k in rng.choice(np.asarray(keys), size=n, replace=False))

    inf = float("inf")
    trunc = flagged(Reason.CROP_TRUNCATES_GLAND)
    take(
        "truncated",
        worst(
            trunc, rule.n_truncated, lambda k: -(_num(passed[k], "gland_fraction_outside") or -inf)
        ),
        lambda k: (
            f"CROP_TRUNCATES_GLAND, among the {rule.n_truncated} largest gland_fraction_outside "
            f"of {len(trunc)} available ({passed[k].get('gland_fraction_outside', '')})"
        ),
    )
    partial = flagged(Reason.PARTIAL_DWI_COVERAGE)
    take(
        "partial_dwi",
        worst(
            partial,
            rule.n_partial_dwi,
            lambda k: inf if _min_coverage(passed[k]) is None else _min_coverage(passed[k]),
        ),
        lambda k: (
            f"PARTIAL_DWI_COVERAGE, among the {rule.n_partial_dwi} lowest gland coverage of "
            f"{len(partial)} available ({_min_coverage(passed[k])})"
        ),
    )
    oblique = flagged(Reason.OBLIQUE_T2W)
    take(
        "oblique",
        draw(oblique, rule.n_oblique, 3),
        lambda k: (
            f"OBLIQUE_T2W, random {min(rule.n_oblique, len(oblique))} of {len(oblique)} "
            f"available (seed {rule.seed})"
        ),
    )
    other = sorted(
        k for k, r in passed.items() if not TARGETED & set(_warnings(r)) and k not in taken
    )
    take(
        "other",
        draw(other, rule.n_other, 4),
        lambda k: (
            f"none of the targeted warnings, random {min(rule.n_other, len(other))} of "
            f"{len(other)} available (seed {rule.seed})"
        ),
    )
    return chosen


# --------------------------------------------------------------------------- loading


@dataclass
class StudyView:
    """Everything drawn for one study. Arrays are (z, y, x); ``crop_*`` are on the crop grid.

    ``start_xyz`` is the crop box's first voxel on the full resampled T2W grid (SimpleITK x, y,
    z order; may be negative or run past the image where the crop is zero-padded). ``context``
    is the full resampled T2W with its gland mask, or None with ``--crop-only``.
    """

    key: str
    sidecar: dict[str, Any]
    channels: dict[str, np.ndarray]
    gland: np.ndarray
    spacing_zyx: tuple[float, float, float]
    start_xyz: tuple[int, int, int]
    direction: tuple[float, ...]
    fill: dict[str, np.ndarray] | None = None
    context_t2w: np.ndarray | None = None
    context_gland: np.ndarray | None = None
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def checks_ok(self) -> bool | None:
        """True/False over the automated checks, None when none were run."""
        return all(c["ok"] for c in self.checks.values()) if self.checks else None


def _read(path: Path) -> sitk.Image:
    return sitk.ReadImage(str(path))


def load_crop(pre_dir: Path, key: str, cfg: PreprocessConfig) -> StudyView:
    """Read one verified preprocessed study (sizes and sha256 checked against its sidecar)."""
    require_dev_keys([key])
    ok, why = verify_outputs(pre_dir, key, cfg.to_dict(), check_hash=True)
    side = json.loads((pre_dir / f"{key}.json").read_text()) if ok else {}
    if not ok or not side.get("qc", {}).get("passed", False):
        raise ValueError(f"{key}: preprocessed output is not usable ({why})")
    files = side.get("files", {})
    if "gland" not in files:
        raise ValueError(f"{key}: no gland mask was written (centre crop); nothing to check")
    for name in OUTPUT_NAMES:  # images and the whole-gland mask only: nothing else is opened
        if files[name]["file"] != f"{key}_{name}.nii.gz":
            raise ValueError(f"{key}: unexpected output file name {files[name]['file']!r}")
    imgs = {name: _read(pre_dir / files[name]["file"]) for name in OUTPUT_NAMES}
    t2w = imgs["t2w"]
    sx, sy, sz = t2w.GetSpacing()
    start = side["crop"]["start_index_xyz"]
    return StudyView(
        key=key,
        sidecar=side,
        channels={s: sitk.GetArrayFromImage(imgs[s]) for s in ("t2w", *DWI)},
        gland=sitk.GetArrayFromImage(imgs["gland"]) > 0,
        spacing_zyx=(float(sz), float(sy), float(sx)),
        start_xyz=(int(start[0]), int(start[1]), int(start[2])),
        direction=tuple(float(v) for v in t2w.GetDirection()),
    )


def add_context(
    view: StudyView, pre_dir: Path, images_dir: Path, gland_dir: Path, cfg: PreprocessConfig
) -> None:
    """Re-derive the full resampled T2W grid, gland mask and DWI fill masks from the raw MHA.

    Uses the pipeline's own functions in the pipeline's order (hard rule 8) and fills
    ``view.checks`` with five automated consistency checks between this re-derivation and the
    stored output:

    * ``crop_grid``: the crop box on the re-derived grid has the stored image's geometry;
    * ``crop_centre``: a box centred on the re-derived gland centroid starts where the sidecar
      says the crop starts;
    * ``gland_mask``: the stored crop-grid gland mask equals the re-derived one;
    * ``gland_fraction_outside``: recomputed value equals the sidecar's;
    * ``neutral_fill``: every ADC/HBV voxel outside the DWI field of view is exactly 0, and the
      filled share equals the sidecar's.
    """
    key, side = view.key, view.sidecar
    raw = read_picai_study(images_dir, key)  # raises for a locked study
    mask = read_gland_mask(gland_dir, key)
    if raw.t2w is None or raw.adc is None or raw.hbv is None or mask is None:
        raise ValueError(f"{key}: raw T2W/ADC/HBV or gland mask not found for the context row")
    t2w = sitk.Cast(raw.t2w, sitk.sitkFloat32)
    grid = geo.resample_to_spacing(t2w, cfg.spacing_zyx, geo.LINEAR)
    gland_t2 = geo.resample_to_reference(sitk.Cast(mask > 0, sitk.sitkUInt8), t2w, geo.NEAREST, 0)
    gland_rs = geo.resample_to_spacing(gland_t2, cfg.spacing_zyx, geo.NEAREST)
    start, crop = view.start_xyz, cfg.crop_zyx
    view.context_t2w = sitk.GetArrayFromImage(grid)
    view.context_gland = sitk.GetArrayFromImage(gland_rs) > 0
    view.fill = {}
    for seq in DWI:
        outside = outside_dwi_fov(sitk.Cast(getattr(raw, seq), sitk.sitkFloat32), t2w, grid)
        view.fill[seq] = sitk.GetArrayFromImage(geo.crop_at(outside, start, crop)) > 0

    stored = _read(pre_dir / side["files"]["t2w"]["file"])
    ref = geo.crop_at(grid, start, crop)
    same_grid = (
        list(grid.GetSize()) == list(side["crop"].get("resampled_size_xyz", []))
        and ref.GetSize() == stored.GetSize()
        and np.allclose(ref.GetOrigin(), stored.GetOrigin(), atol=1e-3)
        and np.allclose(ref.GetSpacing(), stored.GetSpacing(), atol=1e-5)
        and np.allclose(ref.GetDirection(), stored.GetDirection(), atol=1e-4)  # NIfTI round trip
    )
    view.checks["crop_grid"] = {
        "ok": bool(same_grid),
        "detail": f"re-derived grid {list(grid.GetSize())}, crop start {list(start)}",
    }
    centre = geo.centroid_physical(gland_rs)
    expected = None if centre is None else geo.crop_start_for_center(grid, centre, crop)
    view.checks["crop_centre"] = {
        "ok": expected == start,
        "detail": f"gland-centred start {None if expected is None else list(expected)}, "
        f"sidecar {list(start)}",
    }
    re_gland = sitk.GetArrayFromImage(geo.crop_at(gland_rs, start, crop)) > 0
    n_diff = (
        int(np.count_nonzero(re_gland != view.gland)) if re_gland.shape == view.gland.shape else -1
    )
    view.checks["gland_mask"] = {"ok": n_diff == 0, "detail": f"{n_diff} voxels differ"}
    frac = geo.fraction_outside(gland_rs, start, crop)
    rec = side["crop"].get("gland_fraction_outside")
    view.checks["gland_fraction_outside"] = {
        "ok": rec is not None and abs(frac - float(rec)) <= 1e-4,
        "detail": f"recomputed {frac:.5f}, sidecar {rec}",
    }
    ok, parts = True, []
    for seq in DWI:
        m = view.fill[seq]
        peak = float(np.abs(view.channels[seq][m]).max()) if m.any() else 0.0
        share, rec_share = float(m.mean()), side.get("dwi_fov_filled_fraction", {}).get(seq)
        ok &= peak == 0.0 and rec_share is not None and abs(share - float(rec_share)) <= 1e-4
        parts.append(f"{seq}: filled {share:.5f} (sidecar {rec_share}), max |value| {peak:g}")
    view.checks["neutral_fill"] = {"ok": bool(ok), "detail": "; ".join(parts)}


# --------------------------------------------------------------------------- drawing


def pick_slices(gland: np.ndarray, n: int) -> list[int]:
    """``n`` distinct z indices spread over the gland's extent in the crop (whole crop if empty)."""
    nz = gland.shape[0]
    zs = np.flatnonzero(gland.reshape(nz, -1).any(axis=1))
    lo, hi = (int(zs[0]), int(zs[-1])) if zs.size else (0, nz - 1)
    n = max(1, min(n, hi - lo + 1))
    # inset from the first and last gland slice, where the outline is a dot
    picks = np.linspace(lo, hi, n + 2)[1:-1] if hi - lo + 1 >= n + 2 else np.linspace(lo, hi, n)
    return sorted({round(float(p)) for p in picks})


def axis_letters(direction: Sequence[float], axis: int) -> tuple[str, str]:
    """Patient-orientation letters at the low and high end of image axis ``axis`` (0 = x, 1 = y,
    2 = z in SimpleITK order), from the direction matrix (row-major 3 x 3, LPS).

    The letter is the dominant component of that axis' direction, so on an oblique grid it is
    approximate (the panel says "oblique" in that case).
    """
    col = np.asarray(direction, dtype=float).reshape(3, 3)[:, axis]
    i = int(np.argmax(np.abs(col)))
    low, high = (("R", "L"), ("A", "P"), ("I", "S"))[i]
    return (low, high) if col[i] >= 0 else (high, low)


def _window(arr: np.ndarray, valid: np.ndarray | None = None) -> tuple[float, float]:
    vals = arr[valid] if valid is not None and valid.any() else arr
    lo, hi = np.percentile(vals, [1.0, 99.0])
    return (float(lo), float(hi)) if hi > lo else (float(lo), float(lo) + 1.0)


def _outline(ax: Any, mask: np.ndarray, color: str, **kw: Any) -> None:
    """Contour of a 2-D bool mask in pixel coordinates (nothing if it is empty or full)."""
    if mask.any() and not mask.all():
        ax.contour(mask.astype(np.float32), levels=[0.5], colors=[color], **kw)


def _letters(ax: Any, horizontal: tuple[str, str], vertical: tuple[str, str]) -> None:
    """Orientation letters: ``horizontal`` = (left, right), ``vertical`` = (top, bottom)."""
    kw = {
        "color": "white",
        "fontsize": 8,
        "transform": ax.transAxes,
        "path_effects": [patheffects.withStroke(linewidth=2, foreground="black")],
    }
    ax.text(0.015, 0.5, horizontal[0], ha="left", va="center", **kw)
    ax.text(0.985, 0.5, horizontal[1], ha="right", va="center", **kw)
    ax.text(0.5, 0.985, vertical[0], ha="center", va="top", **kw)
    ax.text(0.5, 0.015, vertical[1], ha="center", va="bottom", **kw)


def _bare(ax: Any, title: str = "") -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("black")
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9, color=INK, loc="left")


def _context_panel(
    ax: Any,
    view: StudyView,
    plane: int,
    index: int,
    crop_zyx: Sequence[int],
    title: str,
) -> None:
    """One full-field view with the crop box. ``plane`` is the numpy axis sliced away (0 = axial,
    1 = coronal, 2 = sagittal); the remaining axes are drawn with the lower numpy axis vertical.
    """
    assert view.context_t2w is not None and view.context_gland is not None
    vol, gland = view.context_t2w, view.context_gland
    v_ax, h_ax = [a for a in (0, 1, 2) if a != plane]  # numpy axes: vertical, horizontal
    index = int(np.clip(index, 0, vol.shape[plane] - 1))
    img = np.take(vol, index, axis=plane)
    lo, hi = _window(vol)
    aspect = view.spacing_zyx[v_ax] / view.spacing_zyx[h_ax]
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, aspect=aspect, interpolation="nearest")
    _outline(ax, np.take(gland, index, axis=plane), C_GLAND, linewidths=1.2)
    _outline(ax, gland.any(axis=plane), C_GLAND, linewidths=0.9, linestyles="dashed")
    start_zyx = view.start_xyz[::-1]
    h0, v0 = start_zyx[h_ax], start_zyx[v_ax]
    hw, vw = crop_zyx[h_ax], crop_zyx[v_ax]
    ax.add_patch(
        Rectangle((h0 - 0.5, v0 - 0.5), hw, vw, fill=False, edgecolor=C_CROP, linewidth=1.4)
    )
    # show the whole image and the whole box, also where the box leaves the image (padding)
    h_lim = (min(-0.5, h0 - 0.5), max(vol.shape[h_ax] - 0.5, h0 + hw - 0.5))
    v_lim = (min(-0.5, v0 - 0.5), max(vol.shape[v_ax] - 0.5, v0 + vw - 0.5))
    ax.set_xlim(*h_lim)
    h_letters = axis_letters(view.direction, 2 - h_ax)
    v_letters = axis_letters(view.direction, 2 - v_ax)
    if plane == 0:  # axial: first row on top
        ax.set_ylim(v_lim[1], v_lim[0])
        _letters(ax, h_letters, v_letters)
    else:  # coronal / sagittal: slices stacked upward
        ax.set_ylim(*v_lim)
        _letters(ax, h_letters, v_letters[::-1])
    _bare(ax, title)


def render_study(
    view: StudyView, selection: Selection, path: Path, cfg: PreprocessConfig, n_slices: int = 4
) -> Path:
    """Draw one study's review figure to ``path`` (PNG).

    Upper row (unless there is no context): the full resampled T2W in three planes through the
    crop centre, with the gland (solid = this slice, dashed = silhouette of the whole mask) and
    the crop box. Rows below: ``n_slices`` crop slices, columns T2W, ADC, HBV (each with the
    gland outline and, on ADC/HBV, the neutrally filled region) and T2W with HBV overlaid.
    """
    slices = pick_slices(view.gland, n_slices)
    has_ctx = view.context_t2w is not None
    cell = 3.1
    heights = ([1.15] if has_ctx else []) + [1.0] * len(slices)
    fig_h = cell * sum(heights) + 1.9  # inches; the top 1.6 hold the header text
    fig = plt.figure(figsize=(4 * cell, fig_h), dpi=100, facecolor="white")
    gs = fig.add_gridspec(
        len(heights),
        12,
        height_ratios=heights,
        left=0.035,
        right=0.995,
        top=1 - 1.6 / fig_h,
        bottom=0.005,
        hspace=0.09,
        wspace=0.12,
    )
    cz, cy, cx = cfg.crop_zyx
    sx, sy, sz = view.start_xyz
    oblique = Reason.OBLIQUE_T2W in view.sidecar.get("qc", {}).get("warnings", [])
    if has_ctx:
        note = " (oblique grid: letters approximate)" if oblique else ""
        _context_panel(
            fig.add_subplot(gs[0, 0:4]),
            view,
            0,
            sz + cz // 2,
            cfg.crop_zyx,
            f"Full T2W, axial{note}",
        )
        _context_panel(
            fig.add_subplot(gs[0, 4:8]), view, 2, sx + cx // 2, cfg.crop_zyx, "Full T2W, sagittal"
        )
        _context_panel(
            fig.add_subplot(gs[0, 8:12]), view, 1, sy + cy // 2, cfg.crop_zyx, "Full T2W, coronal"
        )
    windows = {
        s: _window(
            view.channels[s], None if view.fill is None or s not in view.fill else ~view.fill[s]
        )
        for s in view.channels
    }
    hbv = view.channels["hbv"]
    hbv_real = hbv[~view.fill["hbv"]] if view.fill is not None and "hbv" in view.fill else hbv
    hbv_floor = float(np.percentile(hbv_real if hbv_real.size else hbv, 90.0))
    h_letters, v_letters = axis_letters(view.direction, 0), axis_letters(view.direction, 1)
    for r, z in enumerate(slices, start=1 if has_ctx else 0):
        g = view.gland[z]
        for c, name in enumerate(("t2w", "adc", "hbv", "fusion")):
            ax = fig.add_subplot(gs[r, 3 * c : 3 * c + 3])
            base = "t2w" if name == "fusion" else name
            lo, hi = windows[base]
            ax.imshow(
                view.channels[base][z], cmap="gray", vmin=lo, vmax=hi, interpolation="nearest"
            )
            if name == "fusion":
                hbv_z = hbv[z]
                ax.imshow(
                    np.ma.masked_less(hbv_z, hbv_floor),
                    cmap="autumn",
                    alpha=0.45,
                    vmin=hbv_floor,
                    vmax=windows["hbv"][1],
                    interpolation="nearest",
                )
            if view.fill is not None and name in view.fill and view.fill[name][z].any():
                m = view.fill[name][z]
                tint = np.zeros((*m.shape, 4), dtype=np.float32)
                tint[m] = (*mpl.colors.to_rgb(C_FILL), 0.30)
                ax.imshow(tint, interpolation="nearest")
                _outline(ax, m, C_FILL, linewidths=0.9, linestyles="dashed")
            _outline(ax, g, C_GLAND, linewidths=1.1)
            _letters(ax, h_letters, v_letters)
            label = {"t2w": "T2W", "adc": "ADC", "hbv": "HBV", "fusion": "T2W + HBV (top 10 %)"}[
                name
            ]
            _bare(ax, f"{label}, crop slice {z + 1}/{view.gland.shape[0]}")
    qc = view.sidecar.get("qc", {})
    crop = view.sidecar.get("crop", {})
    filled = view.sidecar.get("dwi_fov_filled_fraction", {})
    cov = view.sidecar.get("fov_coverage", {})
    auto = {
        None: "not run (--crop-only)",
        True: "all OK",
        False: "FAILED: " + ", ".join(k for k, c in view.checks.items() if not c["ok"]),
    }[view.checks_ok]
    lines = [
        f"{view.key}   [{selection.group}]   preprocessing "
        f"v{view.sidecar.get('config', {}).get('version', '?')}",
        f"Selected: {selection.reason}",
        f"Warnings: {', '.join(dict.fromkeys(qc.get('warnings', []))) or 'none'}",
        f"Gland outside crop: {crop.get('gland_fraction_outside', 'n/a')}    "
        f"DWI coverage of gland: ADC {cov.get('adc', 'n/a')}, HBV {cov.get('hbv', 'n/a')}    "
        f"crop filled: ADC {filled.get('adc', 'n/a')}, HBV {filled.get('hbv', 'n/a')}    "
        f"automated checks: {auto}",
        "Yellow: gland mask (dashed: silhouette of the whole mask)    Cyan: crop box    "
        "Magenta: outside DWI field of view (filled with 0)    Research use only.",
    ]
    for i, text in enumerate(lines):
        fig.text(
            0.035,
            1 - (0.16 + 0.215 * i) / fig_h,
            text,
            fontsize=10.5 if i == 0 else 8.5,
            color=INK if i == 0 else INK_2,
            fontweight="bold" if i == 0 else "normal",
            va="top",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100, facecolor="white")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- report


def _auto_text(view: StudyView) -> str:
    return {None: "na", True: "pass", False: "fail"}[view.checks_ok]


def review_row(view: StudyView, sel: Selection, image: Path, out_dir: Path) -> dict[str, str]:
    """One ``review.csv`` row: facts filled in, the reviewer's columns left empty."""
    side = view.sidecar
    cov = [v for v in side.get("fov_coverage", {}).values() if isinstance(v, int | float)]
    row = dict.fromkeys(REVIEW_COLUMNS, "")
    row.update(
        study_key=view.key,
        group=sel.group,
        selection_reason=sel.reason,
        warnings=";".join(dict.fromkeys(side.get("qc", {}).get("warnings", []))),
        gland_fraction_outside=str(side.get("crop", {}).get("gland_fraction_outside", "")),
        fov_coverage_min=str(min(cov)) if cov else "",
        dwi_fov_filled_fraction=str(
            max(side.get("dwi_fov_filled_fraction", {}).values(), default="")
        ),
        automated_checks=_auto_text(view),
        image_file=image.relative_to(out_dir).as_posix(),
        image_sha256=file_sha256(image),
    )
    return row


def write_review_csv(path: Path, rows: Sequence[Mapping[str, str]]) -> None:
    """Write the review template (one row per study; reviewer columns empty)."""
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_COLUMNS)
        w.writeheader()
        w.writerows(rows)


_CSS = """
body{font:15px/1.5 -apple-system,'Segoe UI',Helvetica,Arial,sans-serif;color:#191919;
margin:0 auto;max-width:1320px;padding:24px;background:#fff}
h1{font-size:24px;margin:0 0 4px} h2{font-size:18px;margin:40px 0 6px}
.meta,.small{color:#555;font-size:13px} .notice{border-left:4px solid #b26a00;
background:#fff7e6;padding:8px 14px;margin:16px 0}
table{border-collapse:collapse;width:100%;font-size:13px;margin:12px 0}
th,td{border-bottom:1px solid #e3e3e3;padding:5px 8px;text-align:left;vertical-align:top}
th{background:#f5f5f5} td.num{font-variant-numeric:tabular-nums}
.ok{color:#136f3a;font-weight:600} .bad{color:#b3261e;font-weight:600} .na{color:#777}
img{max-width:100%;height:auto;border:1px solid #ddd} code{background:#f3f3f3;padding:1px 4px}
section{border-top:1px solid #ddd;margin-top:28px} ol{margin:6px 0 6px 20px;padding:0}
"""


def _e(value: Any) -> str:
    return html.escape(str(value))


def write_html(
    path: Path,
    manifest: Mapping[str, Any],
    views: Sequence[StudyView],
    rows: Sequence[Mapping[str, str]],
    embed: bool = True,
) -> None:
    """Write the static report: no scripts, no external resources, figures embedded as data URIs
    (``embed=False`` links ``studies/<key>.png`` by relative path instead)."""
    by_key = {v.key: v for v in views}
    cls = {"pass": "ok", "fail": "bad", "na": "na"}
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        f"<title>Expert spot-check {_e(manifest['run_id'])}</title>",
        f"<style>{_CSS}</style></head><body>",
        "<h1>Expert spot-check (tier 3, for a radiologist)</h1>",
        f"<p class='meta'>Run <code>{_e(manifest['run_id'])}</code> &middot; preprocessing "
        f"v{_e(manifest['preprocess_version'])} &middot; code "
        f"<code>{_e(str(manifest['code'].get('git_sha'))[:12])}</code>"
        f"{' (dirty tree)' if manifest['code'].get('git_dirty') else ''} &middot; seed "
        f"{_e(manifest['rule']['seed'])} &middot; {len(rows)} studies</p>",
        "<p class='notice'>Research use only; not for clinical use. Development folds 0&ndash;3 "
        "only: fold 4 and Prostate158 are locked and never drawn. Label-blind: no csPCa label "
        "or lesion annotation is read or shown. Contains derived image data: do not commit or "
        "share.</p>",
        "<p class='notice'><b>For a radiologist.</b> Two of the four checks (is the outline on "
        "the prostate, is the gland inside the crop) need a radiologist's reading (ADR-0013). "
        "This review has not been performed by one and is recorded as not performed. A "
        "reviewer who is not a radiologist should use <code>make qc-spotcheck-nonexpert</code> "
        "instead.</p>",
        "<h2>What to check</h2><ol>",
        *(f"<li><code>{_e(n)}</code>: {_e(q)}</li>" for n, q in CHECKS),
        "</ol><p class='small'>Record <code>pass</code>, <code>fail</code> or <code>na</code> per "
        "check and <code>pass</code>/<code>fail</code> overall in <code>review.csv</code>, with "
        "your name, the date (YYYY-MM-DD) and a note for every fail. Then run "
        "<code>make qc-spotcheck-expert ARGS=&quot;--check-review "
        f"{_e(manifest['container_review_path'])}&quot;</code>."
        "</p>",
        "<h2>How the sample was drawn</h2>",
        f"<p class='small'>From <code>qc_table.csv</code> (sha256 "
        f"<code>{_e(manifest['qc_table']['sha256'][:16])}&hellip;</code>): "
        f"{_e(manifest['qc_table']['n_dev_rows'])} development-fold rows, "
        f"{_e(manifest['qc_table']['n_dev_passed'])} QC-passed. Rule (in order, worst first where "
        "a number exists): "
        f"{_e(manifest['rule']['n_truncated'])} largest <code>gland_fraction_outside</code> among "
        f"CROP_TRUNCATES_GLAND; {_e(manifest['rule']['n_partial_dwi'])} lowest gland coverage "
        f"among PARTIAL_DWI_COVERAGE; {_e(manifest['rule']['n_oblique'])} random OBLIQUE_T2W; "
        f"{_e(manifest['rule']['n_other'])} random with none of these three warnings; plus any "
        "requested keys. A study taken by an earlier group is not drawn again. Random draws: "
        "<code>numpy.random.default_rng([seed, group number])</code> over the sorted keys still "
        "available.</p>",
        "<h2>Studies</h2><table><tr><th>#</th><th>Study</th><th>Group</th><th>Warnings</th>"
        "<th>Gland outside crop</th><th>Min DWI coverage</th><th>Crop filled</th>"
        "<th>Automated checks</th></tr>",
    ]
    for i, r in enumerate(rows, 1):
        a = r["automated_checks"]
        parts.append(
            f"<tr><td class='num'>{i}</td><td><a href='#s-{_e(r['study_key'])}'>"
            f"{_e(r['study_key'])}</a></td><td>{_e(r['group'])}</td>"
            f"<td>{_e(r['warnings'].replace(';', ', ')) or '&ndash;'}</td>"
            f"<td class='num'>{_e(r['gland_fraction_outside'])}</td>"
            f"<td class='num'>{_e(r['fov_coverage_min'])}</td>"
            f"<td class='num'>{_e(r['dwi_fov_filled_fraction'])}</td>"
            f"<td class='{cls[a]}'>{_e(a)}</td></tr>"
        )
    parts.append("</table>")
    if manifest.get("not_drawn"):
        parts.append("<p class='bad'>Selected but not drawn (not in review.csv):</p><ul>")
        parts += [
            f"<li><code>{_e(d['study_key'])}</code> [{_e(d['group'])}]: {_e(d['error'])}</li>"
            for d in manifest["not_drawn"]
        ]
        parts.append("</ul>")
    for i, r in enumerate(rows, 1):
        v = by_key[r["study_key"]]
        parts.append(
            f"<section id='s-{_e(v.key)}'><h2>{i}. {_e(v.key)} "
            f"<span class='small'>[{_e(r['group'])}]</span></h2>"
            f"<p class='small'>{_e(r['selection_reason'])}</p>"
        )
        details = v.sidecar.get("qc", {}).get("details", [])
        if details:
            parts.append(f"<p class='small'>QC details: {_e('; '.join(details))}</p>")
        if v.checks:
            parts.append("<table><tr><th>Automated check</th><th>Result</th><th>Detail</th></tr>")
            for name, c in v.checks.items():
                parts.append(
                    f"<tr><td><code>{_e(name)}</code></td>"
                    f"<td class='{'ok' if c['ok'] else 'bad'}'>{'pass' if c['ok'] else 'FAIL'}</td>"
                    f"<td>{_e(c['detail'])}</td></tr>"
                )
            parts.append("</table>")
        # Embedded, so the report is one file that opens anywhere: a browser on the host may be
        # refused access to sibling files (e.g. macOS privacy rules for external volumes).
        if embed:
            data = base64.b64encode((path.parent / r["image_file"]).read_bytes()).decode("ascii")
            src = f"data:image/png;base64,{data}"
        else:
            src = _e(r["image_file"])
        parts.append(
            f"<img loading='lazy' src='{src}' alt='Review figure for study {_e(v.key)}'>"
            f"<p class='small'>File: <code>{_e(r['image_file'])}</code></p></section>"
        )
    parts.append("</body></html>\n")
    path.write_text("".join(parts), encoding="utf-8")


def run_spotcheck(
    pre_dir: Path,
    out_dir: Path,
    *,
    images_dir: Path | None,
    gland_dir: Path | None,
    rule: SampleRule | None = None,
    explicit_keys: Sequence[str] = (),
    only_requested: bool = False,
    n_slices: int = 4,
    embed: bool = True,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Select, draw and write the report into ``out_dir`` (must not hold a review yet).

    ``images_dir``/``gland_dir`` = None draws the crop only (no context row, no automated
    checks). Returns the manifest (also written to ``manifest.json``).
    """
    cfg = PreprocessConfig()
    rule = rule or SampleRule()
    if only_requested:
        rule = SampleRule(0, 0, 0, 0, rule.seed)
    if out_dir.resolve().is_relative_to(REPO_ROOT.resolve()):
        raise ValueError(
            f"{out_dir} is inside the repository: figures are derived image data and must stay "
            "out of git (hard rule 1); write under $PROSTATEDX_DATA"
        )
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} is not empty; use a new folder for every report")
    table = pre_dir / "qc_table.csv"
    dev = _dev_keys()
    rows = read_qc_table(table, dev)
    chosen = select_sample(rows, rule, explicit_keys, dev)
    if not chosen:
        raise ValueError("the sample is empty (no QC-passed development studies match)")
    run_id = run_id or f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    views: list[StudyView] = []
    review: list[dict[str, str]] = []
    drawn: list[Selection] = []
    not_drawn: list[dict[str, str]] = []
    for n, sel in enumerate(chosen, 1):
        try:
            view = load_crop(pre_dir, sel.key, cfg)
            if images_dir is not None and gland_dir is not None:
                add_context(view, pre_dir, images_dir, gland_dir, cfg)
            image = render_study(view, sel, out_dir / "studies" / f"{sel.key}.png", cfg, n_slices)
        except TestSetLockedError:
            raise
        except (ValueError, RuntimeError, OSError) as e:
            # one unreadable study must not lose the report; it is listed and fails the run
            not_drawn.append({"study_key": sel.key, "group": sel.group, "error": str(e)[:300]})
            log.error("spot-check study not drawn", extra=log_fields(study=sel.key, n=n))
            continue
        drawn.append(sel)
        review.append(review_row(view, sel, image, out_dir))
        # the report needs the sidecar and checks, not the arrays
        view.channels, view.context_t2w, view.context_gland, view.fill = {}, None, None, None
        views.append(view)
        log.info(
            "spot-check figure",
            extra=log_fields(study=sel.key, n=n, of=len(chosen), checks=_auto_text(view)),
        )
    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "tier": "expert",
        "run_id": run_id,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "preprocess_version": cfg.version,
        "preprocess_config": cfg.to_dict(),
        "code": code_version(),
        "rule": asdict(rule),
        "requested_keys": list(explicit_keys),
        "context": images_dir is not None and gland_dir is not None,
        "label_blind": True,
        "cohort": "PI-CAI development folds 0-3 (fold 4 and Prostate158 never drawn)",
        "qc_table": {
            "file": table.name,
            "sha256": file_sha256(table),
            "n_dev_rows": len(rows),
            "n_dev_passed": sum(1 for r in rows if r.get("passed") == "True"),
        },
        "groups": dict(Counter(s.group for s in drawn)),
        "not_drawn": not_drawn,
        "automated_checks": dict(Counter(r["automated_checks"] for r in review)),
        "container_review_path": str(out_dir / "review.csv"),
        "studies": [
            {
                "study_key": v.key,
                "group": s.group,
                "selection_reason": s.reason,
                "image_file": r["image_file"],
                "image_sha256": r["image_sha256"],
                "output_sha256": {k: f["sha256"] for k, f in v.sidecar["files"].items()},
                "checks": v.checks,
            }
            for v, s, r in zip(views, drawn, review, strict=True)
        ],
    }
    # the review template is written last: its presence means the report is complete
    write_json_atomic(out_dir / "manifest.json", manifest)
    write_html(out_dir / "index.html", manifest, views, review, embed=embed)
    write_review_csv(out_dir / "review.csv", review)
    return manifest


# --------------------------------------------------------------------------- review check


def read_review_csv(path: Path) -> list[dict[str, str]]:
    """Rows of a filled-in ``review.csv`` as a spreadsheet may have saved it.

    Tolerates a UTF-8 byte-order mark, a legacy single-byte encoding, ``;`` or tab as the
    delimiter, padded or capitalised header names and empty trailing rows.
    """
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")
    header = text.split("\n", 1)[0]
    delimiter = max(",;\t", key=header.count)
    rows = []
    for raw in csv.DictReader(text.splitlines(), delimiter=delimiter):
        row = {
            (k or "").strip().lower(): (v or "").strip()
            for k, v in raw.items()
            if isinstance(v, str | None)
        }
        if any(row.values()):
            rows.append(row)
    return rows


def _verdict(value: str) -> str:
    v = value.strip().lower()
    return "na" if v in ("n/a", "n.a.", "not applicable") else v


def check_review(review_csv: Path) -> tuple[int, dict[str, Any]]:
    """Validate a filled-in ``review.csv`` against its ``manifest.json`` and figures.

    Complete means: exactly the manifest's studies, every figure unchanged (sha256), every
    check ``pass``/``fail``/``na``, ``overall`` ``pass``/``fail``, a reviewer, a YYYY-MM-DD date,
    and a note on every row with a fail. Writes ``review_summary.json`` next to the CSV and
    returns ``(exit code, summary)``: 0 = complete and all pass, 1 = complete with a failed
    study (by the reviewer or by an automated check), 2 = incomplete or inconsistent.
    """
    folder = review_csv.parent
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest.get("tier", "expert") != "expert":
        raise ValueError("this manifest is not from the expert report")
    expected = {s["study_key"]: s for s in manifest["studies"]}
    require_dev_keys(expected)
    rows = read_review_csv(review_csv)
    problems: list[str] = []
    seen = Counter(r.get("study_key", "") for r in rows)
    for label, keys in (
        ("missing from the review", sorted(set(expected) - set(seen))),
        ("not in manifest.json", sorted(set(seen) - set(expected))),
        ("listed more than once", sorted(k for k, n in seen.items() if n > 1)),
    ):
        if keys:
            problems.append(f"studies {label}: {', '.join(keys[:10])}")
    failed: set[str] = set()
    counts: dict[str, Counter[str]] = {name: Counter() for name, _ in CHECKS}
    for r in rows:
        key = r.get("study_key", "")
        if key not in expected:
            continue
        vals = {name: _verdict(r.get(name, "")) for name, _ in CHECKS}
        overall = r.get("overall", "").lower()
        for name, v in vals.items():
            if v not in VERDICTS:
                problems.append(f"{key}: {name} is '{v}', expected pass, fail or na")
            else:
                counts[name][v] += 1
        if overall not in ("pass", "fail"):
            problems.append(f"{key}: overall is '{overall}', expected pass or fail")
        if overall == "pass" and "fail" in vals.values():
            problems.append(f"{key}: overall is pass but a check is fail")
        if not r.get("reviewer", ""):
            problems.append(f"{key}: no reviewer")
        when = r.get("reviewed_on", "")
        try:
            datetime.strptime(when, "%Y-%m-%d")
        except ValueError:
            problems.append(
                f"{key}: reviewed_on is '{when}', expected YYYY-MM-DD (a spreadsheet may have "
                "reformatted it: format the column as text)"
            )
        if overall == "fail" or "fail" in vals.values():
            failed.add(key)
            if not r.get("notes", ""):
                problems.append(f"{key}: a fail needs a note")
        image = folder / expected[key]["image_file"]
        if not image.exists() or file_sha256(image) != expected[key]["image_sha256"]:
            problems.append(f"{key}: figure is missing or changed since the report was made")
    # a failed automated check, or a selected study that could not be drawn, is a failure
    # whatever the reviewer entered
    auto_failed = sorted(
        k for k, s in expected.items() if any(not c["ok"] for c in s.get("checks", {}).values())
    )
    not_drawn = sorted(d["study_key"] for d in manifest.get("not_drawn", []))
    complete = not problems
    summary = {
        "schema": SCHEMA,
        "tier": "expert",
        "reviewer_must_be": "radiologist",
        "run_id": manifest["run_id"],
        "checked_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "review_sha256": file_sha256(review_csv),
        "manifest_sha256": file_sha256(folder / "manifest.json"),
        "n_studies": len(expected),
        "complete": complete,
        "n_failed": len(failed),
        "failed": sorted(failed),
        "automated_failed": auto_failed,
        "not_drawn": not_drawn,
        "by_check": {name: dict(c) for name, c in counts.items()},
        "reviewers": sorted({r.get("reviewer", "") for r in rows} - {""}),
        "problems": problems,
    }
    write_json_atomic(folder / "review_summary.json", summary)
    any_failed = bool(failed or auto_failed or not_drawn)
    code = EXIT_INCOMPLETE if not complete else EXIT_FAILED if any_failed else EXIT_OK
    return code, summary


# --------------------------------------------------------------------------- CLI


def print_review_summary(summary: Mapping[str, Any], review_csv: Path) -> None:
    """Write the outcome of :func:`check_review` to stdout."""
    for p in summary["problems"]:
        sys.stdout.write(f"PROBLEM  {p}\n")
    sys.stdout.write(
        f"{summary['n_studies']} studies, complete: {summary['complete']}, "
        f"failed by reviewer: {summary['n_failed']} {summary['failed']}, "
        f"failed automated checks: {summary['automated_failed']}, "
        f"not drawn: {summary['not_drawn']}\n"
        f"summary: {review_csv.parent / 'review_summary.json'}\n"
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the exit code."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    d = SampleRule()
    ap.add_argument("--pre-dir", type=Path, default=None, help="default: $DATA/preprocessed/v<ver>")
    ap.add_argument("--images-dir", type=Path, default=None, help="default: $DATA/picai/images")
    ap.add_argument("--gland-dir", type=Path, default=None, help="default: picai_labels Bosma22b")
    ap.add_argument(
        "--out-dir", type=Path, default=None, help="default: $DATA/qc_review/v<ver>/<run_id>"
    )
    ap.add_argument("--keys", nargs="*", default=[], help="development-fold study keys to add")
    ap.add_argument("--only-keys", action="store_true", help="draw only --keys (no sampled groups)")
    ap.add_argument("--seed", type=int, default=d.seed, help=f"default {d.seed}")
    ap.add_argument("--n-truncated", type=int, default=d.n_truncated)
    ap.add_argument("--n-partial-dwi", type=int, default=d.n_partial_dwi)
    ap.add_argument("--n-oblique", type=int, default=d.n_oblique)
    ap.add_argument("--n-other", type=int, default=d.n_other)
    ap.add_argument("--slices", type=int, default=4, help="crop slices drawn per study")
    ap.add_argument(
        "--no-embed",
        action="store_true",
        help="link the figures from index.html instead of embedding them (smaller file; the "
        "browser then needs access to the studies/ folder)",
    )
    ap.add_argument(
        "--crop-only",
        action="store_true",
        help="skip the raw-image context row and the automated checks (no crop box shown)",
    )
    ap.add_argument(
        "--check-review", type=Path, default=None, help="validate a filled-in review.csv and exit"
    )
    args = ap.parse_args(argv)

    if args.check_review is not None:
        try:
            # one check command for both review files, told apart by the manifest (ADR-0013)
            from prostatedx.preprocess.spotcheck_nonexpert import check_any_review

            return check_any_review(args.check_review)
        except (OSError, ValueError, KeyError) as e:  # TestSetLockedError is an OSError
            sys.stderr.write(f"review not checked: {type(e).__name__}: {e}\n")
            return EXIT_INCOMPLETE
    if args.only_keys and not args.keys:
        ap.error("--only-keys needs --keys")
    cfg = PreprocessConfig()
    need_root = None in (args.pre_dir, args.out_dir) or (
        not args.crop_only and None in (args.images_dir, args.gland_dir)
    )
    root = data_root() if need_root else Path()
    sources = load_sources()
    pre = args.pre_dir or root / "preprocessed" / f"v{cfg.version}"
    images = glands = None
    if not args.crop_only:
        images = args.images_dir or root / sources["zenodo"]["picai_images"]["local_dir"]
        glands = args.gland_dir or root / sources["picai_labels"]["local_dir"] / GLAND_SUBDIR
    run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"
    out = args.out_dir or root / "qc_review" / f"v{cfg.version}" / run_id
    rule = SampleRule(args.n_truncated, args.n_partial_dwi, args.n_oblique, args.n_other, args.seed)
    try:
        manifest = run_spotcheck(
            pre,
            out,
            images_dir=images,
            gland_dir=glands,
            rule=rule,
            explicit_keys=args.keys,
            only_requested=args.only_keys,
            n_slices=args.slices,
            embed=not args.no_embed,
            run_id=run_id,
        )
    except (TestSetLockedError, ValueError, FileExistsError, FileNotFoundError) as e:
        sys.stderr.write(f"spot-check refused: {e}\n")
        return EXIT_INCOMPLETE
    sys.stdout.write(
        f"{len(manifest['studies'])} studies drawn: {manifest['groups']}\n"
        f"automated checks: {manifest['automated_checks']}\n"
        f"report:  {out / 'index.html'}\nreview:  {out / 'review.csv'}\n"
    )
    for d in manifest["not_drawn"]:
        sys.stdout.write(f"NOT DRAWN  {d['study_key']}: {d['error']}\n")
    bad = manifest["automated_checks"].get("fail") or manifest["not_drawn"]
    return EXIT_FAILED if bad else EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
