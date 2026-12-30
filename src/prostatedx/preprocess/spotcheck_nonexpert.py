"""Non-expert visual review of preprocessed studies (tier 2 of ADR-0013): ``python -m
prostatedx.preprocess.spotcheck_nonexpert`` (``make qc-spotcheck-nonexpert``).

For a reviewer who is **not a radiologist**. Every question can be answered from shapes,
positions and colours in the picture, without knowing where an organ ends: are the images
complete, is the drawn outline one shape, is it inside the drawn crop box, does it change
gradually, do the sequences overlay each other, is it free of large fluid-bright areas, does
the no-diffusion-data area stay outside it. Answers are ``yes``, ``no`` or ``unsure``;
``unsure`` is a valid answer and sends the study to the expert review (tier 3,
:mod:`prostatedx.preprocess.spotcheck`). Whether the outline is on the prostate, and whether
the whole gland is in the crop, is **not** asked here and is not established by this review.

A review has ``--max-studies`` (40) places (ADR-0013 amendment 3). Requested keys come first,
then the studies that ``make qc-auto`` flagged, rarest flag first, up to 40 minus ``--extra``
(7) places; the other places go to studies without a flag from the expert tool's seeded sample
(same rule and seed), chosen by a fixed rule. ``--all-candidates`` draws the whole seeded sample
with the targeted studies instead.
Each figure shows the full T2W with the crop box in three planes, crop
slices (always including the first and the last outlined slice) as T2W, ADC and HBV with the
outline and a T2W/ADC checkerboard, and the outlined area and the tier 1 fluid share per slice.

Guards as in the expert tool: development folds only (fold-4 keys refused outright),
label-blind (images, whole-gland mask, sidecar, and the tier 1 table and per-study cache; no
marksheet, label or lesion annotation), outputs outside the repository. Outputs under
``$PROSTATEDX_DATA/qc_review_nonexpert/v<version>/<run_id>/``: ``index.html``
(self-contained), ``studies/<key>.png``, ``review.csv``, ``manifest.json``.
``--submit <review.csv>`` (``make qc-review-check``) takes a filled review from anywhere, finds
the report it answers and checks it; ``--check-review <review.csv>`` checks one that is still in
its report's folder. Both write ``review_summary.json``.
``--merge-answers <old review.csv> --into <new review.csv>`` carries answers over.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import re
import secrets
import sys
import textwrap
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from prostatedx.data.manifests import data_root, load_sources
from prostatedx.preprocess.autoqc import FLAG_HELP, Thresholds, _cache_tag
from prostatedx.preprocess.config import PreprocessConfig
from prostatedx.preprocess.run import GLAND_SUBDIR
from prostatedx.preprocess.sidecar import code_version, file_sha256, write_json_atomic
from prostatedx.preprocess.spotcheck import (
    _CSS,
    C_CROP,
    C_FILL,
    C_GLAND,
    EXIT_FAILED,
    EXIT_INCOMPLETE,
    EXIT_OK,
    INK,
    INK_2,
    SampleRule,
    Selection,
    StudyView,
    _auto_text,
    _bare,
    _context_panel,
    _dev_keys,
    _e,
    _num,
    _outline,
    _passed,
    _window,
    add_context,
    axis_letters,
    load_crop,
    read_qc_table,
    read_review_csv,
    require_dev_keys,
    select_sample,
)
from prostatedx.utils.logging import get_logger, log_fields
from prostatedx.utils.test_lock import REPO_ROOT, TestSetLockedError

log = get_logger(__name__)

SCHEMA = 1
TIER = "nonexpert"
#: Studies in a review (ADR-0013 amendment 3; it was a cap of 60 candidates under amendment 2).
DEFAULT_MAX_STUDIES = 40
#: Places of a review kept for studies without a flag (the others go to requested and flagged
#: studies, :func:`select_nonexpert`); they are chosen by :func:`reduce_to_review` with
#: ``EXTRA_SEED``. Fixed before any review.
DEFAULT_EXTRA = 7
EXTRA_SEED = 20261221
#: The expert sample's groups, in the order the extra studies take one from each.
SEEDED_GROUPS = ("truncated", "partial_dwi", "oblique", "other")
#: Answer columns, copied by --merge-answers.
ANSWER_COLUMNS_EXTRA = ("notes", "reviewer", "review_completed")
#: Which picture a row was answered from: carried along with its answers, so one sheet can mix
#: reports. ``figure_run_id`` is the report's run id, which is also its folder name.
FIGURE_COLUMNS = ("image_file", "image_sha256", "figure_run_id")
NOTE_RULE = (
    "There is one notes column for all questions: start each part with its question number, "
    "for example 'Q4: bar much shorter at slice 12; Q6: bright blob top left'."
)
DEFAULT_SLICES = 6
TILE = 32  # checkerboard tile edge in voxels (16 mm at 0.5 mm)
#: The questions, in review order: (review.csv column, question, answer "no" when, where to
#: look). "yes" is always the good answer. None needs knowledge of anatomy (unit-tested).
QUESTIONS: tuple[tuple[str, str, str, str], ...] = (
    (
        "q1_images_complete",
        "Do T2W, ADC and HBV each show a picture on every row?",
        "a panel that is blank, all one grey, striped or scrambled. Not a 'no': a magenta area "
        "with a straight edge (the diffusion scan ends there); all-magenta ADC and HBV panels on "
        "rows that run unbroken from the first or the last row of the figure, in a study with "
        "the PARTIAL_DWI_COVERAGE warning (the diffusion scan stopped short; Q7 asks about it); "
        "or a black band across all columns (the crop reaches past the scanned area and is "
        "padded). An all-magenta row with a normal row above and below it, or one in a study "
        "without that warning, is a 'no'",
        "rows, columns T2W, ADC, HBV",
    ),
    (
        "q2_outline_one_shape",
        "On each row, is the yellow outline one closed shape (or no outline at all), without "
        "separate islands or holes?",
        "two or more separate yellow shapes on one row, a ring with a hole, a ragged or boxy "
        "outline. Where the outline is cut open by the edge of the picture, judge the rows that "
        "are not cut, and answer unsure if you cannot",
        "rows, T2W column",
    ),
    (
        "q3_outline_in_box",
        "Top row: are the yellow lines (solid and dashed) inside the cyan box in all three views?",
        "yellow crossing or outside the cyan line in any view (a CROP_TRUNCATES_GLAND warning "
        "predicts this)",
        "top row",
    ),
    (
        "q4_outline_changes_gradually",
        "In the bar chart on the right, do the grey bars change gradually from slice to slice, "
        "without a sudden jump, drop or gap?",
        "one bar much longer or shorter than the bars on both sides of it, a sudden step "
        "between neighbouring bars, two humps, or a missing bar in between. Not a 'no': bars "
        "that get shorter towards both ends, or that start or stop on a long bar. Do not compare "
        "the picture rows for this: they can skip slices, so a jump between rows proves nothing",
        "bar chart on the right (one bar per slice)",
    ),
    (
        "q5_sequences_overlay",
        "In the checkerboard column, do edges run on across the tile borders?",
        "edges that break or step sideways at the tile borders on most tiles. Tiles tinted "
        "magenta have no diffusion data, so edges stop there by design: judge the other tiles",
        "checkerboard column",
    ),
    (
        "q6_outline_free_of_fluid",
        "On ADC, is the inside of the yellow outline free of a large, uniformly white area?",
        "a uniformly white area on ADC that fills a large part of the outline (free fluid is "
        "white on ADC); small white dots do not count. Judge the picture: the blue dots beside "
        "the bars are the automated measurement, shown for comparison",
        "ADC column",
    ),
    (
        "q7_fill_outside_outline",
        "Does the magenta area (no diffusion data) stay outside the yellow outline? Answer yes "
        "when nothing is magenta.",
        "magenta inside the yellow outline, including a row whose ADC and HBV panels are all "
        "magenta (a PARTIAL_DWI_COVERAGE warning or FILL_IN_GLAND flag predicts this)",
        "ADC and HBV columns",
    ),
)
QUESTION_NAMES = tuple(q[0] for q in QUESTIONS)
ANSWERS = ("yes", "no", "unsure")
_ALIASES = {
    "y": "yes",
    "n": "no",
    "?": "unsure",
    "not sure": "unsure",
    "dont know": "unsure",
    "don't know": "unsure",
}
REVIEW_COLUMNS = (
    "study_key",
    "group",
    "selection_reason",
    "warnings",
    "tier1_flags",
    "automated_checks",
    "image_file",
    "image_sha256",
    "figure_run_id",
    *QUESTION_NAMES,
    "notes",
    "reviewer",
    "review_completed",
)
#: Columns a sheet must have to be checked or merged.
REQUIRED_COLUMNS = (*QUESTION_NAMES, "image_sha256", "figure_run_id", "review_completed")
NOT_ESTABLISHED = (
    "This review does not establish that the outline is on the prostate or that the whole gland "
    "is inside the crop. Those questions need a radiologist (tier 3, expert review: not "
    "performed)."
)
#: Situations the reviewer will meet on real data, and what to answer.
SPECIAL_CASES: tuple[str, ...] = (
    "The outline is cut open by the edge of a crop picture (warning CROP_TRUNCATES_GLAND): "
    "answer q3_outline_in_box 'no', judge q2_outline_one_shape on the rows that are not "
    "cut and q4_outline_changes_gradually on the bars. "
    "A bar counts only the outline inside the crop, so a cut slice has a shorter bar: if the only "
    "jump is at cut slices, or you cannot tell, answer unsure.",
    "A black band across all columns of a row: the crop reaches past the scanned area and is "
    "padded with zeros. This is expected and is not a 'no' for q1_images_complete.",
    "Magenta areas and flat tiles in the checkerboard: no diffusion data there (filled with a "
    "neutral value, ADR-0011). Judge q5_sequences_overlay on the other tiles.",
    "Whole ADC and HBV panels magenta on rows that run unbroken from the first or the last row "
    "of the figure, with a PARTIAL_DWI_COVERAGE warning: the diffusion scan stopped short of "
    "those slices. The row label may read e.g. 'slice 14 of 20': what counts is the figure's "
    "first or last row. That is not a 'no' for q1_images_complete; answer "
    "q7_fill_outside_outline 'no', since those rows have an outline.",
    "Brightness is scaled per study (1st to 99th percentile), so 'white' on ADC means the "
    "brightest part of this study, not a fixed fluid level. The blue dots on the bars are the "
    "measured fluid share from the automated checks.",
    "The rows always include the first and the last outlined slice, where outline errors are "
    "most likely, but can skip slices in between. The bars show every slice of the crop, dark for "
    "the slices drawn as rows.",
    "Slice order: the top row is the slice nearest the head when the scan geometry says so; "
    "the figure header says when the order could not be determined.",
)
#: A "no" that the study's own warning or tier 1 flag predicts: it confirms the warning and is
#: recorded as such, not as a new finding (question -> warnings or flags that predict it).
PREDICTED_NO: dict[str, frozenset[str]] = {
    "q3_outline_in_box": frozenset({"CROP_TRUNCATES_GLAND"}),
    "q7_fill_outside_outline": frozenset({"PARTIAL_DWI_COVERAGE", "FILL_IN_GLAND"}),
}
#: Questions about what the outline looks like. A "no" there is an observation an expert must
#: judge (a widening at the base can be correct), so it lists the study under needs_expert.
SHAPE_QUESTIONS = frozenset(
    {"q2_outline_one_shape", "q4_outline_changes_gradually", "q6_outline_free_of_fluid"}
)
NO_TIER1 = "tier 1 not used"
NOT_MEASURED = "not measured by tier 1"
HEADER_WRAP = 150  # characters per header line at the figure's width


# --------------------------------------------------------------------------- tier 1 input


def read_tier1(path: Path, dev_keys: frozenset[str] | None = None) -> dict[str, list[str]]:
    """``{study_key: [flag, ...]}`` from a ``qc_auto.csv`` (development-fold rows only).

    Rows of any other key are dropped as they are read; only ``study_key`` and ``flags`` are
    kept. Studies without a flag map to ``[]``.
    """
    dev = _dev_keys() if dev_keys is None else dev_keys
    out: dict[str, list[str]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            key = (row.get("study_key") or "").strip()
            if key in dev:
                out[key] = list(dict.fromkeys(x for x in (row.get("flags") or "").split(";") if x))
    return out


def tier1_version(tier1_csv: Path) -> str | None:
    """The preprocessing version recorded in the ``summary.json`` next to ``qc_auto.csv``."""
    summary = tier1_csv.parent / "summary.json"
    if not summary.exists():
        return None
    value = json.loads(summary.read_text()).get("preprocess_version")
    return None if value is None else str(value)


def flagged_counts(
    qc_rows: Sequence[Mapping[str, str]],
    tier1: Mapping[str, Sequence[str]],
    drawn: Sequence[str],
) -> dict[str, int]:
    """How many QC-passed development studies tier 1 flagged, how many of them are drawn in the
    report (whatever group drew them) and how many are not (cap, ``--only-keys`` or a failure
    to draw)."""
    passed = {r["study_key"] for r in qc_rows if _passed(r)}
    flagged = {k for k, flags in tier1.items() if flags and k in passed}
    shown = len(flagged & set(drawn))
    return {
        "n_flagged_total": len(flagged),
        "n_flagged_in_sample": shown,
        "n_flagged_left_out": len(flagged) - shown,
    }


def tier1_fluid_by_crop_slice(
    tier1_csv: Path, key: str, sidecar: Path, start_z: int, n_crop: int
) -> list[float | None] | None:
    """Tier 1 fluid share per **crop** slice of one study, from the ``qc-auto`` cache.

    The cache (``studies/<key>.json`` next to ``qc_auto.csv``) holds the share per slice of the
    full resampled T2W grid; crop slice ``i`` is full-grid slice ``start_z + i``. Returns None
    when there is no cache entry or it was made from another sidecar, tool version or set of
    thresholds (a stale cache is not shown). Slices outside the scanned volume or with too few
    measured voxels are None.
    """
    require_dev_keys([key])
    cache = tier1_csv.parent / "studies" / f"{key}.json"
    if not cache.exists() or not sidecar.exists():
        return None
    try:
        entry = json.loads(cache.read_text())
    except ValueError:
        return None
    if entry.get("sidecar_sha256") != file_sha256(sidecar):
        return None
    if entry.get("tag") != _cache_tag(Thresholds()):  # another tool version or thresholds
        return None
    full = entry.get("metrics", {}).get("fluid_share_by_slice")
    if not isinstance(full, list):
        return None
    out: list[float | None] = []
    for i in range(n_crop):
        z = start_z + i
        v = full[z] if 0 <= z < len(full) else None
        out.append(None if v is None else float(v))
    return out


def flag_words(flag: str) -> str:
    """A tier 1 flag in plain words."""
    return FLAG_HELP.get(flag, flag)


# --------------------------------------------------------------------------- selection


def select_nonexpert(
    qc_rows: Sequence[Mapping[str, str]],
    tier1: Mapping[str, Sequence[str]] | None,
    rule: SampleRule,
    explicit_keys: Sequence[str] = (),
    max_studies: int = DEFAULT_MAX_STUDIES,
    dev_keys: frozenset[str] | None = None,
    n_extra: int = DEFAULT_EXTRA,
) -> tuple[list[Selection], dict[str, int], frozenset[str]]:
    """The candidates of a review of ``max_studies`` studies, and which of them are targeted
    (ADR-0013 amendment 3).

    Candidates = the requested keys and the expert tool's seeded sample, then the targeted
    flagged studies that sample did not already draw. Targeted = every requested key, plus
    tier 1 flagged studies for the places left of ``max_studies - n_extra`` (33 of 40 by
    default), taken from **all** flagged QC-passed development studies, **rarest flag first**:
    a study is ranked by how many flagged studies share its rarest flag (fewest first), then by
    its number of flags (most first), then by study key. So a flag that few studies raise is
    seen before a common flag fills the places, and the review never grows with the number of
    flagged studies. A study that is not a QC-passed development row of ``qc_rows`` is never
    taken (a stale tier 1 table can name one). Requested keys are never dropped, even when
    there are more of them than places. Deterministic for a given QC table, tier 1 table, rule
    and seed.

    Returns the candidates, the flagged-study counts over the candidates (``n_flagged_total``,
    ``n_flagged_in_sample``, ``n_flagged_left_out``) and the targeted keys.
    """
    if n_extra < 0:
        raise ValueError("n_extra must be >= 0")
    chosen = select_sample(qc_rows, rule, explicit_keys, dev_keys)
    requested = [s.key for s in chosen if s.group == "requested"]
    counts = {"n_flagged_total": 0, "n_flagged_in_sample": 0, "n_flagged_left_out": 0}
    if not tier1:
        return chosen, counts, frozenset(requested)
    passed = {r["study_key"]: r for r in qc_rows if _passed(r)}
    flagged_all = {k for k, flags in tier1.items() if flags and k in passed}
    freq = Counter(f for k in flagged_all for f in set(tier1[k]))
    ranked = sorted(
        flagged_all - set(requested),
        key=lambda k: (min(freq[f] for f in tier1[k]), -len(tier1[k]), k),
    )
    top = ranked[: max(0, max_studies - n_extra - len(requested))]
    taken = {s.key for s in chosen}
    for key in top:
        if key not in taken:
            reason = f"flagged by the automated checks ({len(tier1[key])}): " + ";".join(tier1[key])
            chosen.append(Selection(key, "auto_flagged", reason, passed[key]))
    require_dev_keys([s.key for s in chosen], dev_keys)
    in_sample = len(flagged_all & {s.key for s in chosen})
    counts.update(
        n_flagged_total=len(flagged_all),
        n_flagged_in_sample=in_sample,
        n_flagged_left_out=len(flagged_all) - in_sample,
    )
    return chosen, counts, frozenset(requested) | frozenset(top)


def _ranked(keys: Sequence[str], seed: int, stage: int) -> list[str]:
    """Keys in a seeded random order that never changes with library versions: sorted by
    ``sha256(f"{seed}:{stage}:{key}")``."""
    return sorted(keys, key=lambda k: hashlib.sha256(f"{seed}:{stage}:{k}".encode()).hexdigest())


def reduce_to_review(
    candidates: Sequence[Selection],
    tier1: Mapping[str, Sequence[str]] | None,
    n_extra: int = DEFAULT_EXTRA,
    seed: int = EXTRA_SEED,
    targeted_keys: frozenset[str] | None = None,
    size: int | None = None,
) -> list[Selection]:
    """The review sample: every targeted candidate plus some others, label-blind, in candidate
    order.

    With ``targeted_keys`` and ``size`` (ADR-0013 amendment 3, the rule in use): targeted = those
    keys (from :func:`select_nonexpert`), the others are drawn only from candidates **without**
    a tier 1 flag, and there are ``size`` minus the targeted count of them, so the review has
    ``size`` studies whenever the candidates allow (7 others of 40 when 33 are targeted, more
    when fewer studies are flagged; ``n_extra`` is then not used here, it set the targeted
    places). Without them (amendment 2, the rule B's first review was drawn by): targeted =
    requested by key or flagged by tier 1, whatever group drew it, plus ``n_extra`` others.

    The others: first one from each group present (``SEEDED_GROUPS`` order, then any other
    group by name), the first key of that group ranked by :func:`_ranked` with stage ``i``
    (its position in that order); then the first of the keys left, ranked with stage
    ``n_groups``. A hash, not a random generator, so the draw is the same on every machine and
    library version. The candidates are drawn as before, so the review sample is always a
    subset of the full candidate report.
    """
    if n_extra < 0:
        raise ValueError("n_extra must be >= 0")

    def flagged(sel: Selection) -> bool:
        return bool(tier1 and tier1.get(sel.key))

    def targeted(sel: Selection) -> bool:
        if targeted_keys is not None:
            return sel.key in targeted_keys
        return sel.group == "requested" or flagged(sel)

    rest = [c for c in candidates if not targeted(c)]
    if targeted_keys is not None:
        rest = [c for c in rest if not flagged(c)]
    if size is not None:
        n_extra = max(0, size - sum(1 for c in candidates if targeted(c)))
    groups = [g for g in SEEDED_GROUPS if any(c.group == g for c in rest)]
    groups += sorted({c.group for c in rest} - set(groups))
    extra: list[str] = []
    for i, g in enumerate(groups):
        if len(extra) >= n_extra:
            break
        extra.append(_ranked([c.key for c in rest if c.group == g], seed, i)[0])
    pool = [c.key for c in rest if c.key not in set(extra)]
    extra += _ranked(pool, seed, len(groups))[: max(0, n_extra - len(extra))]
    keep = set(extra)
    return [c for c in candidates if targeted(c) or c.key in keep]


# --------------------------------------------------------------------------- drawing


def _unit(arr: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    lo, hi = window
    out: np.ndarray = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return out


def checkerboard(a: np.ndarray, b: np.ndarray, tile: int = TILE) -> np.ndarray:
    """2-D image taking ``a`` on the even tiles and ``b`` on the odd tiles (same shape)."""
    return np.where(tile_parity(a.shape, tile), b, a)


def tile_parity(shape: tuple[int, ...], tile: int = TILE) -> np.ndarray:
    """True on the odd tiles of a checkerboard of ``shape`` (the tiles that show ``b``)."""
    yy, xx = np.indices(shape[:2])
    out: np.ndarray = ((yy // tile) + (xx // tile)) % 2 == 1
    return out


def head_end(direction: Sequence[float]) -> str | None:
    """Which crop slice is nearest the head: ``"last"``, ``"first"`` or None when the slice
    axis is not mainly head-feet (orientation letters from the direction matrix, LPS)."""
    low, high = axis_letters(direction, 2)
    if (low, high) == ("I", "S"):
        return "last"
    if (low, high) == ("S", "I"):
        return "first"
    return None


def detail_slices(gland: np.ndarray, n: int) -> list[int]:
    """``n`` distinct z indices spread over the outline's extent, **including** the first and
    the last outlined slice (the whole crop when there is no outline). ``gland`` is (z, y, x).
    """
    nz = gland.shape[0]
    zs = np.flatnonzero(gland.reshape(nz, -1).any(axis=1))
    lo, hi = (int(zs[0]), int(zs[-1])) if zs.size else (0, nz - 1)
    n = max(1, min(n, hi - lo + 1))
    return sorted({round(float(p)) for p in np.linspace(lo, hi, n)})


def _wrap(text: str, width: int = HEADER_WRAP) -> list[str]:
    return textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=False) or [""]


def render_study(
    view: StudyView,
    selection: Selection,
    path: Path,
    flags: Sequence[str] | None,
    cfg: PreprocessConfig,
    fluid: Sequence[float | None] | None = None,
    fluid_threshold: float | None = None,
    n_slices: int = DEFAULT_SLICES,
    tier1_used: bool = True,
) -> Path:
    """Draw one study's non-expert figure to ``path`` (PNG). Needs the context of
    :func:`spotcheck.add_context` (full T2W grid and DWI fill masks).

    Top row: the full resampled T2W in three planes with the outline (solid = this slice,
    dashed = silhouette) and the cyan crop box. Below, one row per detail slice (head end at
    the top when the geometry says which end that is): T2W, ADC and HBV with the yellow
    outline (magenta = outside the DWI field of view, neutrally filled) and a T2W/ADC
    checkerboard without outline (ADC tiles with no diffusion data tinted magenta). Right: the
    outlined area of every crop slice (bars, drawn slices darker) and the tier 1 fluid share
    per slice (blue dots; dotted line = the tier 1 per-slice limit). ``flags`` = tier 1 flags
    (None = this study was not measured by tier 1, or ``tier1_used`` is False).
    """
    if view.context_t2w is None or view.fill is None:
        raise ValueError(f"{view.key}: the non-expert figure needs the raw-image context")
    nz = view.gland.shape[0]
    slices = detail_slices(view.gland, n_slices)
    end = head_end(view.direction)
    if end == "last":
        slices = slices[::-1]
    fill = view.fill
    sy, sx = view.spacing_zyx[1], view.spacing_zyx[2]

    side = view.sidecar
    warnings = ", ".join(dict.fromkeys(side.get("qc", {}).get("warnings", []))) or "none"
    if not tier1_used:
        flag_text = "Automated checks (make qc-auto): not used for this report"
    elif flags is None:
        flag_text = "Automated checks (make qc-auto): this study was not measured by tier 1"
    elif flags:
        flag_text = "Automated checks flagged: " + "; ".join(flag_words(f) for f in flags) + "."
    else:
        flag_text = "Automated checks (make qc-auto): no flag"
    order = {
        "last": "Top crop row = nearest the head.",
        "first": "Top crop row = nearest the head.",
        None: "Slice order: the slice axis is not mainly head-feet, so which end is the head "
        "is not shown.",
    }[end]
    header: list[tuple[str, float, str, str]] = [
        (
            f"{view.key}   ·   non-expert review (tier 2)   ·   group: {selection.group}",
            12,
            INK,
            "bold",
        )
    ]
    for text, color in (
        (f"Why selected: {selection.reason}", INK_2),
        (f"Preprocessing warnings: {warnings}", INK_2),
        (flag_text, INK),
        (
            "Yellow = whole-gland outline (AI-derived, not verified by a radiologist). Cyan = "
            "crop box. Magenta = no diffusion data (neutral fill). " + order + " Organ "
            "identity is not judged in this review. Research use only.",
            INK_2,
        ),
    ):
        header += [(line, 9, color, "normal") for line in _wrap(text)]
    head_in = 0.3 + 0.2 * len(header)

    cell = 2.9
    heights = [1.15] + [1.0] * len(slices)
    fig_h = cell * sum(heights) + head_in + 0.6
    fig_w = 4 * cell + 2.6
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=100, facecolor="white")
    gs = fig.add_gridspec(
        len(heights),
        5,
        height_ratios=heights,
        width_ratios=[1, 1, 1, 1, 0.8],
        left=0.03,
        right=0.955,
        top=1 - head_in / fig_h,
        bottom=0.5 / fig_h,
        hspace=0.1,
        wspace=0.07,
    )
    cz, cy, cx = cfg.crop_zyx
    sx0, sy0, sz0 = view.start_xyz
    for c, (plane, index, title) in enumerate(
        (
            (0, sz0 + cz // 2, "Q3  Full T2W, axial"),
            (2, sx0 + cx // 2, "Q3  Full T2W, sagittal"),
            (1, sy0 + cy // 2, "Q3  Full T2W, coronal"),
        )
    ):
        _context_panel(fig.add_subplot(gs[0, c]), view, plane, index, cfg.crop_zyx, title)
    note = fig.add_subplot(gs[0, 3:5])
    note.axis("off")
    note.text(
        0.02,
        0.5,
        "Q3: is all yellow (solid and dashed)\ninside the cyan box in all three views?\n\n"
        "Sagittal and coronal: S = head end, I = feet end.\n"
        "Rows below: crop slices.\nBars: outlined area of every slice.",
        fontsize=10,
        color=INK,
        va="center",
    )

    windows = {
        name: _window(view.channels[name], ~fill[name] if name in fill else None)
        for name in ("t2w", "adc", "hbv")
    }
    odd = tile_parity(view.gland.shape[1:])
    titles = {"t2w": "Q1 Q2  T2W", "adc": "Q1 Q6 Q7  ADC", "hbv": "Q1 Q7  HBV"}
    for r, z in enumerate(slices, start=1):
        for c, name in enumerate(("t2w", "adc", "hbv")):
            ax = fig.add_subplot(gs[r, c])
            lo, hi = windows[name]
            ax.imshow(
                view.channels[name][z], cmap="gray", vmin=lo, vmax=hi, interpolation="nearest"
            )
            if name in fill and fill[name][z].any():
                tint = np.zeros((*fill[name][z].shape, 4), dtype=np.float32)
                tint[fill[name][z]] = (*mpl.colors.to_rgb(C_FILL), 0.35)
                ax.imshow(tint, interpolation="nearest")
                _outline(ax, fill[name][z], C_FILL, linewidths=0.8)
            _outline(ax, view.gland[z], C_GLAND, linewidths=1.3)
            _bare(ax, titles[name] if r == 1 else "")
            if c == 0:
                ax.set_ylabel(f"slice {z + 1} of {nz}", fontsize=9, color=INK)
        ax = fig.add_subplot(gs[r, 3])
        board = checkerboard(
            _unit(view.channels["t2w"][z], windows["t2w"]),
            _unit(view.channels["adc"][z], windows["adc"]),
        )
        rgb = np.repeat(board[..., None], 3, axis=2)
        no_dwi = fill.get("adc", np.zeros_like(view.gland))[z] & odd
        rgb[no_dwi] = 0.65 * rgb[no_dwi] + 0.35 * np.asarray(mpl.colors.to_rgb(C_FILL))
        ax.imshow(rgb, interpolation="nearest")
        _bare(ax, "Q5  Checkerboard: T2W and ADC tiles" if r == 1 else "")

    # outlined area of every crop slice, head at the top like the rows
    areas = view.gland.reshape(nz, -1).sum(axis=1) * sy * sx / 100.0  # cm^2
    ax = fig.add_subplot(gs[1:, 4])
    ys = np.arange(nz)
    ax.barh(ys, areas, color=["#3a3a3a" if z in slices else "#b9b9b9" for z in ys], height=0.8)
    ax.set_ylim((nz - 0.4, -0.6) if end != "last" else (-0.6, nz - 0.4))
    ax.yaxis.tick_right()
    ax.set_yticks(ys)
    ax.set_yticklabels([str(z + 1) for z in ys], fontsize=7)
    ax.set_xlim(0, max(float(areas.max()), 1e-3) * 1.08)
    ax.set_xlabel("outlined area, cm² (grey bars)", fontsize=8, color=INK)
    ax.set_title("Q4  Area per slice", fontsize=9, color=INK, loc="left")
    ax.tick_params(axis="x", labelsize=7)
    for s in ("top", "left"):
        ax.spines[s].set_visible(False)
    if fluid is not None:
        twin = ax.twiny()
        pts = [(float(v), int(z)) for z, v in enumerate(fluid) if v is not None]
        twin.plot([p[0] for p in pts], [p[1] for p in pts], "o", color="#1f6fd1", markersize=4)
        twin.set_xlim(0, 1)
        twin.set_ylim(ax.get_ylim())
        if fluid_threshold is not None:
            twin.axvline(fluid_threshold, color="#1f6fd1", linestyle=":", linewidth=1)
        twin.set_xlabel("fluid share (blue dots, automated)", fontsize=8, color="#1f6fd1")
        twin.tick_params(axis="x", labelsize=7, colors="#1f6fd1")
        twin.spines["left"].set_visible(False)
    else:
        ax.text(
            0.0, 1.06, "fluid share: not available", transform=ax.transAxes, fontsize=8,
            color=INK_2,
        )  # fmt: skip
    if end is not None:
        ax.set_ylabel("top = toward head, bottom = toward feet", fontsize=8, color=INK)
        ax.yaxis.set_label_position("right")

    y = 1 - 0.2 / fig_h
    for text, size, color, weight in header:
        fig.text(0.03, y, text, fontsize=size, color=color, fontweight=weight, va="top")
        y -= (0.3 if size > 10 else 0.2) / fig_h
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="png", facecolor="white")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- drawn examples


def _phantom(dx: int = 0, n: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """A drawn picture (body, a darker inner disc) and the inner disc's mask; not patient data."""
    yy, xx = np.indices((n, n))
    body = np.hypot((yy - n / 2) / 0.8, xx - n / 2) < n * 0.44
    inner = np.hypot(yy - n / 2, xx - n / 2 - dx) < n * 0.18
    noise = np.random.default_rng(0).normal(0, 0.04, (n, n))
    pic = np.where(inner, 0.45, np.where(body, 0.7, 0.05)) + noise
    return pic, inner


def _example(draw: Callable[[Any, bool], None]) -> bytes:
    fig, axes = plt.subplots(1, 2, figsize=(3.6, 1.9), dpi=100, facecolor="white")
    for ax, good in ((axes[0], True), (axes[1], False)):
        draw(ax, good)
        ax.set_title("yes" if good else "no", fontsize=9, color=INK, loc="left")
    fig.tight_layout(pad=0.3)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def example_pngs() -> dict[str, bytes]:
    """One drawn (not real) example per question: the left panel a 'yes', the right a 'no'."""
    pic, inner = _phantom()

    def picture(ax: Any, show: np.ndarray) -> None:
        ax.imshow(show, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])

    def images(ax: Any, good: bool) -> None:
        stripes = (np.indices(pic.shape)[1] // 6 % 2).astype(float)
        picture(ax, pic if good else stripes)

    def one_shape(ax: Any, good: bool) -> None:
        picture(ax, pic)
        mask = inner.copy()
        if not good:
            yy, xx = np.indices(mask.shape)
            mask |= np.hypot(yy - 30, xx - 95) < 9
        _outline(ax, mask, C_GLAND, linewidths=1.3)

    def in_box(ax: Any, good: bool) -> None:
        picture(ax, pic)
        _outline(ax, inner, C_GLAND, linewidths=1.3)
        x0, w = (28.0, 72.0) if good else (52.0, 60.0)
        ax.add_patch(Rectangle((x0, 28), w, 72, fill=False, edgecolor=C_CROP, linewidth=1.4))

    def gradual(ax: Any, good: bool) -> None:
        z = np.arange(12)
        areas = np.sin(np.pi * (z + 0.5) / 12) * 10
        if not good:
            areas[7:] = areas[7:] * 0.4
            areas[9] = 8.0
        ax.barh(z, areas, color="#3a3a3a", height=0.8)
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])

    def overlay(ax: Any, good: bool) -> None:
        moved, _ = _phantom(0 if good else 12)
        picture(ax, checkerboard(pic, 1.0 - moved, tile=32))

    def fluid(ax: Any, good: bool) -> None:
        adc = pic.copy()
        if not good:
            yy, xx = np.indices(adc.shape)
            adc[(np.hypot(yy - 64, xx - 70) < 16)] = 1.0
        picture(ax, adc)
        _outline(ax, inner, C_GLAND, linewidths=1.3)

    def fill_out(ax: Any, good: bool) -> None:
        picture(ax, pic)
        xx = np.indices(pic.shape)[1]
        m = xx > (110 if good else 70)
        tint = np.zeros((*m.shape, 4), dtype=np.float32)
        tint[m] = (*mpl.colors.to_rgb(C_FILL), 0.4)
        ax.imshow(tint, interpolation="nearest")
        _outline(ax, inner, C_GLAND, linewidths=1.3)

    draw = {
        "q1_images_complete": images,
        "q2_outline_one_shape": one_shape,
        "q3_outline_in_box": in_box,
        "q4_outline_changes_gradually": gradual,
        "q5_sequences_overlay": overlay,
        "q6_outline_free_of_fluid": fluid,
        "q7_fill_outside_outline": fill_out,
    }
    return {name: _example(draw[name]) for name in QUESTION_NAMES}


# --------------------------------------------------------------------------- report files


def review_row(
    view: StudyView,
    sel: Selection,
    image: Path,
    out_dir: Path,
    flags: Sequence[str] | None,
    run_id: str,
    tier1_used: bool = True,
) -> dict[str, str]:
    """One ``review.csv`` row: facts filled in, the reviewer's columns left empty."""
    if not tier1_used:
        flag_text = NO_TIER1
    elif flags is None:
        flag_text = NOT_MEASURED
    else:
        flag_text = ";".join(flags)
    row = dict.fromkeys(REVIEW_COLUMNS, "")
    row.update(
        study_key=view.key,
        group=sel.group,
        selection_reason=sel.reason,
        warnings=";".join(dict.fromkeys(view.sidecar.get("qc", {}).get("warnings", []))),
        tier1_flags=flag_text,
        automated_checks=_auto_text(view),
        image_file=image.relative_to(out_dir).as_posix(),
        image_sha256=file_sha256(image),
        figure_run_id=run_id,
    )
    return row


def _review_note(manifest: Mapping[str, Any]) -> str:
    red = manifest.get("review_sample")
    if not red:
        return "All candidates are shown."
    return (
        f"Of the {red['n_candidates']} candidates, this report shows the requested and flagged "
        f"studies that were given a place ({red['n_targeted']}) and {red['n_extra']} others "
        f"without a flag: one at random from each sample group, then the rest at random (seed "
        f"{red['seed']}, ADR-0013 amendment {red.get('amendment', 2)})."
    )


def write_html(path: Path, manifest: Mapping[str, Any], rows: Sequence[Mapping[str, str]]) -> None:
    """Self-contained report: instructions, the questions with drawn examples, every figure.
    Static: no scripts, no external resources, figures embedded as data URIs."""
    folder = path.parent
    examples = example_pngs()
    q_rows = "".join(
        f"<tr><td class='num'>Q{i}</td><td><code>{_e(name)}</code></td><td>{_e(q)}<br>"
        f"<span class='small'>Look at: {_e(where)}</span></td><td>{_e(bad)}</td>"
        f"<td><img alt='drawn example for {_e(name)}' style='max-width:260px' "
        f"src='data:image/png;base64,{base64.b64encode(examples[name]).decode('ascii')}'></td>"
        "</tr>"
        for i, (name, q, bad, where) in enumerate(QUESTIONS, 1)
    )
    fl = manifest["flagged"]
    tier1_note = (
        "Tier 1 (<code>make qc-auto</code>) was not used for this report."
        if fl is None
        else f"Tier 1 flagged {_e(fl['n_flagged_total'])} QC-passed development studies; "
        f"{_e(fl['n_flagged_in_sample'])} are in this report and {_e(fl['n_flagged_left_out'])} "
        f"are not (a review has {_e(manifest['max_studies'])} places, <code>--only-keys</code>, "
        "or a study that could not be drawn)."
    )
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        f"<title>Non-expert QC review {_e(manifest['run_id'])}</title><style>{_CSS}</style>",
        "</head><body>",
        "<h1>Non-expert QC review (tier 2)</h1>",
        f"<p class='meta'>Run <code>{_e(manifest['run_id'])}</code> &middot; preprocessing "
        f"v{_e(manifest['preprocess_version'])} &middot; code "
        f"<code>{_e(str(manifest['code'].get('git_sha'))[:12])}</code>"
        f"{' (dirty tree)' if manifest['code'].get('git_dirty') else ''} &middot; seed "
        f"{_e(manifest['rule']['seed'])} &middot; {len(rows)} development-fold studies</p>",
        f"<div class='notice'><b>What this review is not.</b> {_e(NOT_ESTABLISHED)} "
        "You are not asked to recognise the prostate, the bladder or any other organ. Research "
        "use only; not for clinical use. Development folds 0&ndash;3 only (fold 4 and "
        "Prostate158 are locked and never drawn). Label-blind: no csPCa label or lesion "
        "annotation is read or shown. Contains derived image data: do not commit or share.</div>",
        "<h2>How to answer</h2>",
        "<ol><li>Open <code>review.csv</code> (in this folder) in a spreadsheet.</li>"
        "<li>For every study below, answer each question with <code>yes</code>, <code>no</code> "
        "or <code>unsure</code>. <code>unsure</code> is a proper answer: it sends the study to "
        "an expert. When in doubt, answer <code>unsure</code>.</li>"
        "<li>Notes are optional. One on a <code>no</code> or <code>unsure</code> (which slice, "
        f"what you saw) helps a later expert find it. {_e(NOTE_RULE)}</li>"
        "<li>Fill in <code>reviewer</code> and <code>review_completed</code> (the day you "
        "finished the row, YYYY-MM-DD) on every row, save as CSV, then run the check command at "
        "the end of this page.</li></ol>",
        "<table><tr><th>#</th><th>Column</th><th>Question (yes = fine)</th>"
        "<th>Answer no when you see</th><th>Drawn example (not patient data)</th></tr>"
        f"{q_rows}</table>",
        "<p class='small'>The checkerboard shows T2W on half of the tiles and ADC on the other "
        "half, with no outline. The two scans have different brightness, so tiles differ in "
        "grey; only look at whether edges continue.</p>",
        "<h2>Situations you will meet</h2><ul>",
        *(f"<li>{_e(s)}</li>" for s in SPECIAL_CASES),
        "</ul>",
        "<h2>How the sample was drawn</h2>",
        "<p class='small'>The expert report's seeded sample (same rule and seed "
        f"{_e(manifest['rule']['seed'])}: {_e(manifest['rule']['n_truncated'])} truncated, "
        f"{_e(manifest['rule']['n_partial_dwi'])} partial DWI, "
        f"{_e(manifest['rule']['n_oblique'])} oblique, {_e(manifest['rule']['n_other'])} other), "
        "plus requested keys, then the studies tier 1 flagged, rarest flag first (then most flags, "
        f"then study key), for a review of {_e(manifest['max_studies'])} studies. {tier1_note} "
        f"{_e(_review_note(manifest))}</p>",
        "<h2>Studies</h2><table><tr><th>#</th><th>Study</th><th>Group</th>"
        "<th>Tier 1 flags</th><th>Automated grid checks</th></tr>",
    ]
    cls = {"pass": "ok", "fail": "bad", "na": "na"}
    for n, r in enumerate(rows, 1):
        parts.append(
            f"<tr><td class='num'>{n}</td><td><a href='#s-{_e(r['study_key'])}'>"
            f"{_e(r['study_key'])}</a></td><td>{_e(r['group'])}</td>"
            f"<td>{_e(r['tier1_flags'].replace(';', ', ')) or 'none'}</td>"
            f"<td class='{cls[r['automated_checks']]}'>{_e(r['automated_checks'])}</td></tr>"
        )
    parts.append("</table>")
    if manifest["not_drawn"]:
        items = "".join(
            f"<li><code>{_e(d['study_key'])}</code> [{_e(d['group'])}]: {_e(d['error'])}</li>"
            for d in manifest["not_drawn"]
        )
        parts.append(f"<div class='notice'><b>Selected but not drawn</b><ul>{items}</ul></div>")
    for n, r in enumerate(rows, 1):
        data = base64.b64encode((folder / r["image_file"]).read_bytes()).decode("ascii")
        flags = [f for f in r["tier1_flags"].split(";") if f]
        flag_html = (
            "<ul class='small'>"
            + "".join(f"<li><code>{_e(f)}</code>: {_e(flag_words(f))}</li>" for f in flags)
            + "</ul>"
            if flags and r["tier1_flags"] not in (NO_TIER1, NOT_MEASURED)
            else f"<p class='small'>Tier 1 flags: {_e(r['tier1_flags'] or 'none')}</p>"
        )
        parts += [
            f"<section id='s-{_e(r['study_key'])}'><h2>{n}. <code>{_e(r['study_key'])}</code> "
            f"<span class='small'>[{_e(r['group'])}]</span></h2>",
            f"<p class='small'>{_e(r['selection_reason'])} &middot; preprocessing warnings: "
            f"{_e(r['warnings'].replace(';', ', ') or 'none')}</p>",
            flag_html,
            f"<img loading='lazy' alt='review figure {_e(r['study_key'])}' "
            f"src='data:image/png;base64,{data}'>"
            f"<p class='small'>File: <code>{_e(r['image_file'])}</code></p></section>",
        ]
    parts += [
        "<h2>When you are done</h2>",
        "<p>From the repository folder on the host (not inside <code>make shell</code>), with the "
        "path of your saved sheet, wherever it is:</p>",
        "<pre><code>make qc-review-check REVIEW=~/Downloads/review.csv</code></pre>",
        "</body></html>\n",
    ]
    path.write_text("".join(parts), encoding="utf-8")


def run_nonexpert(
    pre_dir: Path,
    out_dir: Path,
    *,
    images_dir: Path,
    gland_dir: Path,
    tier1_csv: Path | None,
    rule: SampleRule | None = None,
    explicit_keys: Sequence[str] = (),
    only_requested: bool = False,
    max_studies: int = DEFAULT_MAX_STUDIES,
    n_slices: int = DEFAULT_SLICES,
    run_id: str | None = None,
    n_extra: int | None = DEFAULT_EXTRA,
) -> dict[str, Any]:
    """Select, draw and write the non-expert report into ``out_dir`` (new or empty folder).

    ``tier1_csv`` = None runs without the automated flags (the sample is then the seeded one
    only, and the figures say so). The tier 1 table must come from the same preprocessing
    version. ``n_extra`` reduces the candidates to the review sample (:func:`reduce_to_review`;
    None keeps every candidate; never applied with ``only_requested``). Returns the manifest
    (also ``manifest.json``).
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
    qc_rows = read_qc_table(table, dev)
    tier1 = None
    if tier1_csv is not None:
        version = tier1_version(tier1_csv)
        if version is None:
            raise ValueError(
                f"no summary.json with a preprocessing version next to {tier1_csv}: run make "
                "qc-auto again"
            )
        if version != cfg.version:
            raise ValueError(
                f"{tier1_csv} was made for preprocessing v{version}, not v{cfg.version}: run "
                "make qc-auto again"
            )
        tier1 = read_tier1(tier1_csv, dev)
    chosen, _, targeted_keys = select_nonexpert(
        qc_rows,
        tier1,
        rule,
        explicit_keys,
        0 if only_requested else max_studies,
        dev,
        DEFAULT_EXTRA if n_extra is None else n_extra,
    )
    if not chosen:
        raise ValueError("the sample is empty (no QC-passed development studies match)")
    review_sample = None
    if n_extra is not None and not only_requested:
        candidates = chosen
        chosen = reduce_to_review(
            candidates, tier1, n_extra, targeted_keys=targeted_keys, size=max_studies
        )
        n_targeted = sum(1 for c in chosen if c.key in targeted_keys)
        review_sample = {
            "rule": "max_studies places: every requested key, then flagged studies (rarest "
            "flag first) up to max_studies - extra places; the other places go to unflagged "
            "studies of the seeded sample: one from each sample group, then the rest, ranked "
            "by sha256(seed:stage:key) (ADR-0013 amendment 3)",
            "amendment": 3,
            "places_for_others": n_extra,
            "n_candidates": len(candidates),
            "n_targeted": n_targeted,
            "n_extra": len(chosen) - n_targeted,
            "seed": EXTRA_SEED,
            "candidates": [{"study_key": c.key, "group": c.group} for c in candidates],
        }
    run_id = run_id or f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    # drawn only while tier 1 has a per-slice fluid limit (a measurement, not a flag, otherwise)
    limit = getattr(Thresholds(), "max_slice_fluid_share", None)
    fluid_limit = None if limit is None else float(limit)
    review: list[dict[str, str]] = []
    studies: list[dict[str, Any]] = []
    not_drawn: list[dict[str, str]] = []
    for n, sel in enumerate(chosen, 1):
        flags = None if tier1 is None or sel.key not in tier1 else list(tier1[sel.key])
        try:
            view = load_crop(pre_dir, sel.key, cfg)
            add_context(view, pre_dir, images_dir, gland_dir, cfg)
            fluid = None
            if tier1_csv is not None:
                fluid = tier1_fluid_by_crop_slice(
                    tier1_csv, sel.key, pre_dir / f"{sel.key}.json", view.start_xyz[2],
                    view.gland.shape[0],
                )  # fmt: skip
            image = render_study(
                view,
                sel,
                out_dir / "studies" / f"{sel.key}.png",
                flags,
                cfg,
                fluid,
                fluid_limit,
                n_slices,
                tier1 is not None,
            )
        except TestSetLockedError:
            raise
        except Exception as e:  # one unreadable study must not lose the report
            not_drawn.append({"study_key": sel.key, "group": sel.group, "error": str(e)[:300]})
            log.error("non-expert figure not drawn", extra=log_fields(study=sel.key, n=n))
            continue
        row = review_row(view, sel, image, out_dir, flags, run_id, tier1 is not None)
        review.append(row)
        studies.append(
            {
                "study_key": sel.key,
                "group": sel.group,
                "selection_reason": sel.reason,
                "warnings": row["warnings"].split(";") if row["warnings"] else [],
                "tier1_flags": flags,
                "fluid_shown": fluid is not None,
                "image_file": row["image_file"],
                "image_sha256": row["image_sha256"],
                "checks": view.checks,
            }
        )
        log.info("non-expert figure", extra=log_fields(study=sel.key, n=n, of=len(chosen)))
    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "tier": TIER,
        "run_id": run_id,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "preprocess_version": cfg.version,
        "code": code_version(),
        "rule": asdict(rule),
        "max_studies": max_studies,
        "review_sample": review_sample,
        "requested_keys": list(explicit_keys),
        "label_blind": True,
        "cohort": "PI-CAI development folds 0-3 (fold 4 and Prostate158 never drawn)",
        "not_established": NOT_ESTABLISHED,
        "expert_review": "not performed",
        "questions": [
            {"name": n_, "question": q, "no_when": bad, "look_at": where}
            for n_, q, bad, where in QUESTIONS
        ],
        "qc_table_sha256": file_sha256(table),
        "tier1_table_sha256": file_sha256(tier1_csv) if tier1_csv is not None else None,
        "flagged": flagged_counts(qc_rows, tier1, [s["study_key"] for s in studies])
        if tier1 is not None
        else None,
        "groups": dict(Counter(s["group"] for s in studies)),
        "not_drawn": not_drawn,
        "studies": studies,
    }
    # the review template is written last: its presence means the report is complete
    write_json_atomic(out_dir / "manifest.json", manifest)
    write_html(out_dir / "index.html", manifest, review)
    with (out_dir / "review.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_COLUMNS)
        w.writeheader()
        w.writerows(review)
    return manifest


# --------------------------------------------------------------------------- review check


def _answer(value: str) -> str:
    v = value.strip().lower().rstrip(".")
    return _ALIASES.get(v, v)


def _require_columns(rows: Sequence[Mapping[str, str]], what: str) -> None:
    missing = [c for c in REQUIRED_COLUMNS if not rows or c not in rows[0]]
    if missing:
        raise ValueError(f"{what} lacks the columns {', '.join(missing)}")


def _sibling_reports(folder: Path) -> dict[str, tuple[Path, dict[str, Any]]]:
    """``{run_id: (folder, manifest)}`` of the non-expert reports next to ``folder`` (the same
    preprocessing version), itself included."""
    out: dict[str, tuple[Path, dict[str, Any]]] = {}
    for path in [folder / "manifest.json", *sorted(folder.parent.glob("*/manifest.json"))]:
        m = json.loads(path.read_text())
        if m.get("tier") == TIER:
            out.setdefault(str(m["run_id"]), (path.parent, m))
    return out


def _figure_problem(
    row: Mapping[str, str], reports: Mapping[str, tuple[Path, Mapping[str, Any]]]
) -> str | None:
    """What is wrong with the picture a row names (``figure_run_id``, ``image_sha256``), or None:
    that report must have drawn the study, with this hash, and the file must be unchanged."""
    run_id = row.get("figure_run_id", "")
    if run_id not in reports:
        return f"figure_run_id is '{run_id}', which is not a non-expert report folder here"
    folder, manifest = reports[run_id]
    drawn = {s["study_key"]: s for s in manifest["studies"]}.get(row.get("study_key", ""))
    if drawn is None:
        return f"report {run_id} did not draw this study"
    if row.get("image_sha256", "") != drawn["image_sha256"]:
        return f"image_sha256 is not the one report {run_id} recorded"
    image = folder / drawn["image_file"]
    if not image.exists() or file_sha256(image) != drawn["image_sha256"]:
        return f"figure is missing or changed since report {run_id} was made"
    return None


def check_review(review_csv: Path, report: Path | None = None) -> tuple[int, dict[str, Any]]:
    """Validate a filled-in non-expert ``review.csv`` against its manifest and figures.

    Complete means: exactly the manifest's studies, every figure unchanged (sha256), every
    question ``yes``/``no``/``unsure``, a reviewer and a YYYY-MM-DD ``review_completed``. Each
    row names the report its figure came from (``figure_run_id``), so a sheet can hold answers
    given on earlier reports; each figure is checked in its own report's folder, next to this
    one, and ``figure_runs`` in the summary counts them. Notes are optional; a
    row with a ``no`` and no note is listed under ``answered_no_without_note``. Every ``no`` is
    sorted into one of three lists:

    * ``confirms_warning``: the study's own warning predicts it (``q3_outline_in_box`` with
      ``CROP_TRUNCATES_GLAND``; ``q7_fill_outside_outline`` with ``PARTIAL_DWI_COVERAGE`` or tier 1
      ``FILL_IN_GLAND``);
    * ``needs_expert`` (with every ``unsure``): a ``no`` on a question about what the outline
      looks like, which tier 2 cannot turn into a verdict on the mask;
    * ``pipeline_findings``: any other ``no`` (images, registration, an unpredicted overlay).

    Writes ``review_summary.json`` next to the CSV and returns ``(exit code, summary)``: 0 =
    complete without a pipeline finding, 1 = complete with findings recorded (a pipeline
    finding, a failed automated grid check or a study that was not drawn), 2 = incomplete or
    inconsistent.

    ``report`` is the report's folder when the sheet is stored elsewhere (:func:`submit_review`
    matched it by its studies). The report may then have been drawn with other question
    names, which is recorded as ``report_question_names_differ``; the sheet itself still needs
    today's columns. With ``report`` nothing is written: :func:`submit_review` does that.

    A row with two or more ``no`` whose note names none of them (``Q4`` or the question's
    name) gets a warning, which does not make the review incomplete.
    """
    folder = report or review_csv.parent
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest.get("tier") != TIER:
        raise ValueError("this manifest is not from the non-expert report")
    expected = {s["study_key"]: s for s in manifest["studies"]}
    require_dev_keys(expected)
    names = list(QUESTION_NAMES)
    names_differ = [q["name"] for q in manifest.get("questions", [])] != names
    if names_differ and report is None:
        raise ValueError("this report has other question columns: draw a new report")
    rows = read_review_csv(review_csv)
    _require_columns(rows, "the sheet")
    reports = _sibling_reports(folder)
    problems: list[str] = []
    warnings: list[str] = []
    seen = Counter(r.get("study_key", "") for r in rows)
    for label, keys in (
        ("missing from the review", sorted(set(expected) - set(seen))),
        ("not in manifest.json", sorted(set(seen) - set(expected))),
        ("listed more than once", sorted(k for k, n in seen.items() if n > 1)),
    ):
        if keys:
            problems.append(f"studies {label}: {', '.join(keys[:10])}")
    said_no: set[str] = set()
    no_note: set[str] = set()
    confirms: set[str] = set()
    findings: set[str] = set()
    unsure: set[str] = set()
    all_yes: set[str] = set()
    counts: dict[str, Counter[str]] = {name: Counter() for name in names}
    for r in rows:
        key = r.get("study_key", "")
        if key not in expected:
            continue
        vals = {name: _answer(r.get(name, "")) for name in names}
        for name, v in vals.items():
            if v not in ANSWERS:
                problems.append(f"{key}: {name} is '{v}', expected yes, no or unsure")
            else:
                counts[name][v] += 1
        if all(v == "yes" for v in vals.values()):
            all_yes.add(key)
        if not r.get("reviewer", ""):
            problems.append(f"{key}: no reviewer")
        when = r.get("review_completed", "")
        try:
            datetime.strptime(when, "%Y-%m-%d")
        except ValueError:
            problems.append(
                f"{key}: review_completed is '{when}', expected YYYY-MM-DD (a spreadsheet may have "
                "reformatted it: format the column as text)"
            )
        if "no" in vals.values():
            said_no.add(key)
            note = r.get("notes", "")
            if not note:
                no_note.add(key)  # allowed: recorded, because an expert then has no slice to go to
            no_qs = [(i, n) for i, n in enumerate(names, 1) if vals[n] == "no"]
            unnamed = [
                f"Q{i}"
                for i, n in no_qs
                if not re.search(rf"\bq{i}\b", note, re.I)
                and n.split("_", 1)[1] not in note.lower()
            ]
            if note and len(no_qs) > 1 and len(unnamed) == len(no_qs):
                warnings.append(
                    f"{key}: the note does not say which part is about {', '.join(unnamed)} "
                    "(start each part with its question number, e.g. 'Q4: ...')"
                )
        known = set(expected[key].get("warnings", [])) | set(expected[key].get("tier1_flags") or [])
        for name, v in vals.items():
            if v != "no":
                continue
            if known & PREDICTED_NO.get(name, frozenset()):
                confirms.add(key)
            elif name in SHAPE_QUESTIONS:
                unsure.add(key)  # an observation of the outline: an expert must judge it
            else:
                findings.add(key)
        if "unsure" in vals.values():
            unsure.add(key)
        problem = _figure_problem(r, reports)
        if problem:
            problems.append(f"{key}: {problem}")
    auto_failed = sorted(
        k for k, s in expected.items() if any(not c["ok"] for c in s.get("checks", {}).values())
    )
    not_drawn = sorted(d["study_key"] for d in manifest.get("not_drawn", []))
    complete = not problems
    figure_runs = {
        run_id: {
            "n_studies": n,
            "git_sha": reports[run_id][1].get("code", {}).get("git_sha"),
            "question_names_differ": [q["name"] for q in reports[run_id][1].get("questions", [])]
            != names,
        }
        for run_id, n in sorted(Counter(r["figure_run_id"] for r in rows).items())
        if run_id in reports
    }
    summary = {
        "schema": SCHEMA,
        "tier": TIER,
        "run_id": manifest["run_id"],
        "checked_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "review_sha256": file_sha256(review_csv),
        "manifest_sha256": file_sha256(folder / "manifest.json"),
        "report_question_names_differ": names_differ,
        "figure_runs": figure_runs,
        "n_studies": len(expected),
        "complete": complete,
        "n_all_yes": len(all_yes),
        "n_no": len(said_no),
        "answered_no": sorted(said_no),
        "answered_no_without_note": sorted(no_note),
        "n_confirms_warning": len(confirms),
        "confirms_warning": sorted(confirms),
        "n_pipeline_findings": len(findings),
        "pipeline_findings": sorted(findings),
        "n_needs_expert": len(unsure),
        "needs_expert": sorted(unsure),
        "automated_failed": auto_failed,
        "not_drawn": not_drawn,
        "flagged": manifest.get("flagged", {}),
        "by_question": {name: dict(c) for name, c in counts.items()},
        "reviewers": sorted({r.get("reviewer", "") for r in rows} - {""}),
        "expert_review": "not performed",
        "not_established": NOT_ESTABLISHED,
        "problems": problems,
        "warnings": warnings,
    }
    if report is None:
        write_json_atomic(folder / "review_summary.json", summary)
    any_failed = bool(findings or auto_failed or not_drawn)
    code = EXIT_INCOMPLETE if not complete else EXIT_FAILED if any_failed else EXIT_OK
    return code, summary


def print_review_summary(summary: Mapping[str, Any], review_csv: Path) -> None:
    """Write the outcome of :func:`check_review` to stdout."""
    for p in summary["problems"]:
        sys.stdout.write(f"PROBLEM  {p}\n")
    for w in summary.get("warnings", []):
        sys.stdout.write(f"WARNING  {w}\n")
    sys.stdout.write(
        f"{summary['n_studies']} studies, complete: {summary['complete']}\n"
        f"  all yes:        {summary['n_all_yes']}\n"
        f"  needs expert:   {summary['n_needs_expert']} {summary['needs_expert']}\n"
        f"  answered no:    {summary['n_no']} {summary['answered_no']}\n"
        f"    confirms its warning: {summary['confirms_warning']}\n"
        f"    pipeline findings:    {summary['pipeline_findings']}\n"
        f"  failed automated grid checks: {summary['automated_failed']}\n"
        f"  not drawn: {summary['not_drawn']}\n"
        f"{NOT_ESTABLISHED}\n"
        f"summary: {review_csv.parent / 'review_summary.json'}\n"
    )


def find_report(rows: Sequence[Mapping[str, str]], reports_root: Path) -> Path:
    """Folder of the non-expert report whose studies are exactly those of a review sheet's
    ``rows``: the sample the sheet completes. Of several, the newest that a row names in
    ``figure_run_id`` (a later redraw nobody answered does not take the result), else the newest.
    The pictures may come from earlier reports; :func:`check_review` checks each one.

    ``reports_root`` is searched as ``v<version>/<run_id>/manifest.json``. Raises ``ValueError``
    when no report matches.
    """
    want = Counter(r.get("study_key", "") for r in rows)
    named = {r.get("figure_run_id", "") for r in rows}
    found: list[tuple[bool, str, Path]] = []
    for path in reports_root.glob("*/*/manifest.json"):
        m = json.loads(path.read_text())
        if m.get("tier") != TIER:
            continue
        if want == Counter(s["study_key"] for s in m["studies"]):
            found.append((m["run_id"] in named, str(m.get("created_utc", "")), path.parent))
    if not found:
        raise ValueError(
            f"no report under {reports_root} has exactly the studies of this sheet "
            "(column study_key): was a row added, removed or changed?"
        )
    return max(found)[2]


def crop_warning_gap(
    review_csv: Path, summary: Mapping[str, Any], qc_table: Path
) -> dict[str, float | None]:
    """``{study_key: share of the outline outside the crop}`` for the studies answered ``no`` on
    ``q3_outline_in_box`` without a ``CROP_TRUNCATES_GLAND`` warning.

    The share is ``gland_fraction_outside`` of ``qc_table.csv`` (0 to 1; None when missing). The
    warning needs more than ``PreprocessConfig.max_gland_truncation``, the question asks for any
    crossing, so a small share explains the difference.
    """
    findings = set(summary["pipeline_findings"])
    keys = [
        r["study_key"]
        for r in read_review_csv(review_csv)
        if r["study_key"] in findings
        and _answer(r["q3_outline_in_box"]) == "no"
        and "CROP_TRUNCATES_GLAND" not in r.get("warnings", "")
    ]
    table = read_qc_table(qc_table) if keys and qc_table.exists() else []
    share = {r["study_key"]: _num(r, "gland_fraction_outside") for r in table}
    return {k: share.get(k) for k in sorted(keys)}


def submit_review(review_csv: Path, root: Path) -> tuple[int, dict[str, Any]]:
    """Check a finished review sheet stored anywhere (``make qc-review-check``).

    Finds the report it answers (:func:`find_report` under ``root/qc_review_nonexpert``), checks
    it with :func:`check_review`, and keeps the sheet as ``final_review.csv`` next to
    ``review_summary.json`` in that report. An incomplete sheet writes nothing, and an earlier,
    different final sheet is kept with its summary under its sha256. Returns
    ``(exit code, summary)``: 0 when the review is complete and valid, **with or without
    findings** (they are results, not errors), else 2.
    """
    rows = read_review_csv(review_csv)
    _require_columns(rows, "the sheet")
    require_dev_keys([r.get("study_key", "") for r in rows])
    report = find_report(rows, root / "qc_review_nonexpert")
    _, summary = check_review(review_csv, report)
    if summary["complete"]:
        version = json.loads((report / "manifest.json").read_text())["preprocess_version"]
        table = root / "preprocessed" / f"v{version}" / "qc_table.csv"
        summary["q3_no_without_warning"] = crop_warning_gap(review_csv, summary, table)
        summary["report"] = report.relative_to(root).as_posix()
        final, result = report / "final_review.csv", report / "review_summary.json"
        if final.exists() and file_sha256(final) != summary["review_sha256"]:
            tag = file_sha256(final)[:12]
            final.replace(report / f"final_review_{tag}.csv")
            if result.exists():
                result.replace(report / f"review_summary_{tag}.json")
        final.write_bytes(review_csv.read_bytes())
        write_json_atomic(result, summary)
    return (EXIT_OK if summary["complete"] else EXIT_INCOMPLETE), summary


def print_submitted(summary: Mapping[str, Any]) -> None:
    """Write the outcome of :func:`submit_review` to stdout, for the reviewer."""
    out = sys.stdout.write
    for p in summary["problems"]:
        out(f"PROBLEM  {p}\n")
    if not summary["complete"]:
        out("\nThe review is NOT complete: fix the problems above and run the command again.\n")
        return
    out(
        f"\nReview complete and valid: {summary['n_studies']} studies, reviewer "
        f"{', '.join(summary['reviewers'])}. All figures are unchanged.\n"
        "Figures answered from: "
        + ", ".join(f"{k} ({v['n_studies']})" for k, v in summary["figure_runs"].items())
        + "\n\n"
        f"{'question':<32}{'yes':>5}{'no':>5}{'unsure':>8}\n"
    )
    for name, c in summary["by_question"].items():
        out(f"{name:<32}{c.get('yes', 0):>5}{c.get('no', 0):>5}{c.get('unsure', 0):>8}\n")
    for w in summary["warnings"]:
        out(f"WARNING  {w}\n")
    out("\nAnswers (findings are results, not errors):\n")
    for label, key in (
        ("all yes", "n_all_yes"),
        ("a 'no' that the study's own warning predicts", "n_confirms_warning"),
        ("only an expert could settle", "n_needs_expert"),
        ("a 'no' that no warning predicts", "n_pipeline_findings"),
    ):
        out(f"  {summary[key]:>3}  {label}\n")
    if summary["pipeline_findings"]:
        out(f"       {', '.join(summary['pipeline_findings'])}\n")
    for label, key in (
        ("automated grid checks failed", "automated_failed"),
        ("could not be drawn, so not reviewed", "not_drawn"),
    ):
        if summary[key]:
            out(f"\nPIPELINE PROBLEM  {label}: {', '.join(summary[key])}\n")
    gap = summary["q3_no_without_warning"]
    if gap:
        limit = PreprocessConfig().max_gland_truncation
        out(
            "\nQ3 'no' without a crop warning: share of the outline outside the crop box\n"
            f"(the warning needs more than {limit:.0%}; Q3 asks for any crossing)\n"
        )
        for key, v in gap.items():
            out(f"  {key}  {'not recorded' if v is None else f'{v:.3%}'}\n")
    out(f"\n{summary['not_established']}\n")
    out(f"\nSaved in $PROSTATEDX_DATA/{summary['report']}/review_summary.json\n")


def merge_answers(old_csv: Path, new_csv: Path, old_report: Path | None = None) -> dict[str, Any]:
    """Copy a reviewer's answers from an earlier non-expert ``review.csv`` into a new one, for
    studies in both; ``new_csv`` is rewritten in place (same name), the rest is left alone.

    Copied: the seven questions, ``notes``, ``reviewer``, ``review_completed`` and the picture
    that was answered (``image_file``, ``image_sha256``, ``figure_run_id``), and only into a new
    row that has no answer yet (nothing is overwritten). Both folders must be non-expert reports
    of the same preprocessing version. A study whose figure differs from the one that was
    answered (another sha256) is still copied and listed under ``figure_differs``, so the record
    shows which answers were given on an earlier drawing; those of them with a question still
    open are listed under ``finish_on_earlier_figure``, because a row names one picture. Writes
    ``merged_answers.json`` next to ``new_csv`` and returns it.

    A row counts as answered when a question or ``notes`` is filled (``reviewer`` and
    ``review_completed`` alone do not count). ``old_report`` is the earlier report's folder when
    ``old_csv`` was saved elsewhere (default: the folder of ``old_csv``). New-report studies that
    the earlier report did not draw are listed under ``not_in_old_report``: if the inputs (QC
    table, tier 1 table, keys) are the same, that list is empty.
    """
    old_m = json.loads(((old_report or old_csv.parent) / "manifest.json").read_text())
    new_m = json.loads((new_csv.parent / "manifest.json").read_text())
    for m in (old_m, new_m):
        if m.get("tier") != TIER:
            raise ValueError("both reviews must come from the non-expert report")
    if old_m["preprocess_version"] != new_m["preprocess_version"]:
        raise ValueError("the two reports are from different preprocessing versions")
    require_dev_keys([s["study_key"] for s in old_m["studies"] + new_m["studies"]])
    cols = (*QUESTION_NAMES, *ANSWER_COLUMNS_EXTRA)
    answer_cols = (*QUESTION_NAMES, "notes")

    def answered(row: Mapping[str, str]) -> bool:
        return any(row.get(c, "").strip() for c in answer_cols)

    old_rows = {r.get("study_key", ""): r for r in read_review_csv(old_csv)}
    new_rows = read_review_csv(new_csv)
    for path, rows in ((old_csv, list(old_rows.values())), (new_csv, new_rows)):
        _require_columns(rows, str(path))  # merging would silently drop those answers
    new_sha = {s["study_key"]: s["image_sha256"] for s in new_m["studies"]}
    merged: list[str] = []
    changed: list[str] = []
    finish_earlier: list[str] = []
    skipped: list[str] = []
    for r in new_rows:
        key = r.get("study_key", "")
        old = old_rows.get(key)
        if old is None or not answered(old):
            continue
        if answered(r):
            skipped.append(key)  # already answered in the new sheet
            continue
        if old["image_sha256"] != new_sha.get(key):
            changed.append(key)
            if any(not old.get(c, "").strip() for c in QUESTION_NAMES):
                finish_earlier.append(key)
        r.update({c: old.get(c, "") for c in FIGURE_COLUMNS})
        r.update({c: old.get(c, "") for c in cols if old.get(c, "").strip() or c in answer_cols})
        merged.append(key)
    tmp = new_csv.with_suffix(".csv.tmp")
    added = [c for r in new_rows for c in r if c not in REVIEW_COLUMNS]
    fields = [*REVIEW_COLUMNS, *dict.fromkeys(added)]  # columns the reviewer added are kept
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({c: r.get(c, "") for c in fields} for r in new_rows)
    tmp.replace(new_csv)
    answered_old = {k for k, r in old_rows.items() if answered(r)}
    old_keys = {s["study_key"] for s in old_m["studies"]}
    result = {
        "schema": SCHEMA,
        "merged_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "from_run_id": old_m["run_id"],
        "from_review_sha256": file_sha256(old_csv),
        "into_run_id": new_m["run_id"],
        "merged": sorted(merged),
        "already_answered": sorted(skipped),
        "figure_differs": sorted(changed),
        "finish_on_earlier_figure": sorted(finish_earlier),
        "answered_but_not_in_new_report": sorted(
            answered_old - {r.get("study_key") for r in new_rows}
        ),
        "not_in_old_report": sorted(set(new_sha) - old_keys),
    }
    write_json_atomic(new_csv.parent / "merged_answers.json", result)
    return result


def review_tier(review_csv: Path) -> str:
    """``"nonexpert"`` or ``"expert"``: which report the folder of ``review_csv`` holds (expert
    manifests written before the tier field existed have none)."""
    manifest = json.loads((review_csv.parent / "manifest.json").read_text())
    return str(manifest.get("tier", "expert"))


def check_any_review(review_csv: Path) -> int:
    """Check either tier's review file (told apart by its manifest) and print the outcome."""
    if review_tier(review_csv) == TIER:
        code, summary = check_review(review_csv)
        print_review_summary(summary, review_csv)
        return code
    from prostatedx.preprocess import spotcheck as expert

    code, summary = expert.check_review(review_csv)
    expert.print_review_summary(summary, review_csv)
    return code


# --------------------------------------------------------------------------- CLI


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
        "--qc-auto", type=Path, default=None, help="default: $DATA/qc_auto/v<ver>/qc_auto.csv"
    )
    ap.add_argument(
        "--no-qc-auto",
        action="store_true",
        help="run without the tier 1 table (seeded sample only; figures say flags are missing)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="default: $DATA/qc_review_nonexpert/v<ver>/<run_id>",
    )
    ap.add_argument("--keys", nargs="*", default=[], help="development-fold study keys to add")
    ap.add_argument("--only-keys", action="store_true", help="draw only --keys")
    ap.add_argument("--seed", type=int, default=d.seed, help=f"default {d.seed}")
    ap.add_argument("--n-truncated", type=int, default=d.n_truncated)
    ap.add_argument("--n-partial-dwi", type=int, default=d.n_partial_dwi)
    ap.add_argument("--n-oblique", type=int, default=d.n_oblique)
    ap.add_argument("--n-other", type=int, default=d.n_other)
    ap.add_argument(
        "--max-studies",
        type=int,
        default=DEFAULT_MAX_STUDIES,
        help=f"studies in the review (default {DEFAULT_MAX_STUDIES})",
    )
    ap.add_argument(
        "--slices", type=int, default=DEFAULT_SLICES, help="crop slices drawn per study"
    )
    ap.add_argument(
        "--check-review",
        type=Path,
        default=None,
        help="validate a filled-in review.csv (non-expert or expert) and exit",
    )
    ap.add_argument(
        "--submit",
        type=Path,
        default=None,
        metavar="REVIEW_CSV",
        help="check a finished review.csv stored anywhere: finds its report and exits 0 when the "
        "review is complete, findings included (make qc-review-check)",
    )
    ap.add_argument(
        "--extra",
        type=int,
        default=DEFAULT_EXTRA,
        help=f"places kept for studies without a flag (default {DEFAULT_EXTRA})",
    )
    ap.add_argument(
        "--all-candidates",
        action="store_true",
        help="draw every candidate (the seeded sample + the flagged studies given a place)",
    )
    ap.add_argument(
        "--merge-answers",
        type=Path,
        default=None,
        metavar="OLD_REVIEW_CSV",
        help="copy answers from an earlier review.csv into --into (same studies only) and exit",
    )
    ap.add_argument("--into", type=Path, default=None, help="the new review.csv to fill")
    ap.add_argument(
        "--old-report",
        type=Path,
        default=None,
        help="the earlier report's folder, if OLD_REVIEW_CSV was saved elsewhere",
    )
    args = ap.parse_args(argv)

    if args.merge_answers is not None:
        if args.into is None:
            ap.error("--merge-answers needs --into <new review.csv>")
        try:
            res = merge_answers(args.merge_answers, args.into, args.old_report)
        except (OSError, ValueError, KeyError) as e:
            sys.stderr.write(f"answers not merged: {type(e).__name__}: {e}\n")
            return EXIT_INCOMPLETE
        sys.stdout.write(
            f"merged answers for {len(res['merged'])} studies into {args.into}\n"
            f"  already answered there (left alone): {res['already_answered']}\n"
            f"  figure differs from the one answered (copied, recorded): {res['figure_differs']}\n"
            f"  answered before but not in the new report: "
            f"{len(res['answered_but_not_in_new_report'])}\n"
            f"  in the new report but not drawn in the old one: {res['not_in_old_report']}\n"
            f"  partly answered on another drawing (finish these from the report named in "
            f"figure_run_id): {res['finish_on_earlier_figure']}\n"
        )
        with args.into.open(newline="") as f:
            left = [
                r["study_key"]
                for r in csv.DictReader(f)
                if not all((r.get(q) or "").strip() for q in QUESTION_NAMES)
            ]
        sys.stdout.write(
            f"studies with a question still to answer in the new report: {len(left)}"
            + (f"\n  {' '.join(left)}\n" if left else " (nothing left to do)\n")
        )
        return EXIT_OK
    if args.submit is not None:
        try:
            code, summary = submit_review(args.submit, data_root())
        except (OSError, ValueError, KeyError) as e:  # TestSetLockedError is an OSError
            sys.stderr.write(f"review not checked: {type(e).__name__}: {e}\n")
            return EXIT_INCOMPLETE
        print_submitted(summary)
        return code
    if args.check_review is not None:
        try:
            return check_any_review(args.check_review)
        except (OSError, ValueError, KeyError) as e:  # TestSetLockedError is an OSError
            sys.stderr.write(f"review not checked: {type(e).__name__}: {e}\n")
            return EXIT_INCOMPLETE
    if args.only_keys and not args.keys:
        ap.error("--only-keys needs --keys")
    if args.no_qc_auto and args.qc_auto is not None:
        ap.error("--no-qc-auto and --qc-auto exclude each other")
    cfg = PreprocessConfig()
    need_root = None in (args.pre_dir, args.out_dir, args.images_dir, args.gland_dir) or (
        args.qc_auto is None and not args.no_qc_auto
    )
    root = data_root() if need_root else Path()
    sources = load_sources()
    pre = args.pre_dir or root / "preprocessed" / f"v{cfg.version}"
    images = args.images_dir or root / sources["zenodo"]["picai_images"]["local_dir"]
    glands = args.gland_dir or root / sources["picai_labels"]["local_dir"] / GLAND_SUBDIR
    tier1 = None
    if not args.no_qc_auto:
        tier1 = args.qc_auto or root / "qc_auto" / f"v{cfg.version}" / "qc_auto.csv"
        if not tier1.exists():
            sys.stderr.write(
                f"non-expert report refused: {tier1} not found. Run `make qc-auto` first, or "
                "pass --no-qc-auto to go without the automated flags.\n"
            )
            return EXIT_INCOMPLETE
    run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"
    out = args.out_dir or root / "qc_review_nonexpert" / f"v{cfg.version}" / run_id
    rule = SampleRule(args.n_truncated, args.n_partial_dwi, args.n_oblique, args.n_other, args.seed)
    try:
        manifest = run_nonexpert(
            pre,
            out,
            images_dir=images,
            gland_dir=glands,
            tier1_csv=tier1,
            rule=rule,
            explicit_keys=args.keys,
            only_requested=args.only_keys,
            max_studies=args.max_studies,
            n_slices=args.slices,
            run_id=run_id,
            n_extra=None if args.all_candidates else args.extra,
        )
    except (TestSetLockedError, ValueError, FileExistsError, FileNotFoundError) as e:
        sys.stderr.write(f"non-expert report refused: {e}\n")
        return EXIT_INCOMPLETE
    fl = manifest["flagged"]
    tier1_line = (
        "tier 1 not used\n"
        if fl is None
        else f"tier 1 flagged: {fl['n_flagged_total']} studies, {fl['n_flagged_in_sample']} in "
        f"this report, {fl['n_flagged_left_out']} not\n"
    )
    red = manifest["review_sample"]
    red_line = (
        ""
        if red is None
        else f"review sample: {red['n_targeted']} requested or flagged + {red['n_extra']} others, "
        f"of {red['n_candidates']} candidates\n"
    )
    sys.stdout.write(
        f"{len(manifest['studies'])} studies drawn: {manifest['groups']}\n"
        + red_line
        + tier1_line
        + f"report:  {out / 'index.html'}\nreview:  {out / 'review.csv'}\n"
    )
    for nd in manifest["not_drawn"]:
        sys.stdout.write(f"NOT DRAWN  {nd['study_key']}: {nd['error']}\n")
    return EXIT_FAILED if manifest["not_drawn"] else EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
