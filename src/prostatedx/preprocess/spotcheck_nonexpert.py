"""Non-expert visual review of preprocessed studies (tier 2 of ADR-0013): ``python -m
prostatedx.preprocess.spotcheck_nonexpert`` (``make qc-spotcheck-nonexpert``).

For a reviewer who is **not a radiologist**. Every question can be answered by looking at the
picture, without knowing where an organ ends: are the images complete, do the sequences
overlay each other, does the drawn outline behave like one smooth shape, is it free of large
fluid-bright areas, is it inside the crop box. Answers are ``yes``, ``no`` or ``unsure``;
``unsure`` is a valid answer and sends the study to the expert review (tier 3,
:mod:`prostatedx.preprocess.spotcheck`). Whether the outline is on the prostate is **not**
asked here and is not established by this review.

The sample is the expert tool's seeded sample (same rule and seed, so both tiers look at the
same studies) plus the studies that ``make qc-auto`` flagged, most flags first, up to
``--max-studies``. Each figure shows crop slices as T2W, ADC and HBV with the outline, a
T2W/ADC checkerboard without it, and the outlined area per slice.

Guards as in the expert tool: development folds only (fold-4 keys refused outright),
label-blind (images, whole-gland mask, sidecar and the tier 1 table; no marksheet, label or
lesion annotation), outputs outside the repository. Outputs under
``$PROSTATEDX_DATA/qc_review_nonexpert/v<version>/<run_id>/``: ``index.html``
(self-contained), ``studies/<key>.png``, ``review.csv``, ``manifest.json``.
``--check-review <review.csv>`` validates a filled review and writes ``review_summary.json``.
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import secrets
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from prostatedx.data.manifests import data_root, load_sources
from prostatedx.preprocess.autoqc import FLAG_HELP
from prostatedx.preprocess.config import PreprocessConfig
from prostatedx.preprocess.run import GLAND_SUBDIR
from prostatedx.preprocess.sidecar import code_version, file_sha256, write_json_atomic
from prostatedx.preprocess.spotcheck import (
    _CSS,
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
    _dev_keys,
    _e,
    _outline,
    _window,
    add_context,
    axis_letters,
    load_crop,
    pick_slices,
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
DEFAULT_MAX_STUDIES = 60
TILE = 32  # checkerboard tile edge in voxels (16 mm at 0.5 mm)
#: The questions, in review order: (review.csv column, question, what a "no" looks like).
#: "yes" is always the good answer. None needs knowledge of anatomy.
QUESTIONS: tuple[tuple[str, str, str], ...] = (
    (
        "images_complete",
        "Do T2W, ADC and HBV each show a picture on every row?",
        "a panel that is blank, all one grey, striped or scrambled (a magenta area with a straight "
        "edge is where the diffusion scan ends and is expected)",
    ),
    (
        "sequences_overlay",
        "In the checkerboard column, do edges run on across the tile borders?",
        "edges that break or step sideways at the tile borders on most tiles",
    ),
    (
        "outline_one_smooth_shape",
        "Is the yellow outline one closed shape per row that changes gradually from row to row "
        "(and do the bars on the right rise and fall once)?",
        "several separate yellow shapes, a ragged or boxy outline, a sudden change in size or "
        "position between neighbouring rows, bars with two humps",
    ),
    (
        "outline_free_of_fluid",
        "On ADC, is the inside of the yellow outline free of a large, uniformly white area?",
        "a white area on ADC that fills a large part of the outline (free fluid is white on ADC); "
        "small white dots do not count",
    ),
    (
        "fill_outside_outline",
        "Does the magenta area (no diffusion data) stay outside the yellow outline? "
        "Answer yes when nothing is magenta.",
        "magenta inside the yellow outline",
    ),
)
ANSWERS = ("yes", "no", "unsure")
_ALIASES = {"y": "yes", "n": "no", "?": "unsure", "not sure": "unsure", "dont know": "unsure"}
REVIEW_COLUMNS = (
    "study_key",
    "group",
    "selection_reason",
    "tier1_flags",
    "automated_checks",
    "image_file",
    "image_sha256",
    *(name for name, _, _ in QUESTIONS),
    "notes",
    "reviewer",
    "reviewed_on",
)
NOT_ESTABLISHED = (
    "This review does not establish that the outline is on the prostate or that the whole gland "
    "is inside the crop. Those questions need a radiologist (tier 3, expert review: not "
    "performed)."
)


# --------------------------------------------------------------------------- selection


def read_tier1(path: Path, dev_keys: frozenset[str] | None = None) -> dict[str, list[str]]:
    """``{study_key: [flag, ...]}`` from a ``qc_auto.csv`` (development-fold rows only).

    Rows of any other key are dropped as they are read. Studies without a flag map to ``[]``.
    """
    dev = _dev_keys() if dev_keys is None else dev_keys
    out: dict[str, list[str]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            key = (row.get("study_key") or "").strip()
            if key in dev:
                out[key] = [x for x in (row.get("flags") or "").split(";") if x]
    return out


def flag_words(flag: str) -> str:
    """A tier 1 flag in plain words."""
    if flag.startswith("OUTLIER:"):
        return f"unusual compared with the other studies: {flag.split(':', 1)[1]}"
    return FLAG_HELP.get(flag, flag)


def select_nonexpert(
    qc_rows: Sequence[Mapping[str, str]],
    tier1: Mapping[str, Sequence[str]] | None,
    rule: SampleRule,
    explicit_keys: Sequence[str] = (),
    max_studies: int = DEFAULT_MAX_STUDIES,
    dev_keys: frozenset[str] | None = None,
) -> list[Selection]:
    """The expert tool's sample, then tier 1 flagged studies up to ``max_studies`` in total.

    Flagged studies are added most flags first (ties by study key), skipping studies already
    chosen and studies that are not QC-passed development rows of ``qc_rows``. Deterministic
    for a given QC table, tier 1 table, rule and seed. Explicit keys and the seeded sample are
    never dropped, even above ``max_studies``.
    """
    chosen = select_sample(qc_rows, rule, explicit_keys, dev_keys)
    if not tier1:
        return chosen
    by_key = {r["study_key"]: r for r in qc_rows}
    taken = {s.key for s in chosen}
    flagged = sorted(
        (k for k, flags in tier1.items() if flags and k in by_key and k not in taken),
        key=lambda k: (-len(tier1[k]), k),
    )
    for key in flagged[: max(0, max_studies - len(chosen))]:
        reason = f"flagged by the automated checks ({len(tier1[key])}): " + ";".join(tier1[key])
        chosen.append(Selection(key, "auto_flagged", reason, by_key[key]))
    require_dev_keys([s.key for s in chosen], dev_keys)
    return chosen


# --------------------------------------------------------------------------- drawing


def _unit(arr: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    lo, hi = window
    out: np.ndarray = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return out


def checkerboard(a: np.ndarray, b: np.ndarray, tile: int = TILE) -> np.ndarray:
    """2-D image taking ``a`` on the even tiles and ``b`` on the odd tiles (same shape)."""
    yy, xx = np.indices(a.shape)
    return np.where(((yy // tile) + (xx // tile)) % 2 == 0, a, b)


def head_first(direction: Sequence[float]) -> bool:
    """True when the crop's last slice is the one nearest the head."""
    return axis_letters(direction, 2)[1] == "S"


def render_study(
    view: StudyView,
    selection: Selection,
    path: Path,
    flags: Sequence[str] | None,
    n_slices: int = 6,
) -> Path:
    """Draw one study's non-expert figure to ``path`` (PNG).

    One row per crop slice, head end at the top. Columns: T2W, ADC, HBV (each with the yellow
    whole-gland outline; magenta tint = outside the DWI field of view, neutrally filled), a
    T2W/ADC checkerboard without outline, and on the right the outlined area of every crop
    slice (the drawn slices darker). ``flags`` = tier 1 flags of the study (None = tier 1 not
    available).
    """
    slices = pick_slices(view.gland, n_slices)
    top_is_last = head_first(view.direction)
    if top_is_last:
        slices = slices[::-1]
    nz = view.gland.shape[0]
    sy, sx = view.spacing_zyx[1], view.spacing_zyx[2]
    cell = 2.9
    fig_h = cell * len(slices) + 2.3
    fig = plt.figure(figsize=(4 * cell + 2.4, fig_h), dpi=100, facecolor="white")
    gs = fig.add_gridspec(
        len(slices),
        5,
        width_ratios=[1, 1, 1, 1, 0.72],
        left=0.03,
        right=0.985,
        top=1 - 2.0 / fig_h,
        bottom=0.45 / fig_h,
        hspace=0.07,
        wspace=0.06,
    )
    fill = view.fill or {}
    windows = {
        name: _window(view.channels[name], ~fill[name] if name in fill else None)
        for name in ("t2w", "adc", "hbv")
    }
    for r, z in enumerate(slices):
        for c, name in enumerate(("t2w", "adc", "hbv")):
            ax = fig.add_subplot(gs[r, c])
            lo, hi = windows[name]
            ax.imshow(view.channels[name][z], cmap="gray", vmin=lo, vmax=hi)
            _outline(ax, view.gland[z], C_GLAND, linewidths=1.3)
            if name in fill and fill[name][z].any():
                tint = np.ma.masked_where(~fill[name][z], np.ones(fill[name][z].shape))
                ax.imshow(tint, cmap=ListedColormap([C_FILL]), alpha=0.35, vmin=0, vmax=1)
                _outline(ax, fill[name][z], C_FILL, linewidths=0.8)
            _bare(ax, name.upper() if r == 0 else "")
            if c == 0:
                ax.set_ylabel(f"slice {z + 1} of {nz}", fontsize=9, color=INK)
        ax = fig.add_subplot(gs[r, 3])
        board = checkerboard(
            _unit(view.channels["t2w"][z], windows["t2w"]),
            _unit(view.channels["adc"][z], windows["adc"]),
        )
        ax.imshow(board, cmap="gray", vmin=0, vmax=1)
        _bare(ax, "Checkerboard: T2W and ADC tiles" if r == 0 else "")
    # outlined area per crop slice, head at the top like the rows
    areas = view.gland.reshape(nz, -1).sum(axis=1) * sy * sx / 100.0  # cm^2
    ax = fig.add_subplot(gs[:, 4])
    ys = np.arange(nz)
    colors = ["#3a3a3a" if z in slices else "#b9b9b9" for z in ys]
    ax.barh(ys, areas, color=colors, height=0.8)
    ax.set_ylim((-0.6, nz - 0.4) if top_is_last else (nz - 0.4, -0.6))
    ax.yaxis.tick_right()
    ax.set_yticks(ys)
    ax.set_yticklabels([str(z + 1) for z in ys], fontsize=7)
    ax.set_xlabel("outlined area, cm²", fontsize=8, color=INK)
    ax.set_title("Area per slice", fontsize=9, color=INK, loc="left")
    ax.tick_params(axis="x", labelsize=7)
    for s in ("top", "left"):
        ax.spines[s].set_visible(False)
    ax.text(0.5, 0.995, "toward head", transform=ax.transAxes, ha="center", va="top", fontsize=8)
    ax.text(0.5, 0.005, "toward feet", transform=ax.transAxes, ha="center", va="bottom", fontsize=8)
    if flags is None:
        flag_text = "Automated checks (make qc-auto): not available for this report"
    elif flags:
        flag_text = "Automated checks flagged: " + "; ".join(flag_words(f) for f in flags)
    else:
        flag_text = "Automated checks (make qc-auto): no flag"
    side = view.sidecar
    warnings = ", ".join(dict.fromkeys(side.get("qc", {}).get("warnings", []))) or "none"
    lines = [
        (f"{view.key}   ·   non-expert review   ·   group: {selection.group}", 12, INK, "bold"),
        (f"Why selected: {selection.reason}"[:210], 9, INK_2, "normal"),
        (f"Preprocessing warnings: {warnings}"[:210], 9, INK_2, "normal"),
        (flag_text[:260], 9, INK, "normal"),
        (
            "Yellow = whole-gland outline (AI-derived, not verified by a radiologist).  "
            "Magenta = no diffusion data there (neutral fill).  Top row = nearest the head.",
            9,
            INK_2,
            "normal",
        ),
    ]
    y = 1 - 0.22 / fig_h
    for text, size, color, weight in lines:
        fig.text(0.03, y, text, fontsize=size, color=color, fontweight=weight, va="top")
        y -= 0.29 / fig_h
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="png")
    plt.close(fig)
    return path


def example_png() -> bytes:
    """A drawn (not real) example for the report: a checkerboard of two aligned pictures and of
    the same two pictures with one shifted by 8 mm."""
    yy, xx = np.indices((192, 192))
    r = np.hypot(yy - 96, xx - 96)

    def picture(dx: int) -> np.ndarray:
        rr = np.hypot(yy - 96, xx - 96 - dx)
        out: np.ndarray = np.where(rr < 40, 0.75, np.where(rr < 70, 0.35, 0.1)) + 0.1 * (rr < 12)
        return out

    a = np.where(r < 40, 0.3, np.where(r < 70, 0.8, 0.15))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.7), dpi=100, facecolor="white")
    for ax, dx, title in (
        (axes[0], 0, "yes: edges run on across the tiles"),
        (axes[1], 16, "no: edges break at the tile borders"),
    ):
        ax.imshow(checkerboard(a, picture(dx)), cmap="gray", vmin=0, vmax=1)
        _bare(ax, title)
    fig.suptitle("Drawn example, not patient data", fontsize=9, color=INK_2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


# --------------------------------------------------------------------------- report files


def review_row(
    view: StudyView, sel: Selection, image: Path, out_dir: Path, flags: Sequence[str] | None
) -> dict[str, str]:
    """One ``review.csv`` row: facts filled in, the reviewer's columns left empty."""
    row = dict.fromkeys(REVIEW_COLUMNS, "")
    row.update(
        study_key=view.key,
        group=sel.group,
        selection_reason=sel.reason,
        tier1_flags="not available" if flags is None else ";".join(flags),
        automated_checks=_auto_text(view),
        image_file=image.relative_to(out_dir).as_posix(),
        image_sha256=file_sha256(image),
    )
    return row


def write_html(path: Path, manifest: Mapping[str, Any], rows: Sequence[Mapping[str, str]]) -> None:
    """Self-contained report: instructions, the questions, an example and every figure."""
    folder = path.parent
    q_rows = "".join(
        f"<tr><td><code>{_e(name)}</code></td><td>{_e(q)}</td><td>{_e(bad)}</td></tr>"
        for name, q, bad in QUESTIONS
    )
    example = base64.b64encode(example_png()).decode("ascii")
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        f"<title>Non-expert QC review {_e(manifest['run_id'])}</title><style>{_CSS}</style>",
        "</head><body>",
        "<h1>Non-expert QC review (tier 2)</h1>",
        f"<p class='meta'>Run <code>{_e(manifest['run_id'])}</code> &middot; preprocessing "
        f"v{_e(manifest['preprocess_version'])} &middot; code "
        f"<code>{_e(str(manifest['code'].get('git_sha'))[:12])}</code> &middot; "
        f"{len(rows)} development-fold studies &middot; research use only</p>",
        f"<div class='notice'><b>What this review is not.</b> {_e(NOT_ESTABLISHED)} "
        "You are not asked to recognise the prostate, the bladder or any other organ.</div>",
        "<h2>How to answer</h2>",
        "<ol><li>Open <code>review.csv</code> (in this folder) in a spreadsheet.</li>"
        "<li>For every study below, answer each question with <code>yes</code>, <code>no</code> "
        "or <code>unsure</code>. <code>unsure</code> is a proper answer: it sends the study to "
        "an expert.</li>"
        "<li>A <code>no</code> needs a short note saying what you saw.</li>"
        "<li>Fill in <code>reviewer</code> and <code>reviewed_on</code> (YYYY-MM-DD) on every "
        "row, save as CSV, then run the check command shown at the end.</li></ol>",
        "<table><tr><th>Column</th><th>Question (yes = fine)</th><th>Answer no when you see"
        f"</th></tr>{q_rows}</table>",
        f"<p><img alt='drawn checkerboard example' src='data:image/png;base64,{example}'></p>",
        "<p class='small'>The checkerboard shows T2W on half of the tiles and ADC on the other "
        "half, with no outline. The two scans have different brightness, so tiles differ in "
        "grey; only look at whether edges continue.</p>",
    ]
    if manifest["not_drawn"]:
        items = "".join(
            f"<li><code>{_e(d['study_key'])}</code>: {_e(d['error'])}</li>"
            for d in manifest["not_drawn"]
        )
        parts.append(f"<div class='notice'><b>Not drawn</b><ul>{items}</ul></div>")
    for n, row in enumerate(rows, 1):
        data = base64.b64encode((folder / row["image_file"]).read_bytes()).decode("ascii")
        flags = row["tier1_flags"]
        parts += [
            f"<section><h2>{n}. <code>{_e(row['study_key'])}</code></h2>",
            f"<p class='small'>Group {_e(row['group'])} &middot; {_e(row['selection_reason'])} "
            f"&middot; automated flags: {_e(flags or 'none')}</p>",
            f"<img alt='review figure {_e(row['study_key'])}' "
            f"src='data:image/png;base64,{data}'></section>",
        ]
    parts += [
        "<h2>When you are done</h2>",
        "<p>Inside <code>make shell</code>:</p>",
        '<pre><code>make qc-spotcheck-nonexpert ARGS="--check-review '
        f'{_e(manifest["container_review_path"])}"</code></pre>',
        "</body></html>",
    ]
    path.write_text("".join(parts), encoding="utf-8")


def run_nonexpert(
    pre_dir: Path,
    out_dir: Path,
    *,
    images_dir: Path | None,
    gland_dir: Path | None,
    tier1_csv: Path | None,
    rule: SampleRule | None = None,
    explicit_keys: Sequence[str] = (),
    only_requested: bool = False,
    max_studies: int = DEFAULT_MAX_STUDIES,
    n_slices: int = 6,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Select, draw and write the non-expert report into ``out_dir`` (new or empty folder).

    ``tier1_csv`` = None runs without the automated flags (the sample is then the seeded one
    only, and the figures say so). ``images_dir``/``gland_dir`` = None draws the crop only (no
    magenta area, no automated grid checks). Returns the manifest.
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
    tier1 = read_tier1(tier1_csv, dev) if tier1_csv is not None else None
    chosen = select_nonexpert(
        qc_rows, None if only_requested else tier1, rule, explicit_keys, max_studies, dev
    )
    if not chosen:
        raise ValueError("the sample is empty (no QC-passed development studies match)")
    run_id = run_id or f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    review: list[dict[str, str]] = []
    studies: list[dict[str, Any]] = []
    not_drawn: list[dict[str, str]] = []
    for n, sel in enumerate(chosen, 1):
        flags = None if tier1 is None or sel.key not in tier1 else list(tier1[sel.key])
        try:
            view = load_crop(pre_dir, sel.key, cfg)
            if images_dir is not None and gland_dir is not None:
                add_context(view, pre_dir, images_dir, gland_dir, cfg)
            image = render_study(view, sel, out_dir / "studies" / f"{sel.key}.png", flags, n_slices)
        except TestSetLockedError:
            raise
        except Exception as e:  # one unreadable study must not lose the report
            not_drawn.append({"study_key": sel.key, "group": sel.group, "error": str(e)[:300]})
            log.error("non-expert figure not drawn", extra=log_fields(study=sel.key, n=n))
            continue
        row = review_row(view, sel, image, out_dir, flags)
        review.append(row)
        studies.append(
            {
                "study_key": sel.key,
                "group": sel.group,
                "selection_reason": sel.reason,
                "tier1_flags": flags,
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
        "requested_keys": list(explicit_keys),
        "label_blind": True,
        "cohort": "PI-CAI development folds 0-3 (fold 4 and Prostate158 never drawn)",
        "not_established": NOT_ESTABLISHED,
        "questions": [{"name": n_, "question": q, "no_when": bad} for n_, q, bad in QUESTIONS],
        "qc_table_sha256": file_sha256(table),
        "tier1_table_sha256": file_sha256(tier1_csv) if tier1_csv is not None else None,
        "groups": dict(Counter(s["group"] for s in studies)),
        "not_drawn": not_drawn,
        "container_review_path": str(out_dir / "review.csv"),
        "studies": studies,
    }
    # the review template is written last: its presence means the report is complete
    write_json_atomic(out_dir / "manifest.json", manifest)
    write_html(out_dir / "index.html", manifest, review)
    with (out_dir / "review.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_COLUMNS)
        w.writeheader()
        w.writerows(review)
    return manifest


# --------------------------------------------------------------------------- review check


def _answer(value: str) -> str:
    v = value.strip().lower().rstrip(".")
    return _ALIASES.get(v, v)


def check_review(review_csv: Path) -> tuple[int, dict[str, Any]]:
    """Validate a filled-in non-expert ``review.csv`` against its manifest and figures.

    Complete means: exactly the manifest's studies, every figure unchanged (sha256), every
    question ``yes``/``no``/``unsure``, a reviewer, a YYYY-MM-DD date, and a note on every row
    with a ``no``. Writes ``review_summary.json`` next to the CSV and returns ``(exit code,
    summary)``: 0 = complete and no ``no`` (studies with ``unsure`` are listed under
    ``needs_expert``; that is a valid outcome), 1 = complete with a ``no``, a failed automated
    grid check or a study that was not drawn, 2 = incomplete or inconsistent.
    """
    folder = review_csv.parent
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest.get("tier") != TIER:
        raise ValueError("this manifest is not from the non-expert report")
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
    said_no: set[str] = set()
    unsure: set[str] = set()
    counts: dict[str, Counter[str]] = {name: Counter() for name, _, _ in QUESTIONS}
    for r in rows:
        key = r.get("study_key", "")
        if key not in expected:
            continue
        vals = {name: _answer(r.get(name, "")) for name, _, _ in QUESTIONS}
        for name, v in vals.items():
            if v not in ANSWERS:
                problems.append(f"{key}: {name} is '{v}', expected yes, no or unsure")
            else:
                counts[name][v] += 1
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
        if "no" in vals.values():
            said_no.add(key)
            if not r.get("notes", ""):
                problems.append(f"{key}: a 'no' needs a note")
        if "unsure" in vals.values():
            unsure.add(key)
        image = folder / expected[key]["image_file"]
        if not image.exists() or file_sha256(image) != expected[key]["image_sha256"]:
            problems.append(f"{key}: figure is missing or changed since the report was made")
    auto_failed = sorted(
        k for k, s in expected.items() if any(not c["ok"] for c in s.get("checks", {}).values())
    )
    not_drawn = sorted(d["study_key"] for d in manifest.get("not_drawn", []))
    complete = not problems
    summary = {
        "schema": SCHEMA,
        "tier": TIER,
        "run_id": manifest["run_id"],
        "checked_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "review_sha256": file_sha256(review_csv),
        "manifest_sha256": file_sha256(folder / "manifest.json"),
        "n_studies": len(expected),
        "complete": complete,
        "n_no": len(said_no),
        "answered_no": sorted(said_no),
        "n_needs_expert": len(unsure - said_no),
        "needs_expert": sorted(unsure - said_no),
        "n_all_yes": len(set(expected) & set(seen)) - len(said_no | unsure),
        "automated_failed": auto_failed,
        "not_drawn": not_drawn,
        "by_question": {name: dict(c) for name, c in counts.items()},
        "reviewers": sorted({r.get("reviewer", "") for r in rows} - {""}),
        "expert_review": "not performed",
        "not_established": NOT_ESTABLISHED,
        "problems": problems,
    }
    write_json_atomic(folder / "review_summary.json", summary)
    any_failed = bool(said_no or auto_failed or not_drawn)
    code = EXIT_INCOMPLETE if not complete else EXIT_FAILED if any_failed else EXIT_OK
    return code, summary


def print_review_summary(summary: Mapping[str, Any], review_csv: Path) -> None:
    """Write the outcome of :func:`check_review` to stdout."""
    for p in summary["problems"]:
        sys.stdout.write(f"PROBLEM  {p}\n")
    sys.stdout.write(
        f"{summary['n_studies']} studies, complete: {summary['complete']}\n"
        f"  all yes:        {summary['n_all_yes']}\n"
        f"  needs expert:   {summary['n_needs_expert']} {summary['needs_expert']}\n"
        f"  answered no:    {summary['n_no']} {summary['answered_no']}\n"
        f"  failed automated grid checks: {summary['automated_failed']}\n"
        f"  not drawn: {summary['not_drawn']}\n"
        f"{NOT_ESTABLISHED}\n"
        f"summary: {review_csv.parent / 'review_summary.json'}\n"
    )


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
    ap.add_argument(
        "--max-studies",
        type=int,
        default=DEFAULT_MAX_STUDIES,
        help=f"cap after adding flagged studies (default {DEFAULT_MAX_STUDIES})",
    )
    ap.add_argument("--slices", type=int, default=6, help="crop slices drawn per study")
    ap.add_argument(
        "--crop-only",
        action="store_true",
        help="do not read the raw images (no magenta area, no automated grid checks)",
    )
    ap.add_argument(
        "--check-review", type=Path, default=None, help="validate a filled-in review.csv and exit"
    )
    args = ap.parse_args(argv)

    if args.check_review is not None:
        try:
            code, summary = check_review(args.check_review)
        except (OSError, ValueError, KeyError) as e:  # TestSetLockedError is an OSError
            sys.stderr.write(f"review not checked: {type(e).__name__}: {e}\n")
            return EXIT_INCOMPLETE
        print_review_summary(summary, args.check_review)
        return code
    if args.only_keys and not args.keys:
        ap.error("--only-keys needs --keys")
    cfg = PreprocessConfig()
    need_root = (
        None in (args.pre_dir, args.out_dir)
        or (not args.crop_only and None in (args.images_dir, args.gland_dir))
        or (args.qc_auto is None and not args.no_qc_auto)
    )
    root = data_root() if need_root else Path()
    sources = load_sources()
    pre = args.pre_dir or root / "preprocessed" / f"v{cfg.version}"
    images = glands = None
    if not args.crop_only:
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
    try:
        manifest = run_nonexpert(
            pre,
            out,
            images_dir=images,
            gland_dir=glands,
            tier1_csv=tier1,
            rule=SampleRule(d.n_truncated, d.n_partial_dwi, d.n_oblique, d.n_other, args.seed),
            explicit_keys=args.keys,
            only_requested=args.only_keys,
            max_studies=args.max_studies,
            n_slices=args.slices,
            run_id=run_id,
        )
    except (TestSetLockedError, ValueError, FileExistsError, FileNotFoundError) as e:
        sys.stderr.write(f"non-expert report refused: {e}\n")
        return EXIT_INCOMPLETE
    sys.stdout.write(
        f"{len(manifest['studies'])} studies drawn: {manifest['groups']}\n"
        f"report:  {out / 'index.html'}\nreview:  {out / 'review.csv'}\n"
    )
    for nd in manifest["not_drawn"]:
        sys.stdout.write(f"NOT DRAWN  {nd['study_key']}: {nd['error']}\n")
    return EXIT_FAILED if manifest["not_drawn"] else EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
