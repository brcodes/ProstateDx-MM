"""Case and lesion labels: definitions, binarization and the TRIPOD-style flow (``LABELS.md``).

Label definitions (verified against the ``picai_labels`` README at the pinned commit):

* **Case label** ``y = 1`` iff ``case_csPCa == "YES"`` iff ``case_ISUP >= 2`` (histology).
  Negatives are histology ISUP <= 1 **or** MRI-only (PI-RADS <= 2, no tissue sampling, no
  follow-up). See :func:`verification`.
* **Lesion masks** come in two encodings:

  ================================  ===========  ==========================
  source                            voxel values  csPCa (ISUP >= 2) voxels
  ================================  ===========  ==========================
  ``human_expert/resampled``         0, 2-5       value >= 2 (value = ISUP)
  ``human_expert/Pooch25``           0, 1         value == 1
  ``AI/Bosma22a``                    0, 1         value == 1
  ================================  ===========  ==========================

  Value 0 means background or ISUP <= 1. :func:`binarize_lesion_mask` maps every source to
  ``{0, 1}`` and rejects values the source's encoding does not allow.

The ``histopath_type`` column used by :func:`verification` is a leakage column: it is used
here only to *describe* the reference standard (flow diagram, subgroups), never as a feature.
"""

from __future__ import annotations

import argparse
import re
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from prostatedx.data.manifests import REPO_ROOT, data_root, load_sources
from prostatedx.data.marksheet import LABEL_COLUMN, labels, load_marksheet
from prostatedx.data.splits import DEV_FOLDS
from prostatedx.utils.logging import get_logger, log_fields
from prostatedx.utils.test_lock import LOCKED_FOLD

log = get_logger(__name__)

LESION_DIR = "csPCa_lesion_delineations"


class LesionSource(StrEnum):
    """Where a study's lesion mask comes from, in order of preference for training targets."""

    HUMAN_RESAMPLED = "human_expert/resampled"
    HUMAN_POOCH25 = "human_expert/Pooch25"
    AI_BOSMA22A = "AI/Bosma22a"


#: Voxel values each source may contain (README "Label Mapping of csPCa Annotations").
ALLOWED_VALUES: dict[LesionSource, frozenset[int]] = {
    LesionSource.HUMAN_RESAMPLED: frozenset({0, 2, 3, 4, 5}),
    LesionSource.HUMAN_POOCH25: frozenset({0, 1}),
    LesionSource.AI_BOSMA22A: frozenset({0, 1}),
}

#: Human sources are preferred; AI masks are a last resort and must be opted into.
PREFERENCE: tuple[LesionSource, ...] = (
    LesionSource.HUMAN_RESAMPLED,
    LesionSource.HUMAN_POOCH25,
    LesionSource.AI_BOSMA22A,
)


class LabelError(ValueError):
    """Raised when labels violate the documented definitions."""


def binarize_lesion_mask(mask: npt.NDArray[Any], source: LesionSource) -> npt.NDArray[np.uint8]:
    """Map a lesion mask to binary csPCa (1 = ISUP >= 2, 0 = background / ISUP <= 1).

    Shape, axis order and spacing are unchanged (the function is voxel-wise). Raises
    :class:`LabelError` if ``mask`` holds a value the source's encoding does not allow
    (e.g. a ``1`` in an original human annotation, where 1 is undefined).
    """
    arr = np.asarray(mask)
    if not np.issubdtype(arr.dtype, np.integer):
        if not np.all(np.equal(np.mod(arr, 1), 0)):
            raise LabelError(f"{source.value}: non-integer label values")
        arr = arr.astype(np.int64)
    present = {int(v) for v in np.unique(arr)}
    bad = present - ALLOWED_VALUES[source]
    if bad:
        raise LabelError(f"{source.value}: unexpected label values {sorted(bad)}")
    threshold = 2 if source is LesionSource.HUMAN_RESAMPLED else 1
    return (arr >= threshold).astype(np.uint8)


def select_lesion_source(
    available: set[LesionSource], *, allow_ai: bool = False
) -> LesionSource | None:
    """Pick the preferred lesion source among ``available`` (``None`` if none is usable)."""
    for src in PREFERENCE:
        if src in available and (allow_ai or src is not LesionSource.AI_BOSMA22A):
            return src
    return None


def lesion_source_table(
    labels_dir: Path, keys: list[str], *, allow_ai: bool = False
) -> pd.DataFrame:
    """Which lesion source each study uses (file presence only; no voxels are read).

    Returns a frame indexed by study key with columns ``source`` (``None`` if no usable mask)
    and one boolean column per source. Expected layout:
    ``<labels_dir>/csPCa_lesion_delineations/<source>/<study_key>.nii.gz``.
    """
    present = {
        src: {
            p.name.removesuffix(".nii.gz")
            for p in (labels_dir / LESION_DIR / src.value).glob("*.nii.gz")
        }
        for src in LesionSource
    }
    rows = []
    for k in keys:
        avail = {src for src in LesionSource if k in present[src]}
        chosen = select_lesion_source(avail, allow_ai=allow_ai)
        rows.append(
            {
                "study_key": k,
                "source": chosen.value if chosen else None,
                **{src.value: src in avail for src in LesionSource},
            }
        )
    return pd.DataFrame(rows).set_index("study_key")


# ----------------------------------------------------------------------------- case labels
def verification(marksheet: pd.DataFrame) -> pd.Series:
    """How each study's label was established (descriptive / stratification only).

    ``histology``: a tissue sampling procedure is recorded (``histopath_type`` present).
    ``mri_only``: no tissue sampling, so a negative confirmed by MRI alone (PI-RADS <= 2).
    """
    return (
        marksheet["histopath_type"]
        .notna()
        .map({True: "histology", False: "mri_only"})
        .rename("verification")
    )


def check_label_consistency(marksheet: pd.DataFrame) -> None:
    """Raise :class:`LabelError` if case labels contradict the documented definitions.

    Checks: ``case_csPCa == YES`` iff ``case_ISUP >= 2``; every positive has histology.
    Pass development studies only (rule 2): this reads label columns.
    """
    y = labels(marksheet)
    isup = pd.to_numeric(marksheet["case_ISUP"], errors="coerce")
    if isup.isna().any():
        raise LabelError(f"{int(isup.isna().sum())} studies without case_ISUP")
    mismatch = int(((isup >= 2).astype("int8") != y).sum())
    if mismatch:
        raise LabelError(f"{mismatch} studies where {LABEL_COLUMN} disagrees with case_ISUP >= 2")
    unverified_pos = int(((y == 1) & (verification(marksheet) == "mri_only")).sum())
    if unverified_pos:
        raise LabelError(f"{unverified_pos} positives without a histology procedure")


def label_flow(marksheet: pd.DataFrame, folds: dict[int, list[str]]) -> dict[str, Any]:
    """Counts for the TRIPOD-style flow diagram.

    Locked fold 4 contributes **counts only** (studies, patients, positives), the same
    exception ``data-facts`` uses; the verification breakdown is computed on folds 0-3 only.
    """
    y = labels(marksheet)
    out: dict[str, Any] = {
        "marksheet_studies": len(marksheet),
        "marksheet_patients": int(marksheet["patient_id"].nunique()),
        "folds": {},
    }
    in_folds = {k for keys in folds.values() for k in keys}
    out["not_in_folds"] = len(set(marksheet.index) - in_folds)
    dev_keys = [k for f in DEV_FOLDS for k in folds[f]]
    for f, keys in sorted(folds.items()):
        sub = marksheet.loc[marksheet.index.intersection(keys)]
        row: dict[str, int] = {
            "studies": len(sub),
            "patients": int(sub["patient_id"].nunique()),
            "positive": int(y.loc[sub.index].sum()),
        }
        if f != LOCKED_FOLD:
            v = verification(sub)
            neg = y.loc[sub.index] == 0
            row["negative_histology"] = int((neg & (v == "histology")).sum())
            row["negative_mri_only"] = int((neg & (v == "mri_only")).sum())
        out["folds"][f] = row
    dev = marksheet.loc[dev_keys]
    out["dev"] = {
        "studies": len(dev),
        "patients": int(dev["patient_id"].nunique()),
        "positive": int(labels(dev).sum()),
        "negative_histology": sum(out["folds"][f]["negative_histology"] for f in DEV_FOLDS),
        "negative_mri_only": sum(out["folds"][f]["negative_mri_only"] for f in DEV_FOLDS),
    }
    return out


def render_flow(flow: dict[str, Any], labels_commit: str) -> str:
    """Render :func:`label_flow` as a Mermaid flow diagram plus a per-fold table."""
    d = flow["dev"]
    t = flow["folds"][LOCKED_FOLD]
    mermaid = "\n".join(
        [
            "```mermaid",
            "flowchart TD",
            f'  A["PI-CAI public marksheet<br/>{flow["marksheet_studies"]} studies, '
            f'{flow["marksheet_patients"]} patients"]',
            f'  A --> X["Not in an official fold: {flow["not_in_folds"]}"]',
            f'  A --> D["Development, folds 0-3<br/>{d["studies"]} studies, '
            f'{d["patients"]} patients"]',
            f'  A --> T["Locked internal test, fold 4<br/>{t["studies"]} studies, '
            f'{t["patients"]} patients, {t["positive"]} csPCa+<br/>(counts only until sap-v1)"]',
            f'  D --> P["csPCa+ (ISUP >= 2, histology): {d["positive"]}"]',
            f'  D --> NH["Negative, histology ISUP <= 1: {d["negative_histology"]}"]',
            f'  D --> NM["Negative, MRI only (PI-RADS <= 2, no biopsy): {d["negative_mri_only"]}"]',
            "```",
        ]
    )
    header = "| fold | studies | patients | csPCa+ | neg (histology) | neg (MRI only) |"
    lines = [header, "|---|---|---|---|---|---|"]
    for f, r in sorted(flow["folds"].items()):
        name = f"{f} (LOCKED)" if f == LOCKED_FOLD else str(f)
        nh = r.get("negative_histology", "locked")
        nm = r.get("negative_mri_only", "locked")
        lines.append(
            f"| {name} | {r['studies']} | {r['patients']} | {r['positive']} | {nh} | {nm} |"
        )
    return (
        f"Generated by `make labels-flow` from picai_labels @ `{labels_commit[:8]}`.\n\n"
        + mermaid
        + "\n\n"
        + "\n".join(lines)
        + "\n"
    )


FLOW_BEGIN = "<!-- labels-flow:begin -->"
FLOW_END = "<!-- labels-flow:end -->"


def replace_block(doc: str, body: str) -> str:
    """Replace the text between the flow markers in ``doc`` (markers must exist once)."""
    pattern = re.compile(re.escape(FLOW_BEGIN) + r".*?" + re.escape(FLOW_END), re.DOTALL)
    if len(pattern.findall(doc)) != 1:
        raise ValueError("document must contain exactly one labels-flow block")
    return pattern.sub(lambda _m: f"{FLOW_BEGIN}\n{body}{FLOW_END}", doc)


def main(argv: list[str] | None = None) -> None:
    """``make labels-flow``: check label consistency (dev) and write the flow into LABELS.md."""
    from prostatedx.data.facts import load_folds

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--doc", type=Path, default=REPO_ROOT / "docs" / "LABELS.md")
    args = ap.parse_args(argv)
    sources = load_sources()
    labels_dir = data_root() / sources["picai_labels"]["local_dir"]
    ms = load_marksheet(labels_dir / "clinical_information" / "marksheet.csv")
    folds = load_folds()
    dev_keys = [k for f in DEV_FOLDS for k in folds[f]]
    check_label_consistency(ms.loc[dev_keys])
    body = render_flow(label_flow(ms, folds), sources["picai_labels"]["commit"])
    args.doc.write_text(replace_block(args.doc.read_text(), body))
    log.info("labels flow written", extra=log_fields(doc=str(args.doc)))


if __name__ == "__main__":
    main()
