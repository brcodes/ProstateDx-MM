"""Profile the local data and write ``docs/DATA.md`` (``make data-facts``).

Test-lock policy (CLAUDE.md hard rules 2-3): for PI-CAI fold 4 and Prostate158 this script
reports **counts and IDs only** (study counts, positives, centers, file presence). Every
distribution, missingness profile, single-variable AUROC, spacing inventory and PI-RADS
profile is computed on development folds 0-3 only. Prostate158 checks are limited to the
Phase 0 open items: file inventory, license, positives count, DWI/ADC header facts.

Usage: ``python -m prostatedx.data.facts [--out docs/DATA.md]``
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from prostatedx.data.manifests import MANIFEST_DIR, REPO_ROOT, data_root, load_sources
from prostatedx.data.marksheet import labels, load_marksheet
from prostatedx.utils.logging import get_logger, log_fields

log = get_logger(__name__)
SEQUENCES = ("t2w", "adc", "hbv", "sag", "cor")
DEV_FOLDS = (0, 1, 2, 3)


# ----------------------------------------------------------------------------- helpers
def load_folds() -> dict[int, list[str]]:
    """Official fold -> study keys (IDs only)."""
    doc = json.loads((MANIFEST_DIR / "splits" / "picai_official_folds.json").read_text())
    return {int(k.removeprefix("fold")): v for k, v in doc["folds"].items()}


def fold_of(folds: dict[int, list[str]]) -> dict[str, int]:
    """Study key -> fold index."""
    return {k: f for f, keys in folds.items() for k in keys}


def patient_disjoint(folds: dict[int, list[str]]) -> dict[str, int]:
    """Number of shared patient IDs for each fold pair (all zeros = patient-disjoint)."""
    pats = {f: {k.split("_")[0] for k in keys} for f, keys in folds.items()}
    return {f"{a}-{b}": len(pats[a] & pats[b]) for a, b in itertools.combinations(sorted(pats), 2)}


def single_variable_auroc(x: pd.Series, y: pd.Series) -> tuple[float, int]:
    """AUROC of a raw variable for the label over rows where it is present."""
    m = x.notna()
    if m.sum() < 2 or y[m].nunique() < 2:
        return float("nan"), int(m.sum())
    return float(roc_auc_score(y[m], x[m])), int(m.sum())


def md_table(rows: Iterable[dict[str, Any]]) -> str:
    """Render a list of dicts as a Markdown table."""
    rows = list(rows)
    if not rows:
        return "_(none)_\n"
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = [f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.values()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- sections
def section_folds(ms: pd.DataFrame, folds: dict[int, list[str]]) -> str:
    """Fold composition (counts only, all folds) + patient-disjointness."""
    y = labels(ms)
    rows = []
    for f, keys in sorted(folds.items()):
        sub = ms.loc[ms.index.intersection(keys)]
        row: dict[str, Any] = {
            "fold": f"{f}{' (LOCKED test)' if f == 4 else ''}",
            "studies": len(keys),
            "in marksheet": len(sub),
            "patients": sub.patient_id.nunique(),
            "csPCa+": int(y.loc[sub.index].sum()),
        }
        for c in sorted(ms.center.unique()):
            row[c] = int((sub.center == c).sum())
        rows.append(row)
    overlap = patient_disjoint(folds)
    disjoint = all(v == 0 for v in overlap.values())
    union = set().union(*map(set, folds.values()))
    return (
        "## Official folds (picai_baseline)\n\n"
        + md_table(rows)
        + f"\nPatient-disjoint across all fold pairs: **{disjoint}** (shared patients per pair: "
        f"{overlap}).  \nStudies covered by folds: {len(union)} / marksheet {len(ms)}.\n"
    )


def section_marksheet_dev(ms: pd.DataFrame, dev_keys: list[str]) -> str:
    """Missingness, medians, single-variable AUROCs on development folds only."""
    dev = ms.loc[dev_keys]
    y = labels(dev)
    rows = []
    for col in ("patient_age", "psa", "psad", "prostate_volume"):
        x = pd.to_numeric(dev[col], errors="coerce")
        auc, n = single_variable_auroc(x, y)
        rows.append(
            {
                "field": col,
                "missing": int(x.isna().sum()),
                "median": float(x.median()),
                "IQR": f"{x.quantile(0.25):.2f}-{x.quantile(0.75):.2f}",
                "AUROC (n)": f"{auc:.3f} ({n})",
            }
        )
    psa = pd.to_numeric(dev.psa, errors="coerce")
    vol = pd.to_numeric(dev.prostate_volume, errors="coerce")
    psad = pd.to_numeric(dev.psad, errors="coerce")
    derived = psa / vol
    both = derived.notna() & psad.notna()
    r = float(np.corrcoef(derived[both], psad[both])[0, 1]) if both.sum() > 2 else float("nan")
    hist = dev.histopath_type.fillna("<missing>").value_counts()
    return (
        f"## Marksheet profile — development folds 0-3 only (n = {len(dev)})\n\n"
        f"Studies {len(dev)}, patients {dev.patient_id.nunique()}, csPCa+ {int(y.sum())}.\n\n"
        + md_table(rows)
        + f"\nReported PSAD vs PSA/volume: Pearson r = {r:.3f} (n = {int(both.sum())}). "
        "Never reconcile one from the other silently.\n\n"
        "`histopath_type` (leakage column, reported only to document the trap): "
        + ", ".join(f"{k} {v}" for k, v in hist.items())
        + "\n"
    )


def section_pirads_dev(ms: pd.DataFrame, dev_keys: list[str]) -> str:
    """PI-RADS field coverage (stratification only; never a benchmark)."""
    dev = ms.loc[dev_keys]
    raw = dev.lesion_PIRADS.astype(str)
    present = raw.str.fullmatch(r"[0-9](,[0-9])*")
    max_pirads = raw[present].str.split(",").map(lambda v: max(int(i) for i in v))
    counts = max_pirads.value_counts().sort_index()
    return (
        "## PI-RADS coverage — development folds only (stratification only, rule 5)\n\n"
        f"Parseable `lesion_PIRADS`: {int(present.sum())} / {len(dev)}. "
        "Case-level max PI-RADS: " + ", ".join(f"{k}: {v}" for k, v in counts.items()) + "\n"
    )


def section_annotations(labels_dir: Path, all_keys: set[str]) -> str:
    """Coverage of lesion and gland annotations (file presence only)."""
    subdirs = {
        "lesion human_expert/resampled": "csPCa_lesion_delineations/human_expert/resampled",
        "lesion human_expert/Pooch25": "csPCa_lesion_delineations/human_expert/Pooch25",
        "lesion AI/Bosma22a": "csPCa_lesion_delineations/AI/Bosma22a",
        "gland AI/Bosma22b": "anatomical_delineations/whole_gland/AI/Bosma22b",
        "zonal AI/Yuan23": "anatomical_delineations/zonal_pz_tz/AI/Yuan23",
    }
    rows = []
    covered: dict[str, set[str]] = {}
    for name, rel in subdirs.items():
        keys = {p.name.removesuffix(".nii.gz") for p in (labels_dir / rel).glob("*.nii.gz")}
        covered[name] = keys
        rows.append({"source": name, "files": len(keys), "in marksheet": len(keys & all_keys)})
    human = covered["lesion human_expert/resampled"] | covered["lesion human_expert/Pooch25"]
    return (
        "## Annotation coverage (file presence, all studies)\n\n"
        + md_table(rows)
        + f"\nStudies with a human-expert lesion label (resampled + Pooch25): "
        f"{len(human & all_keys)} / {len(all_keys)}.\n"
    )


def inventory_images(images_dir: Path, folds: dict[int, list[str]]) -> str:
    """Sequence presence (all folds, counts) and spacing per center (dev folds only).

    Reads MHA **headers only** (no pixel data). Expected layout:
    ``<images>/<patient_id>/<patient_id>_<study_id>_<seq>.mha``.
    """
    import SimpleITK as sitk  # noqa: N813 - heavy import, only when images exist

    present: dict[str, set[str]] = {s: set() for s in SEQUENCES}
    paths: dict[tuple[str, str], Path] = {}
    for p in images_dir.rglob("*.mha"):
        stem = p.name.removesuffix(".mha")
        key, _, seq = stem.rpartition("_")
        if seq in present:
            present[seq].add(key)
            paths[(key, seq)] = p
    f_of = fold_of(folds)
    pres_rows = []
    for f, keys in sorted(folds.items()):
        ks = set(keys)
        pres_rows.append({"fold": f, **{s: len(present[s] & ks) for s in SEQUENCES}})
    dev = [k for f in DEV_FOLDS for k in folds[f]]
    spacing: Counter[tuple[str, str]] = Counter()
    reader: Any = sitk.ImageFileReader()  # type: ignore[no-untyped-call]  # no stubs
    for key in dev:
        t2w = paths.get((key, "t2w"))
        if t2w is None:
            continue
        reader.SetFileName(str(t2w))
        reader.ReadImageInformation()  # header only, no pixel data
        sx, sy, sz = reader.GetSpacing()  # SimpleITK order: x, y, z (mm)
        spacing[(f"{sz:.2f}x{sy:.3f}x{sx:.3f}", str(f_of.get(key)))] += 1
    sp = Counter(s for (s, _), n in spacing.items() for _ in range(n))
    sp_rows = [{"T2W spacing z x y x x (mm)": s, "studies": n} for s, n in sp.most_common(10)]
    return (
        "## Image inventory\n\nSequence files present per fold (counts only):\n\n"
        + md_table(pres_rows)
        + "\nT2W spacing, development folds only (top 10):\n\n"
        + md_table(sp_rows)
    )


def prostate158_facts(root: Path) -> str:
    """Phase 0 open items for Prostate158 via the sanctioned audit (counts and metadata only).

    Also writes the commit-safe external manifest (case IDs + license fields).
    """
    from prostatedx.data.external import (
        ARTICLE_N_PCA,
        audit_prostate158,
        case_level_eligible,
        write_manifest,
    )

    audits, ids = audit_prostate158(root)
    lic: dict[str, Any] = {}
    for rec in ("6481141", "6592345"):
        f = MANIFEST_DIR / "zenodo" / f"{rec}.license.json"
        if f.exists():
            lic[rec] = json.loads(f.read_text()).get("license")
    out = ["## Prostate158 (LOCKED external test — counts and metadata only)\n"]
    if not ids:
        out.append("_not downloaded (`make data-fetch-p158`)_\n")
        return "\n".join(out)
    write_manifest(ids, lic)
    out.append(
        f"Case IDs: `data_manifests/external/prostate158.json`. Zenodo license field: `{lic}`.\n"
    )
    rows = [
        {
            "split": a.split,
            "cases": a.n_cases,
            "any reader-1 tumor mask (PI-RADS >= 4)": a.n_any_tumor_reader1,
            "reader 1 and 2": a.n_tumor_reader1_and_reader2,
            "anatomy mask": a.n_anatomy_mask_nonempty,
            "DWI ndim": a.dwi_ndim,
            "missing images": a.missing_images or "none",
        }
        for a in audits
    ]
    out.append(md_table(rows))
    for a in audits:
        out.append(
            f"\n**{a.split}** — tumor files present: {a.tumor_file_present}; CSVs: {a.csv_files}; "
            f"spacing (x,y,z mm): {a.spacing_mm}; NIfTI descrip: {a.nifti_descrip or 'empty'}; "
            f"other files: {a.other_files or 'none'}\n"
        )
    n_pos = sum(a.n_any_tumor_reader1 for a in audits)
    eligible = case_level_eligible(audits)
    verdict = "ELIGIBLE" if eligible else "NOT eligible (lesion- and gland-level only)"
    out.append(
        f"\n**ADR-0007 case-level gate:** {n_pos} cases with a non-empty reader-1 tumor mask vs "
        f"{ARTICLE_N_PCA} histologically verified PCa in the data article -> secondary "
        f"case-level analysis {verdict}"
        ". Gland segmentation and lesion detection are the primary external analyses.\n"
    )
    return "\n".join(out)


# ----------------------------------------------------------------------------- main
def build_report(root: Path) -> str:
    """Assemble the full DATA.md text from local data."""
    sources = load_sources()
    labels_dir = root / sources["picai_labels"]["local_dir"]
    ms = load_marksheet(labels_dir / "clinical_information" / "marksheet.csv")
    folds = load_folds()
    dev_keys = [k for f in DEV_FOLDS for k in folds[f]]
    parts = [
        "# DATA — generated by `make data-facts`\n",
        f"_Generated {datetime.now(UTC):%Y-%m-%d %H:%M} UTC. Do not edit by hand; edit "
        "`src/prostatedx/data/facts.py`._\n",
        "Fold 4 and Prostate158 are locked: only counts, IDs and file presence are reported "
        "for them (CLAUDE.md rules 2-3).\n",
        "## Sources\n",
        f"- picai_labels @ `{sources['picai_labels']['commit']}`\n"
        f"- picai_baseline splits @ `{sources['picai_baseline']['commit']}`\n"
        + "".join(
            f"- Zenodo {v['record']} ({k}) — pinned md5s in "
            f"`data_manifests/zenodo/{v['record']}.json`\n"
            for k, v in sources["zenodo"].items()
        ),
        section_folds(ms, folds),
        section_marksheet_dev(ms, dev_keys),
        section_pirads_dev(ms, dev_keys),
        section_annotations(labels_dir, set(ms.index)),
    ]
    images = root / sources["zenodo"]["picai_images"]["local_dir"]
    parts.append(
        inventory_images(images, folds)
        if images.exists()
        else "## Image inventory\n\n_images not downloaded_\n"
    )
    parts.append(prostate158_facts(root))
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "DATA.md")
    args = ap.parse_args(argv)
    text = build_report(data_root())
    args.out.write_text(text)
    log.info("wrote data facts", extra=log_fields(path=str(args.out)))


if __name__ == "__main__":
    main()
