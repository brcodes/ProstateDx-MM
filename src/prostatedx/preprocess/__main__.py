"""Preprocess the PI-CAI MHA archive: ``python -m prostatedx.preprocess`` (``make preprocess``).

This is the generic, label-blind QC run allowed on every study (CLAUDE.md hard rule 2
exception): all studies, fold 4 included, go through the identical pipeline with only images
and the Bosma22b whole-gland masks; no csPCa labels or lesion annotations are read. Training
code must still filter fold 4 out of what it loads (``utils.test_lock.drop_locked``).

Outputs under ``--out-dir``: ``<key>_{t2w,adc,hbv,gland}.nii.gz`` + ``<key>.json`` per study
and ``qc_table.csv`` (one row per study, reason codes, no labels). Re-runs skip studies whose
sidecar exists unless ``--overwrite``.
"""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

from prostatedx.data.manifests import data_root, load_sources
from prostatedx.io.mha import discover_keys, read_gland_mask, read_picai_study
from prostatedx.preprocess.config import PreprocessConfig
from prostatedx.preprocess.pipeline import preprocess_study
from prostatedx.preprocess.qc import Reason
from prostatedx.preprocess.sidecar import write_study
from prostatedx.utils.logging import get_logger, log_fields
from prostatedx.utils.test_lock import is_locked_study

log = get_logger(__name__)
GLAND_SUBDIR = Path("anatomical_delineations/whole_gland/AI/Bosma22b")
QC_COLUMNS = (
    "study_key",
    "fold4_locked",
    "passed",
    "errors",
    "warnings",
    "adc_unit",
    "fov_coverage_adc",
    "fov_coverage_hbv",
    "gland_fraction_outside",
    "t2w_spacing_xyz",
)


def _row(key: str, side: dict[str, Any]) -> dict[str, Any]:
    qc = side.get("qc", {})
    return {
        "study_key": key,
        "fold4_locked": is_locked_study(key),
        "passed": qc.get("passed"),
        "errors": ";".join(qc.get("errors", [])),
        "warnings": ";".join(qc.get("warnings", [])),
        "adc_unit": side.get("adc_units", {}).get("detected", ""),
        "fov_coverage_adc": side.get("fov_coverage", {}).get("adc", ""),
        "fov_coverage_hbv": side.get("fov_coverage", {}).get("hbv", ""),
        "gland_fraction_outside": side.get("crop", {}).get("gland_fraction_outside", ""),
        "t2w_spacing_xyz": side.get("inputs", {}).get("t2w", {}).get("spacing_xyz", ""),
    }


def process_one(key: str, images: Path, glands: Path, out: Path, overwrite: bool) -> dict[str, Any]:
    """Preprocess one study and write its outputs; returns its QC-table row."""
    sidecar_path = out / f"{key}.json"
    if sidecar_path.exists() and not overwrite:
        return _row(key, json.loads(sidecar_path.read_text()))
    raw = read_picai_study(images, key, allow_locked_for_qc=True)
    gland = read_gland_mask(glands, key, allow_locked_for_qc=True)
    if gland is None:
        res = preprocess_study(raw, crop="center")
        res.qc.add(Reason.GLAND_MASK_MISSING, "no Bosma22b file")
        res.sidecar["qc"] = res.qc.to_dict()
    else:
        res = preprocess_study(raw, PreprocessConfig(), crop="gland", gland_mask=gland)
    if res.image is not None and res.reference is not None and res.passed:
        chans = {seq: res.image[i] for i, seq in enumerate(("t2w", "adc", "hbv"))}
        write_study(out, key, chans, res.masks, res.reference, res.sidecar)
    else:
        out.mkdir(parents=True, exist_ok=True)
        sidecar_path.write_text(
            json.dumps(res.sidecar, indent=1, sort_keys=True, default=str) + "\n"
        )
    log.info("preprocessed", extra=log_fields(study=key, passed=res.passed, errors=res.qc.errors))
    return _row(key, res.sidecar)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--images-dir", type=Path, default=None, help="default: $DATA/picai/images")
    ap.add_argument("--gland-dir", type=Path, default=None, help="default: picai_labels Bosma22b")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: $DATA/preprocessed/v<ver>")
    ap.add_argument(
        "--limit", type=int, default=None, help="first N studies (3, then 30, then all)"
    )
    ap.add_argument("--keys", nargs="*", default=None, help="explicit study keys")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    root = data_root() if None in (args.images_dir, args.gland_dir, args.out_dir) else Path()
    sources = load_sources()
    images = args.images_dir or root / sources["zenodo"]["picai_images"]["local_dir"]
    glands = args.gland_dir or root / sources["picai_labels"]["local_dir"] / GLAND_SUBDIR
    out = args.out_dir or root / "preprocessed" / f"v{PreprocessConfig().version}"
    keys = args.keys or discover_keys(images)
    if args.limit is not None:
        keys = keys[: args.limit]
    log.info("preprocess start", extra=log_fields(n=len(keys), out=str(out)))
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as ex:
            job = partial(
                process_one, images=images, glands=glands, out=out, overwrite=args.overwrite
            )
            rows = list(ex.map(job, keys))
    else:
        rows = [process_one(k, images, glands, out, args.overwrite) for k in keys]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "qc_table.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=QC_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    n_pass = sum(bool(r["passed"]) for r in rows)
    log.info("preprocess done", extra=log_fields(n=len(rows), passed=n_pass))


if __name__ == "__main__":
    main()
