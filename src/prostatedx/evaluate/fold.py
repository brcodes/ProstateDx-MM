"""Score one trained fold for GATE 3: ``python -m prostatedx.evaluate.fold --run-dir <run>``.

Loads the run's last checkpoint, predicts its held-out **development** fold on the CPU, and
writes into the run directory:

* ``metrics.json``: aggregates only (publishable): case AUROC, lesion AP and lesion sensitivity
  (``picai_eval``), gland Dice, gland volume against the masks and against the report, the paired
  AUROC difference to another run (``--compare``), and the GATE 3 checks;
* ``eval_cases.csv``: one row per study (never committed; the publisher withholds it).

The GATE 3 limits are the constants below. They were written down before any trained model
existed (ADR-0014) and are not to be changed after a result has been seen.

Lesions are scored on the preprocessed crop (20 x 256 x 256 at 3.0 x 0.5 x 0.5 mm). The part of a
lesion outside the crop is in neither the target nor the prediction.

The report's prostate volume is a reference value here, never a model input (hard rule 4).
Locked data cannot be reached: the validation fold comes from ``cv_splits`` (folds 0-3), and
``report_volumes`` refuses fold-4 keys.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from prostatedx.data.marksheet import report_volumes
from prostatedx.data.splits import DEV_FOLDS, patient_of
from prostatedx.evaluate.bootstrap import N_BOOT_DEFAULT, bootstrap_metric
from prostatedx.evaluate.case_level import compare_models
from prostatedx.evaluate.detection import (
    bootstrap_detection,
    detection_map_from_softmax,
    evaluate_detection,
    summarize,
)
from prostatedx.evaluate.gland import bland_altman, dice, volume_ml
from prostatedx.evaluate.metrics import METRICS
from prostatedx.models.prostatedx_mm import GLAND_CH, LESION_CH
from prostatedx.train.data import DataConfig, ProstateDataModule
from prostatedx.train.module import ProstateDxModule
from prostatedx.train.tracking import write_json
from prostatedx.utils import provenance
from prostatedx.utils.logging import get_logger, log_fields

log = get_logger(__name__)

# GATE 3 limits (ADR-0014), for the multimodal model on fold 0.
GATE3_MIN_CASE_AUROC = 0.80
GATE3_MIN_LESION_AP = 0.34
GATE3_MAX_VOLUME_BIAS_ML = 5.0
GATE3_MAX_EXTRA_LOA_ML = 5.0

#: Largest accepted gap between the logits here (CPU, float32) and in ``oof.csv`` (GPU, mixed
#: precision); more than this means another checkpoint or other data.
MAX_LOGIT_GAP = 0.1
CASE_COLUMNS = (
    "study_key",
    "y",
    "case_logit",
    "gland_dice",
    "volume_model_ml",
    "volume_mask_ml",
    "volume_report_ml",
    "has_lesion_target",
)


@dataclass(frozen=True)
class CaseResult:
    """Everything scored for one study except its detection map. Volumes in mL."""

    study_key: str
    y: int
    case_logit: float
    gland_dice: float
    volume_model_ml: float
    volume_mask_ml: float
    volume_report_ml: float  # NaN if the report gives none
    has_lesion_target: int  # 1 if the usable target holds a lesion inside the crop


@dataclass
class FoldPredictions:
    """Per-study results plus the inputs ``picai_eval`` needs (studies with a lesion target)."""

    cases: list[CaseResult]
    det_maps: dict[str, np.ndarray]
    lesions: dict[str, np.ndarray]


@torch.no_grad()
def predict_fold(
    module: ProstateDxModule, items: Iterable[dict[str, Any]], report_ml: Mapping[str, float]
) -> FoldPredictions:
    """Predict each study once (batch of 1, eval mode, on the module's device)."""
    module.eval()
    spacing = module.model_cfg.spacing_zyx
    out = FoldPredictions([], {}, {})
    for i, it in enumerate(items):
        key = str(it["key"])
        pred = module(
            it["image"][None].to(module.device),
            it["age"][None].to(module.device),
            it["psa"][None].to(module.device),
        )
        prob = torch.sigmoid(pred.seg_logits[0]).float().cpu().numpy()
        gland = it["gland"][0].numpy() > 0.5
        lesion = (it["lesion"][0].numpy() > 0.5).astype(np.uint8)
        has_lesion = 0
        if float(it["lesion_valid"]) > 0.5:
            det = detection_map_from_softmax(prob[LESION_CH])
            out.det_maps[key] = det.astype(np.float32)
            out.lesions[key] = lesion
            has_lesion = int(lesion.any())
        out.cases.append(
            CaseResult(
                study_key=key,
                y=int(it["y"]),
                case_logit=float(pred.case_logit[0]),
                gland_dice=dice(prob[GLAND_CH] > 0.5, gland),
                volume_model_ml=float(pred.gland_volume_ml[0]),
                volume_mask_ml=volume_ml(gland, spacing),
                volume_report_ml=float(report_ml.get(key, math.nan)),
                has_lesion_target=has_lesion,
            )
        )
        if (i + 1) % 25 == 0:
            log.info("scored", extra=log_fields(n=i + 1))
    return out


def _agreement(method: np.ndarray, reference: np.ndarray) -> dict[str, Any] | None:
    ok = np.isfinite(method) & np.isfinite(reference)
    if ok.sum() < 3:
        return None
    return {
        "difference_ml": bland_altman(method, reference),
        "log_ratio": bland_altman(method, reference, log=True),
    }


def score_fold(
    preds: FoldPredictions,
    seed: int,
    n_boot: int = N_BOOT_DEFAULT,
    other_logits: Mapping[str, float] | None = None,
    other_name: str = "other",
) -> dict[str, Any]:
    """Aggregate metrics of one fold (no per-study values). See the module docstring.

    ``other_logits`` (another model's case logits on exactly the same studies) adds the paired
    ΔAUROC, this model minus the other.
    """
    cases = preds.cases
    keys = [c.study_key for c in cases]
    y = np.array([c.y for c in cases])
    logit = np.array([c.case_logit for c in cases])
    groups = np.array([patient_of(k) for k in keys])
    prob: dict[Hashable, float] = {
        k: float(p) for k, p in zip(keys, 1 / (1 + np.exp(-logit)), strict=True)
    }

    scored = [k for k in keys if k in preds.det_maps]
    label: dict[Hashable, int] = {k: int(v) for k, v in zip(keys, y, strict=True)}
    metrics = evaluate_detection(
        [preds.det_maps[k] for k in scored],
        [preds.lesions[k] for k in scored],
        scored,
        case_scores=prob,
        case_labels=label,
    )
    ci = bootstrap_detection(
        metrics, {k: patient_of(k) for k in scored}, np.random.default_rng(seed), n_boot
    )
    mask = np.array([c.volume_mask_ml for c in cases])
    model = np.array([c.volume_model_ml for c in cases])
    report = np.array([c.volume_report_ml for c in cases])
    gland_dice = np.array([c.gland_dice for c in cases])
    out: dict[str, Any] = {
        "n_studies": len(cases),
        "n_pos": int(y.sum()),
        "n_patients": int(np.unique(groups).size),
        "n_without_lesion_target": len(cases) - len(scored),
        # All studies; `detection` covers only those with a usable lesion target.
        "case_auroc": bootstrap_metric(
            y, logit, groups, METRICS["auroc"], np.random.default_rng(seed), n_boot
        ).as_dict(),
        "detection": summarize(metrics, case_score_source="case_head").as_dict(),
        "detection_ci": {k: v.as_dict() for k, v in ci.items()},
        "gland": {
            "dice_mean": float(gland_dice.mean()),
            "dice_median": float(np.median(gland_dice)),
            "dice_p05": float(np.percentile(gland_dice, 5)),
            "volume_model_vs_mask": _agreement(model, mask),
            "volume_model_vs_report": _agreement(model, report),
            "volume_mask_vs_report": _agreement(mask, report),
        },
    }
    if other_logits is not None:
        if set(other_logits) != set(keys):
            raise ValueError("the two runs were not scored on the same studies")
        other = np.array([other_logits[k] for k in keys])
        out["comparison"] = compare_models(
            y,
            {other_name: other, "this_run": logit},
            groups,
            np.random.default_rng(seed),
            n_boot,
        )[0]
    return out


def gate3_checks(m: Mapping[str, Any]) -> dict[str, Any]:
    """The pre-specified GATE 3 checks (ADR-0014) on the output of :func:`score_fold`.

    ``None`` means the check could not be computed. B decides the gate; this only reports.
    """
    det, gland = m["detection"], m["gland"]
    vs_report, ceiling = gland["volume_model_vs_report"], gland["volume_mask_vs_report"]

    def at_least(value: float, limit: float) -> dict[str, Any]:
        ok = bool(value >= limit) if math.isfinite(value) else None
        return {"value": value, "limit": limit, "passed": ok}

    checks: dict[str, Any] = {
        "case_auroc": at_least(m["case_auroc"]["estimate"], GATE3_MIN_CASE_AUROC),
        "lesion_ap": at_least(det["lesion_ap"], GATE3_MIN_LESION_AP),
    }
    if vs_report is None or ceiling is None:
        missing = {"value": None, "limit": None, "passed": None}
        checks |= {"volume_bias_ml": missing, "volume_loa_half_width_ml": missing}
        return checks

    def half_width(a: Mapping[str, Any]) -> float:
        d = a["difference_ml"]
        return float(d["loa_upper"] - d["loa_lower"]) / 2

    bias = float(vs_report["difference_ml"]["bias"])
    width, limit = half_width(vs_report), half_width(ceiling) + GATE3_MAX_EXTRA_LOA_ML
    checks["volume_bias_ml"] = {
        "value": bias,
        "limit": GATE3_MAX_VOLUME_BIAS_ML,
        "passed": abs(bias) <= GATE3_MAX_VOLUME_BIAS_ML,
    }
    checks["volume_loa_half_width_ml"] = {"value": width, "limit": limit, "passed": width <= limit}
    return checks


def read_logits(path: Path) -> dict[str, float]:
    """``study_key -> case_logit`` from an ``oof.csv``."""
    with path.open(newline="") as f:
        return {r["study_key"]: float(r["case_logit"]) for r in csv.DictReader(f)}


def check_same_model(cases: Iterable[CaseResult], oof: Mapping[str, float]) -> float:
    """Largest logit gap to the run's own ``oof.csv``; raises if it is not the same model."""
    mine = {c.study_key: c.case_logit for c in cases}
    if set(mine) != set(oof):
        raise ValueError("the studies differ from the run's oof.csv")
    gap = max(abs(mine[k] - oof[k]) for k in mine)
    if not gap <= MAX_LOGIT_GAP:  # also catches NaN
        raise ValueError(f"case logits differ from the run's oof.csv by up to {gap:.3g}")
    return gap


def _data_config(prov: Mapping[str, Any]) -> DataConfig:
    data = dict(prov["config"]["data"])
    if data["source"] != "preprocessed" or data["val_fold"] not in DEV_FOLDS:
        raise ValueError("only runs with a held-out development fold (0-3) can be scored")
    return DataConfig.from_dict({**data, "num_workers": 0, "local_copy": None})


def evaluate_run(run_dir: Path, compare: Path | None = None, n_boot: int = N_BOOT_DEFAULT) -> Path:
    """Score ``run_dir`` and write ``metrics.json`` + ``eval_cases.csv`` there."""
    provenance.require_clean_tree("evaluate_fold")
    prov = json.loads((run_dir / "provenance.json").read_text())
    cfg = _data_config(prov)
    dm = ProstateDataModule(cfg, seed=int(prov["seed"]))
    dm.setup()
    if dm.fingerprint != prov["dataset_fingerprint"]:
        raise ValueError("the data here differ from the data the run was trained on")
    other_logits, other_name = None, "other"
    if compare is not None:
        other = json.loads((compare / "provenance.json").read_text())
        if other["dataset_fingerprint"] != prov["dataset_fingerprint"]:
            raise ValueError("the compared run used other data")
        other_name = f"{other['experiment']}/{compare.name}"
        other_logits = read_logits(compare / "oof.csv")

    ckpt = run_dir / "checkpoints" / "last.ckpt"
    module = ProstateDxModule.load_from_checkpoint(str(ckpt), map_location="cpu")
    ds = dm.val_ds
    if ds is None:
        raise ValueError("the run has no validation studies")
    records = ds.records  # type: ignore[attr-defined]
    report = report_volumes(Path(str(cfg.marksheet)), [r.key for r in records])
    preds = predict_fold(module, (ds[i] for i in range(len(records))), report)
    gap = check_same_model(preds.cases, read_logits(run_dir / "oof.csv"))

    with (run_dir / "eval_cases.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CASE_COLUMNS)
        w.writeheader()
        w.writerows(asdict(c) for c in preds.cases)
    m = score_fold(preds, int(prov["seed"]), n_boot, other_logits, other_name)
    m["gate3_checks"] = gate3_checks(m)
    m["evaluation"] = {
        "git_sha": provenance.git_sha(),
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "checkpoint_sha256": _sha256(ckpt),
        "val_fold": cfg.val_fold,
        "n_boot": n_boot,
        "max_logit_gap_to_oof": gap,
    }
    write_json(run_dir / "metrics.json", m)
    log.info("fold scored", extra=log_fields(out=str(run_dir), checks=m["gate3_checks"]))
    return run_dir / "metrics.json"


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--compare", type=Path, default=None, help="another run on the same fold")
    ap.add_argument("--n-boot", type=int, default=N_BOOT_DEFAULT)
    args = ap.parse_args(argv)
    evaluate_run(args.run_dir, args.compare, args.n_boot)


if __name__ == "__main__":
    main()
