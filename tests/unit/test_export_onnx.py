"""ONNX export: torch vs ONNX Runtime parity, bundle contents, guards (random-init models)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from prostatedx.export.onnx import (
    BUNDLE_SCHEMA,
    OUTPUT_NAMES,
    check_crop,
    check_parity,
    export_onnx,
    sha256_file,
    write_bundle,
)
from prostatedx.models.prostatedx_mm import ModelConfig, ProstateDxMM
from prostatedx.preprocess.config import PREPROCESS_VERSION, PreprocessConfig
from tests.conftest import TINY_CROP_ZYX, TINY_FILTERS


def _tiny(seed: int = 0, **kw: object) -> ProstateDxMM:
    torch.manual_seed(seed)
    return ProstateDxMM(ModelConfig(filters=TINY_FILTERS, deep_supervision=False, **kw))  # type: ignore[arg-type]


def test_bundle_records_parity_hash_and_provenance(tiny_bundle_dir: Path) -> None:
    meta = json.loads((tiny_bundle_dir / "bundle.json").read_text())
    assert meta["schema"] == BUNDLE_SCHEMA
    assert meta["trained"] is False
    assert meta["onnx_sha256"] == sha256_file(tiny_bundle_dir / "model.onnx")
    assert meta["parity"]["passed"] is True
    assert set(meta["parity"]["max_abs_diff"]) == set(OUTPUT_NAMES)
    assert meta["preprocess"]["crop_zyx"] == list(TINY_CROP_ZYX)
    assert meta["preprocess"]["version"] == PREPROCESS_VERSION
    assert meta["weights_license"] == "CC-BY-NC-4.0"
    assert meta["lesion_extraction"]["threshold"] == "dynamic-fast"


def test_parity_covers_missing_psa_and_detects_a_different_model(tmp_path: Path) -> None:
    net = _tiny(0)
    path = export_onnx(net, tmp_path / "m.onnx", TINY_CROP_ZYX)
    ok = check_parity(net, path, TINY_CROP_ZYX, n_probes=2)  # probe 1 has PSA = NaN
    assert ok.passed, ok.max_excess
    other = _tiny(1)
    bad = check_parity(other, path, TINY_CROP_ZYX, n_probes=1)
    assert not bad.passed


def test_image_only_model_exports(tmp_path: Path) -> None:
    net = _tiny(0, clinical=False)
    path = export_onnx(net, tmp_path / "m.onnx", TINY_CROP_ZYX)
    assert check_parity(net, path, TINY_CROP_ZYX, n_probes=1).passed


def test_guards_reject_bad_crop_and_spacing_mismatch(tmp_path: Path) -> None:
    cfg = ModelConfig(filters=TINY_FILTERS)
    with pytest.raises(ValueError, match="divisible"):
        check_crop(cfg, (18, 128, 128))
    net = _tiny(0)
    with pytest.raises(ValueError, match="spacing"):
        write_bundle(
            net,
            tmp_path,
            preprocess=PreprocessConfig(crop_zyx=TINY_CROP_ZYX, spacing_zyx=(3.6, 0.3, 0.3)),
            trained=False,
            model_name="x",
        )


def test_tampered_onnx_is_refused_by_the_service_loader(
    tiny_bundle_dir: Path, tmp_path: Path
) -> None:
    from prostatedx.serve.bundle import BundleError, ModelBundle

    copy = tmp_path / "b"
    shutil.copytree(tiny_bundle_dir, copy)
    with (copy / "model.onnx").open("ab") as f:
        f.write(b"\0")
    with pytest.raises(BundleError, match="sha256"):
        ModelBundle.load(copy)
    meta = json.loads((tiny_bundle_dir / "bundle.json").read_text())
    shutil.copy(tiny_bundle_dir / "model.onnx", copy / "model.onnx")
    meta["preprocess"]["version"] = "0.0.0"
    (copy / "bundle.json").write_text(json.dumps(meta))
    with pytest.raises(BundleError, match="preprocessing"):
        ModelBundle.load(copy)


def test_onnx_runtime_outputs_match_torch_on_the_bundle(tiny_bundle_dir: Path) -> None:
    from prostatedx.serve.bundle import ModelBundle

    b = ModelBundle.load(tiny_bundle_dir)
    x = np.random.default_rng(0).standard_normal((3, *TINY_CROP_ZYX)).astype(np.float32)
    with_psa = b.run(x, 65.0, 8.0)
    no_psa = b.run(x, None, None)
    assert with_psa.lesion_prob.shape == TINY_CROP_ZYX
    assert with_psa.psad == pytest.approx(8.0 / max(with_psa.gland_volume_ml, 1.0), rel=1e-4)
    assert no_psa.psad is None
    # the gland head does not see the clinical inputs
    np.testing.assert_array_equal(with_psa.gland_prob, no_psa.gland_prob)
    assert b.calibrate(0.0) == pytest.approx(0.5)


def test_checkpoint_export_requires_preprocessing_settings(tmp_path: Path) -> None:
    from prostatedx.export.__main__ import load_preprocess_config, main

    with pytest.raises(SystemExit):
        main(["--checkpoint", str(tmp_path / "x.ckpt"), "--out", str(tmp_path / "o")])
    sidecar = {"config": PreprocessConfig(crop_zyx=(16, 128, 128)).to_dict(), "qc": {}}
    (tmp_path / "s.json").write_text(json.dumps(sidecar))
    assert load_preprocess_config(tmp_path / "s.json").crop_zyx == (16, 128, 128)
    bad = {**sidecar["config"], "version": "0.0.0"}
    (tmp_path / "b.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="preprocessing"):
        load_preprocess_config(tmp_path / "b.json")
    (tmp_path / "e.json").write_text("{}")
    with pytest.raises(ValueError, match="incomplete"):
        load_preprocess_config(tmp_path / "e.json")
