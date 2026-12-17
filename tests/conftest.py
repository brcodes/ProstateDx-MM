"""Shared fixtures. Unit tests use synthetic data only."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from prostatedx.data.marksheet import EXPECTED_COLUMNS


@pytest.fixture
def synthetic_marksheet(tmp_path: Path) -> Path:
    """A 4-row marksheet with the real schema and fake values."""
    rows = [
        ["900", "9000", "2020-01-01", 60, 5.0, 0.10, 50, "MRBx", "4", "3+4", "2", 2, "YES", "RUMC"],
        ["901", "9001", "2020-01-02", 70, None, None, 40, None, "2", None, None, 0, "NO", "ZGT"],
        [
            "902",
            "9002",
            "2020-01-03",
            65,
            9.0,
            0.30,
            30,
            "SysBx",
            "5",
            "4+4",
            "4",
            4,
            "YES",
            "PCNN",
        ],
        ["903", "9003", "2020-01-04", 55, 4.0, 0.05, 80, None, "1", None, None, 0, "NO", "RUMC"],
    ]
    p = tmp_path / "marksheet.csv"
    pd.DataFrame(rows, columns=list(EXPECTED_COLUMNS)).to_csv(p, index=False)
    return p


# --------------------------------------------------------------------------- serving (WS6)
#: Small network + crop so export and inference take seconds on a CPU runner. The crop is a
#: multiple of the stride product (4, 32, 32) and still holds the synthetic phantom's gland.
TINY_FILTERS = (4, 8, 8, 8, 8, 8)
TINY_CROP_ZYX = (16, 128, 128)


@pytest.fixture(scope="session")
def tiny_bundle_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An untrained ONNX bundle of a tiny ProstateDx-MM (session-scoped: export takes ~5 s)."""
    import torch

    from prostatedx.export.onnx import write_bundle
    from prostatedx.models.prostatedx_mm import ModelConfig, ProstateDxMM
    from prostatedx.preprocess.config import PreprocessConfig

    torch.manual_seed(0)
    net = ProstateDxMM(ModelConfig(filters=TINY_FILTERS, deep_supervision=False))
    out = tmp_path_factory.mktemp("bundle")
    write_bundle(
        net,
        out,
        preprocess=PreprocessConfig(crop_zyx=TINY_CROP_ZYX),
        trained=False,
        model_name="tiny-untrained",
        lesion_threshold="dynamic-fast",
        calibration={"a": 1.0, "b": 0.0},
        operating_points=[{"name": "rule-out", "threshold": 0.1, "source": "test"}],
    )
    return out


@pytest.fixture(scope="session")
def synthetic_dicom_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A ProstateX-style synthetic DICOM study (T2W, ADC, HBV, multi-b DWI)."""
    from prostatedx.io.synthetic import make_phantom, write_dicom_study

    return write_dicom_study(make_phantom(), tmp_path_factory.mktemp("dicom"))
