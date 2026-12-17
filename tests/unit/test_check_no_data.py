"""The data guard itself (rule 1)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "check_no_data", Path(__file__).parents[2] / "scripts" / "check_no_data.py"
)
assert _spec and _spec.loader
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)


def test_blocks_imaging_and_weights() -> None:
    names = ["a/x.mha", "b/y.nii.gz", "w.ckpt", "m.onnx", "mlruns/0/meta.yaml"]
    assert len(check.violations(names)) == len(names)


def test_allows_code_and_manifests() -> None:
    assert check.violations(["src/prostatedx/__init__.py", "docs/DATA.md"]) == []


def test_detects_dicom_magic(tmp_path: Path) -> None:
    f = tmp_path / "noext"
    f.write_bytes(b"\0" * 128 + b"DICM" + b"rest")
    assert check.violations([str(f)])
