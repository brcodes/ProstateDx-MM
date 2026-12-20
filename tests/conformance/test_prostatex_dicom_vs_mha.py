"""Real data: ProstateX DICOM through the serving reader vs the PI-CAI MHA of the same study
(``make test-conformance``; needs ``$PROSTATEDX_DATA`` with ProstateX DICOM and PI-CAI).

Candidates for matching are development folds 0-3 only; fold 4 is never read
(:mod:`prostatedx.io.conformance`). ``PROSTATEDX_CONFORMANCE_LIMIT`` sets how many ProstateX
studies are tried (default 40; 0 = all).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import prostatedx.io.conformance as conf
from prostatedx.data.manifests import load_sources
from prostatedx.data.prostatex import LOCAL_DIR, SEQUENCE_MAP
from prostatedx.data.splits import dev_study_keys
from prostatedx.io.sequence_map import load_sequence_map
from prostatedx.preprocess.run import GLAND_SUBDIR
from prostatedx.preprocess.sidecar import write_json_atomic

pytestmark = pytest.mark.conformance


def test_prostatex_dicom_matches_picai_mha() -> None:
    root_env = os.environ.get("PROSTATEDX_DATA")
    if not root_env:
        pytest.skip("PROSTATEDX_DATA is not set")
    root = Path(root_env)
    src = load_sources()
    dicom = root / LOCAL_DIR / "dicom"
    images = root / src["zenodo"]["picai_images"]["local_dir"]
    if not dicom.is_dir() or not images.is_dir():
        pytest.skip("ProstateX DICOM or PI-CAI images not found under PROSTATEDX_DATA")
    report = conf.run(
        dicom,
        images,
        root / src["picai_labels"]["local_dir"] / GLAND_SUBDIR,
        load_sequence_map(SEQUENCE_MAP),
        dev_study_keys(),
        limit=int(os.environ.get("PROSTATEDX_CONFORMANCE_LIMIT", conf.DEFAULT_LIMIT)),
        id_map=conf.load_id_map(root / src["picai_labels"]["local_dir"] / conf.ID_MAP_RELPATH),
    )
    out = root / "conformance" / "prostatex" / "report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out, report)
    s = report["summary"]
    print(json.dumps(s, indent=1), f"\nreport: {out}")
    assert all(s["checks"].values()), s
    assert s["passed"], s
