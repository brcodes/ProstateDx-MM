"""Container smoke test for the serve image (CI job `docker-serve`; also handy on the Mac).

    python scripts/serve_smoke.py fixtures OUT     # tiny untrained bundle + synthetic study zip
    python scripts/serve_smoke.py check URL OUT    # /ready, then /v1/predict on the zip

`fixtures` needs the dev environment (torch, for the export); `check` only needs requests.
The bundle is a tiny random-init network on a 16 x 128 x 128 crop: it tests the plumbing of the
built image (imports, non-root read-only filesystem, ONNX Runtime, preprocessing, QC), never
model quality.
"""

from __future__ import annotations

import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path


def fixtures(out: Path) -> None:
    import torch

    from prostatedx.export.onnx import write_bundle
    from prostatedx.io.synthetic import make_phantom, write_dicom_study
    from prostatedx.models.prostatedx_mm import ModelConfig, ProstateDxMM
    from prostatedx.preprocess.config import PreprocessConfig

    torch.manual_seed(0)
    net = ProstateDxMM(ModelConfig(filters=(4, 8, 8, 8, 8, 8), deep_supervision=False))
    write_bundle(
        net,
        out / "bundle",
        preprocess=PreprocessConfig(crop_zyx=(16, 128, 128)),
        trained=False,
        model_name="ci-smoke-untrained",
        lesion_threshold="dynamic-fast",
    )
    study = write_dicom_study(make_phantom(), out / "study")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for p in sorted(study.rglob("*.dcm")):
            zf.write(p, p.relative_to(study).as_posix())
    (out / "study.zip").write_bytes(buf.getvalue())
    os.chmod(out / "bundle", 0o755)  # noqa: S103 (read-only mount for the non-root user)
    for p in (out / "bundle").iterdir():
        os.chmod(p, 0o644)


def check(url: str, out: Path) -> None:
    import requests

    token = os.environ.get("PROSTATEDX_API_TOKEN", "")
    for _ in range(60):
        try:
            if requests.get(f"{url}/ready", timeout=5).status_code == 200:
                break
        except requests.RequestException:
            pass
        time.sleep(2)
    else:
        sys.exit("service never became ready")
    r = requests.post(
        f"{url}/v1/predict",
        headers={"Authorization": f"Bearer {token}"},
        files={"study": ("study.zip", (out / "study.zip").read_bytes(), "application/zip")},
        data={"clinical": json.dumps({"age_years": 65, "psa": {"value": 6, "unit": "ng/mL"}})},
        timeout=300,
    )
    if r.status_code != 200:
        sys.exit(f"predict returned {r.status_code}: {r.text[:500]}")
    body = r.json()
    assert body["model"]["trained"] is False, body["model"]
    assert body["inputs_used"]["psa_ng_ml"] == 6.0
    r = requests.post(f"{url}/v1/predict", files={"study": ("x.zip", b"x")}, timeout=30)
    assert r.status_code == 401, r.status_code
    print("serve smoke test passed")


if __name__ == "__main__":
    if sys.argv[1:2] == ["fixtures"]:
        fixtures(Path(sys.argv[2]))
    elif sys.argv[1:2] == ["check"]:
        check(sys.argv[2], Path(sys.argv[3]))
    else:
        sys.exit(__doc__)
