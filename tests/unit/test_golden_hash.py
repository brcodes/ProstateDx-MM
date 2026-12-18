"""Golden-hash regression: a fixed synthetic study must preprocess to a fixed tensor.

If this fails, preprocessing output changed. If the change is intended, bump
``PREPROCESS_VERSION`` (config.py), update the hash below in the same commit and say why in the
commit message: every preprocessed dataset on disk is then stale.

The hash is the exact sha256 of the float32 tensor, the same hash the provenance sidecar
records. CI and the dev image are both linux/amd64 with the locked wheels, so outputs are
expected to be bit-identical; a mismatch on another platform is itself worth investigating.
"""

from __future__ import annotations

from prostatedx.io.synthetic import PhantomSpec, make_phantom
from prostatedx.preprocess.config import PREPROCESS_VERSION
from prostatedx.preprocess.pipeline import preprocess_study
from prostatedx.preprocess.sidecar import array_sha256

GOLDEN_VERSION = "1.1.0"  # 1.1.0: neutral fill outside the DWI FOV; this phantom is fully covered
GOLDEN_IMAGE = "b3bb980170f9138df216196a37d146c24bc1182c5991158def8e2ace9179affd"
GOLDEN_GLAND = "c7fa8c248dea2be4b8be345047877119617b69c49c8a61bd398291a5f54f6b3c"
GOLDEN_START = [18, -29, 3]

SPEC = PhantomSpec(
    seed=20261217,
    gland_center_mm=(14.0, -9.0, 4.5),
    t2w_rotation_z_deg=7.0,
    t2w_spacing_xyz=(0.55, 0.55, 3.3),
    t2w_size_xyz=(220, 220, 22),
    adc_units="1e-3 mm2/s",
)


def test_golden_hash() -> None:
    ph = make_phantom(SPEC)
    res = preprocess_study(ph.raw(), gland_mask=ph.gland)
    assert res.image is not None
    assert PREPROCESS_VERSION == GOLDEN_VERSION
    assert res.sidecar["crop"]["start_index_xyz"] == GOLDEN_START
    assert array_sha256(res.image) == GOLDEN_IMAGE
    assert array_sha256(res.masks["gland"]) == GOLDEN_GLAND
