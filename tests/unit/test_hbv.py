"""HBV selection and mono-exponential computation (prostatedx.io.hbv)."""

from __future__ import annotations

import numpy as np
import pytest
import SimpleITK as sitk
from hypothesis import given, settings
from hypothesis import strategies as st

from prostatedx.io.hbv import HBVError, compute_hbv


def _img(arr: np.ndarray) -> sitk.Image:
    img = sitk.GetImageFromArray(arr.astype(np.float32))
    img.SetSpacing((2.0, 2.0, 3.6))
    return img


@settings(max_examples=40, deadline=None)
@given(
    adc=st.floats(2e-4, 3e-3),  # mm^2/s
    s0=st.floats(100, 2000),
    bs=st.lists(
        st.sampled_from([50.0, 100.0, 400.0, 600.0, 800.0, 1000.0]),
        min_size=2,
        max_size=4,
        unique=True,
    ),
)
def test_computed_hbv_is_exact_for_monoexponential_signal(
    adc: float, s0: float, bs: list[float]
) -> None:
    dwi = {b: _img(np.full((2, 3, 3), s0 * np.exp(-b * adc))) for b in bs}
    res = compute_hbv(dwi, target_b=1400.0)
    expected = s0 * np.exp(-1400.0 * adc)
    out = sitk.GetArrayFromImage(res.image)
    assert res.source == "computed"
    assert res.fit_b_values == tuple(sorted(bs))
    np.testing.assert_allclose(out, expected, rtol=2e-3)


def test_acquired_high_b_is_used_as_is() -> None:
    dwi = {b: _img(np.full((2, 2, 2), 1000.0 - b / 2)) for b in (50.0, 800.0, 1400.0, 2000.0)}
    res = compute_hbv(dwi, target_b=1400.0)
    assert res.source == "acquired" and res.b_value == 2000.0
    assert float(sitk.GetArrayFromImage(res.image).mean()) == pytest.approx(0.0)


def test_b0_is_excluded_from_the_fit() -> None:
    dwi = {0.0: _img(np.full((1, 2, 2), 1000.0)), 800.0: _img(np.full((1, 2, 2), 300.0))}
    with pytest.raises(HBVError, match=">= 2 b-values"):
        compute_hbv(dwi)


def test_background_stays_zero_and_adc_never_negative() -> None:
    a = np.zeros((1, 2, 2))
    b = np.zeros((1, 2, 2))
    a[0, 0, 0], b[0, 0, 0] = 100.0, 200.0  # signal rising with b -> clamp ADC to 0
    res = compute_hbv({100.0: _img(a), 800.0: _img(b)})
    out = sitk.GetArrayFromImage(res.image)
    assert out[0, 1, 1] == 0.0
    assert out[0, 0, 0] == pytest.approx(np.exp((np.log(100) + np.log(200)) / 2), rel=1e-5)


def test_grid_mismatch_raises() -> None:
    a, b = _img(np.ones((1, 2, 2))), _img(np.ones((1, 2, 2)))
    b.SetOrigin((1.0, 0.0, 0.0))
    with pytest.raises(HBVError, match="same grid"):
        compute_hbv({100.0: a, 800.0: b})
