"""ADC unit harmonization and percentile clip + z-score."""

from __future__ import annotations

import numpy as np
import pytest
import SimpleITK as sitk
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from prostatedx.io.synthetic import PhantomSpec, make_phantom
from prostatedx.preprocess.intensity import AdcUnitError, clip_zscore, harmonize_adc_units


@pytest.mark.parametrize("unit", ["1e-6 mm2/s", "1e-3 mm2/s", "mm2/s"])
def test_adc_units_are_detected_and_harmonized(unit: str) -> None:
    canon = make_phantom(PhantomSpec()).adc
    adc = make_phantom(PhantomSpec(adc_units=unit)).adc  # type: ignore[arg-type]
    out, units = harmonize_adc_units(adc)
    assert units.unit == unit
    np.testing.assert_allclose(
        sitk.GetArrayFromImage(out), sitk.GetArrayFromImage(canon), rtol=1e-5, atol=1e-3
    )


@pytest.mark.parametrize("scale", [1e3, 1e-9])
def test_unknown_adc_units_raise(scale: float) -> None:
    adc = make_phantom().adc * scale
    with pytest.raises(AdcUnitError):
        harmonize_adc_units(adc)


finite = st.floats(-1e4, 1e4, allow_nan=False, allow_infinity=False, width=32)


@settings(max_examples=50, deadline=None)
@given(
    arr=arrays(np.float32, (4, 5, 6), elements=finite),
    a=st.floats(0.01, 100.0),
    b=st.floats(-1e3, 1e3),
)
def test_clip_zscore_is_affine_invariant(arr: np.ndarray, a: float, b: float) -> None:
    assume(float(np.clip(arr, *np.percentile(arr, (0.5, 99.5))).std()) > 1e-2)
    z1, s1 = clip_zscore(arr)
    z2, _ = clip_zscore(arr.astype(np.float64) * a + b)
    assert z1.dtype == np.float32
    assert abs(float(z1.mean())) < 1e-4 and abs(float(z1.std()) - 1.0) < 1e-4
    np.testing.assert_allclose(z1, z2, atol=2e-3)
    assert s1.p_low <= s1.p_high


def test_clip_zscore_rejects_constant_and_nonfinite() -> None:
    with pytest.raises(ValueError, match="constant"):
        clip_zscore(np.ones((3, 3, 3)))
    bad = np.zeros((2, 2, 2))
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        clip_zscore(bad)
