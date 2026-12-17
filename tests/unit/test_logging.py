"""PHI-safe logging (hard rule 9)."""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from prostatedx.utils.logging import safe_id


@given(st.text(min_size=1))
def test_safe_id_never_contains_raw_value(value: str) -> None:
    token = safe_id(value)
    assert token.startswith("id_")
    assert len(token) == 15
    if len(value) >= 4:
        assert value not in token


def test_safe_id_is_stable() -> None:
    assert safe_id("10000_1000000") == safe_id("10000_1000000")
    assert safe_id("a") != safe_id("b")
