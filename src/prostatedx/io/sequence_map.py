"""Site sequence maps: which DICOM series is T2W, ADC, HBV or raw multi-b DWI.

Format (YAML, ``configs/sequence_maps/<site>.yaml``) mirrors picai_prep's ``dcm2mha``
``mappings`` (verified against picai_prep 2.1.13 source, 17 Dec 2026)::

    site: prostatex
    verified: false              # true once checked on the site's real DICOM
    values_match_func: lower_strip_regex   # picai_prep variant: lower/strip + equals|contains|regex
    hbv_target_b: 1400
    mappings:
      t2w: {seriesdescription: ["^t2_tse_tra$"]}
      adc: {seriesdescription: ["_adc$"]}
      hbv: {seriesdescription: ["calc_bval$"]}
      dwi: {seriesdescription: ["^ep2d_diff_tra_dyndist$"]}

Keys inside a mapping are picai_prep metadata names (lower-case DICOM keywords from
``picai_prep.utilities.dicom_tags``, e.g. ``seriesdescription``, ``imagetype``,
``diffusionbvalue``) or raw ``gggg|eeee`` tags. A series matches a mapping when every key
matches one of its allowed values (picai_prep ``Series.metadata_matches``). When several series
match, picai_prep's tie-breakers pick one: most slices, then smallest in-plane pixel area. Its
last tie-breaker is the file path, which says nothing about the images; ours is the series
acquired last (a sequence is repeated when the first attempt was inadequate, e.g. motion), see
:func:`rank_series`.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import yaml
from picai_prep.dcm2mha import Series as _PicaiSeries

#: Mapping names we understand. ``dwi`` = raw (multi-)b DWI used to compute HBV if needed.
MAPPING_NAMES: tuple[str, ...] = ("t2w", "adc", "hbv", "dwi")
MATCH_VARIANTS: tuple[str, ...] = (
    "lower_strip_equals",
    "lower_strip_contains",
    "lower_strip_regex",
    "equals",
    "contains",
    "regex",
)


class SequenceMapError(ValueError):
    """Invalid sequence-map file."""


@dataclass(frozen=True)
class SequenceMap:
    """A validated site sequence map."""

    site: str
    mappings: Mapping[str, Mapping[str, Sequence[str]]]
    values_match_func: str = "lower_strip_equals"
    verified: bool = False
    hbv_target_b: float = 1400.0
    notes: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict)


def _validate(doc: Mapping[str, Any], origin: str) -> SequenceMap:
    if not isinstance(doc, Mapping):
        raise SequenceMapError(f"{origin}: top level must be a mapping")
    maps = doc.get("mappings")
    if not isinstance(maps, Mapping) or not maps:
        raise SequenceMapError(f"{origin}: 'mappings' must be a non-empty mapping")
    unknown = set(maps) - set(MAPPING_NAMES)
    if unknown:
        raise SequenceMapError(f"{origin}: unknown mapping names {sorted(unknown)}")
    for need in ("t2w", "adc"):
        if need not in maps:
            raise SequenceMapError(f"{origin}: mapping '{need}' is required")
    if "hbv" not in maps and "dwi" not in maps:
        raise SequenceMapError(f"{origin}: need an 'hbv' or a 'dwi' mapping")
    for name, mapping in maps.items():
        if not isinstance(mapping, Mapping) or not mapping:
            raise SequenceMapError(f"{origin}: mapping '{name}' must be a non-empty mapping")
        for key, values in mapping.items():
            if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
                raise SequenceMapError(f"{origin}: {name}.{key} must be a list of strings")
    variant = str(doc.get("values_match_func", "lower_strip_equals"))
    if variant not in MATCH_VARIANTS:
        raise SequenceMapError(f"{origin}: values_match_func must be one of {MATCH_VARIANTS}")
    if "regex" in variant:
        for mapping in maps.values():
            for values in mapping.values():
                for v in values:
                    try:
                        re.compile(v.lower() if "lower" in variant else v)
                    except re.error as e:
                        raise SequenceMapError(f"{origin}: bad regex {v!r}: {e}") from e
    known = {"site", "mappings", "values_match_func", "verified", "hbv_target_b", "notes"}
    return SequenceMap(
        site=str(doc.get("site", Path(origin).stem)),
        mappings={
            k: {kk.lower().strip(): list(vv) for kk, vv in v.items()} for k, v in maps.items()
        },
        values_match_func=variant,
        verified=bool(doc.get("verified", False)),
        hbv_target_b=float(doc.get("hbv_target_b", 1400.0)),
        notes=str(doc.get("notes", "")),
        extra={k: v for k, v in doc.items() if k not in known},
    )


def load_sequence_map(path: Path) -> SequenceMap:
    """Load and validate a site sequence map from YAML."""
    return _validate(yaml.safe_load(Path(path).read_text()), str(path))


def sequence_map_from_dict(doc: Mapping[str, Any]) -> SequenceMap:
    """Validate an in-memory sequence map (tests, request-time overrides)."""
    return _validate(doc, "<dict>")


def values_matcher(variant: str) -> Callable[..., bool]:
    """picai_prep's value-matching semantics (``Series.apply_mappings``), as a function.

    picai_prep builds this closure inline, so it is mirrored here; a unit test checks that both
    agree on the same inputs.
    """

    def match(needle: str, haystack: str) -> bool:
        if "lower" in variant:
            needle, haystack = needle.lower(), haystack.lower()
        if "strip" in variant:
            needle, haystack = needle.strip(), haystack.strip()
        if "equals" in variant:
            return needle == haystack
        if "contains" in variant:
            return needle in haystack
        if "regex" in variant:
            return re.search(needle, haystack) is not None
        raise ValueError(f"Unknown values match function variant {variant}")

    return match


def metadata_matches(
    metadata: Mapping[str, str], mapping: Mapping[str, Sequence[str]], variant: str
) -> bool:
    """True if ``metadata`` satisfies ``mapping`` (delegates to picai_prep)."""
    return bool(
        _PicaiSeries.metadata_matches(
            metadata=dict(metadata),
            mapping={k: list(v) for k, v in mapping.items()},
            values_match_func=values_matcher(variant),
        )
    )


class _Candidate(Protocol):
    @property
    def metadata(self) -> Mapping[str, str]: ...
    @property
    def n_files(self) -> int: ...
    @property
    def pixel_area_mm2(self) -> float: ...
    @property
    def acquisition_order(self) -> tuple[int, str]: ...
    @property
    def sort_key(self) -> str: ...


def rank_series[T: _Candidate](candidates: Sequence[T], seq_map: SequenceMap) -> dict[str, list[T]]:
    """Every series matching each mapping, best first.

    Order: most files (slices), then smallest in-plane pixel area (finest resolution), as in
    picai_prep's ``Dicom2MHACase.resolve_duplicates``; then the series acquired last
    (``acquisition_order``: SeriesNumber, then SeriesTime), because a repeated acquisition
    replaces the one before it; then a deterministic key.
    """
    ranked: dict[str, list[T]] = {}
    for name, mapping in seq_map.mappings.items():
        hits = [
            c
            for c in candidates
            if metadata_matches(c.metadata, mapping, seq_map.values_match_func)
        ]
        if hits:
            hits.sort(key=lambda c: c.sort_key)
            hits.sort(key=lambda c: c.acquisition_order, reverse=True)  # stable: later first
            hits.sort(key=lambda c: (-c.n_files, c.pixel_area_mm2))
            ranked[name] = hits
    return ranked


def select_series[T: _Candidate](candidates: Sequence[T], seq_map: SequenceMap) -> dict[str, T]:
    """Pick at most one series per mapping: the first of :func:`rank_series`."""
    return {name: hits[0] for name, hits in rank_series(candidates, seq_map).items()}
