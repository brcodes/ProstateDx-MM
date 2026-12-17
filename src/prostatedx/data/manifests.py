"""Paths and readers for committed manifests under ``data_manifests/`` (IDs and hashes only)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_DIR = REPO_ROOT / "data_manifests"
SOURCES = MANIFEST_DIR / "sources.json"


def data_root() -> Path:
    """Root of local data (``$PROSTATEDX_DATA``); raises if unset."""
    root = os.environ.get("PROSTATEDX_DATA")
    if not root:
        raise OSError("PROSTATEDX_DATA is not set (see .env.example)")
    return Path(root)


def load_sources() -> dict[str, Any]:
    """Return the pinned data-source manifest."""
    doc: dict[str, Any] = json.loads(SOURCES.read_text())
    return doc
